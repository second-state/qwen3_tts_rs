// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Inference implementation for Qwen3 TTS.
//!
//! This module provides actual model inference using loaded weights.
//! The architecture follows the Python reference:
//! - TalkerModel: 28-layer transformer with dual-stream (text + codec) input
//! - CodePredictor: 5-layer sub-transformer for generating codes 1-15
//! - Input format: text embeddings (projected 2048→1024) summed with codec embeddings (1024)

use crate::config::{Qwen3TTSConfig, TalkerCodePredictorConfig, TalkerConfig};
use crate::error::{Qwen3TTSError, Result};
use crate::layers::{
    Checkpoint, KvCache, Linear, RMSNorm, RotaryEmbedding, TransformerLayer, WeightLoader,
};
use crate::tensor::{DType, Device, Precision, Tensor};
use crate::vocoder::{load_vocoder_weights, Vocoder, VocoderConfig, VocoderState, VocoderStream};
use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;

mod penalty;
mod profile;
mod stream;
#[cfg(feature = "mlx")]
mod text_table;
use penalty::RepetitionPenalty;
pub use profile::InferenceProfile;
use profile::{Profiler, Stage, Trace};

#[derive(Clone, Copy)]
struct Sampling {
    temperature: f64,
    top_k: i64,
}

/// A decoder lives for one generation, never on a shared model. Both transformers
/// consume their prompt once and then receive only the newest position.
struct Decoder<'a> {
    layers: &'a [TransformerLayer],
    rope: &'a RotaryEmbedding,
    norm: &'a RMSNorm,
    cache: Vec<KvCache>,
}

impl<'a> Decoder<'a> {
    fn new(layers: &'a [TransformerLayer], rope: &'a RotaryEmbedding, norm: &'a RMSNorm) -> Self {
        Self {
            layers,
            rope,
            norm,
            cache: (0..layers.len()).map(|_| KvCache::default()).collect(),
        }
    }

    fn reset(&mut self) {
        for cache in &mut self.cache {
            cache.reset();
        }
    }

    /// Only the prefill needs a causal mask. A single query at the end of
    /// the cache can attend to every stored key, including its own.
    fn forward(&mut self, mut hidden: Tensor) -> Tensor {
        let n = hidden.size()[1];
        let mask = (n > 1).then(|| causal_mask(n, hidden.device()));
        for (layer, cache) in self.layers.iter().zip(&mut self.cache) {
            hidden = layer.forward_with_cache(&hidden, self.rope, mask.as_ref(), Some(cache));
        }
        self.norm.forward(&hidden.narrow(1, n - 1, 1))
    }
}

fn causal_mask(n: i64, device: Device) -> Tensor {
    let upper = Tensor::ones(&[n, n], DType::Bool, device).triu(1);
    Tensor::zeros(&[n, n], DType::Float32, device)
        .masked_fill(&upper, f64::NEG_INFINITY)
        .view(&[1, 1, n, n])
}

/// Return one token per batch item, keeping IDs on the compute device.
fn sample(logits: Tensor, temperature: f64, top_k: i64) -> Tensor {
    if temperature <= 0.0 {
        return logits.argmax(-1, false);
    }
    let mut logits = logits.to_dtype(DType::Float32) / temperature;
    if top_k > 0 {
        let k = top_k.min(logits.size()[logits.dim() - 1]);
        let mask = logits.lt_tensor(&logits.kth_largest(k));
        logits = logits.masked_fill(&mask, f64::NEG_INFINITY);
    }
    logits.sample_logits()
}

/// Only callers requesting raw codes need the IDs on the host.
fn host_frames(frames: &[Tensor]) -> Vec<Vec<i64>> {
    let Some(first) = frames.first() else {
        return Vec::new();
    };
    Tensor::stack(frames, 0)
        .to_vec_i64()
        .chunks_exact(first.numel() as usize)
        .map(<[i64]>::to_vec)
        .collect()
}

/// Assemble [batch, codebooks, time] on the decoder device. Only the optional
/// reference prefix comes from the host. Missing reference groups are zero.
fn vocoder_input(frames: &[Tensor]) -> Option<Tensor> {
    frames.first()?;
    let codes = Tensor::stack(frames, 1).to_dtype(DType::Int64);

    // The Talker vocabulary also contains control tokens outside the vocoder
    // codebook. Read only the diagnostic count, once per utterance.
    let clamped = codes.clamp(0., 2047.).to_dtype(DType::Int64);
    let out_of_range = codes
        .lt_tensor(&clamped)
        .logical_or(&clamped.lt_tensor(&codes))
        .to_dtype(DType::Float32)
        .sum_dim(&[0, 1], false)
        .f64_value(&[]) as usize;
    if out_of_range > 0 {
        tracing::warn!("{out_of_range} codes out of range [0, 2048), clamped");
    }
    Some(clamped.unsqueeze(0))
}

/// The frames of a reference recording as the vocoder reads them:
/// `[1, groups, frames]`, a missing code as 0, every code inside the
/// codebook.
fn reference_input(reference: &[Vec<i64>], groups: usize, device: Device) -> Tensor {
    let mut codes = Vec::with_capacity(groups * reference.len());
    for group in 0..groups {
        codes.extend(
            reference
                .iter()
                .map(|f| f.get(group).copied().unwrap_or(0).clamp(0, 2047)),
        );
    }
    Tensor::from_slice_i64(&codes)
        .view(&[1, groups as i64, reference.len() as i64])
        .to_device(device)
}

/// Gather all reference frames together, once per codebook. A missing group
/// contributes zero, as it does when summing a single ragged frame.
fn reference_embeddings(frames: &[Vec<i64>], first: &Tensor, others: &[Tensor]) -> Tensor {
    let n = frames.len() as i64;
    let device = first.device();
    let mut sum = Tensor::zeros(&[n, first.size()[1]], first.kind(), device);
    for (group, table) in std::iter::once(first).chain(others).enumerate() {
        let ids: Vec<_> = frames
            .iter()
            .map(|f| f.get(group).copied().unwrap_or(0))
            .collect();
        let indices = Tensor::from_slice_i64(&ids).to_device(device);
        let mut rows = table.index_select(0, &indices);
        if frames.iter().any(|f| f.len() <= group) {
            let present: Vec<_> = frames
                .iter()
                .map(|f| u8::from(f.len() > group) as f32)
                .collect();
            let mask = Tensor::from_slice_f32(&present)
                .to_device(device)
                .to_dtype(first.kind())
                .unsqueeze(1);
            rows = rows * mask;
        }
        sum += rows;
    }
    sum.unsqueeze(0)
}

/// Code predictor sub-transformer for generating codes 1-15 autoregressively.
///
/// Given the main model's hidden state and code 0 embedding, this model
/// generates the remaining 15 code groups one at a time, each conditioning
/// on previously generated codes.
pub struct CodePredictor {
    /// Embeddings for codes 1-15 (indexed 0-14)
    pub code_embeddings: Vec<Tensor>,
    /// Transformer layers (5 layers)
    layers: Vec<TransformerLayer>,
    /// Final layer norm
    norm: RMSNorm,
    /// LM heads for codes 1-15 (indexed 0-14)
    lm_heads: Vec<Linear>,
    /// Rotary position embedding
    rotary_emb: RotaryEmbedding,
    /// Optional projection from main model hidden size to code predictor hidden size
    /// Present in 1.7B+ models where talker hidden_size > code_predictor hidden_size
    small_to_mtp_projection: Option<Linear>,
}

impl CodePredictor {
    /// Load the code predictor from weights.
    pub fn load(
        weights: &HashMap<String, Tensor>,
        config: &TalkerCodePredictorConfig,
        device: Device,
    ) -> Result<Self> {
        Self::load_prepared(&WeightLoader::new(weights, device, DType::Float32), config)
    }

    fn load_prepared(
        weights: &WeightLoader<'_>,
        config: &TalkerCodePredictorConfig,
    ) -> Result<Self> {
        let device = weights.device;
        let hidden_size = config.hidden_size as i64;
        let num_layers = config.num_hidden_layers;
        let num_heads = config.num_attention_heads as i64;
        let num_kv_heads = config.num_key_value_heads as i64;
        let head_dim = config.head_dim as i64;
        let rms_norm_eps = config.rms_norm_eps;
        let num_code_groups = config.num_code_groups as i64;

        tracing::debug!(
            "Loading CodePredictor with {} layers, hidden_size={}, num_heads={}, num_kv_heads={}",
            num_layers,
            hidden_size,
            num_heads,
            num_kv_heads
        );

        // Load codec embeddings (15 for codes 1-15)
        let mut code_embeddings = Vec::new();
        for i in 0..(num_code_groups - 1) {
            let key = format!("talker.code_predictor.model.codec_embedding.{}.weight", i);
            let tensor = weights
                .get(&key)
                .ok_or_else(|| Qwen3TTSError::ModelLoad(format!("Missing {key}")))?;
            code_embeddings.push(tensor);
        }
        tracing::debug!("Loaded {} code_predictor embeddings", code_embeddings.len());

        // Load transformer layers
        let mut layers = Vec::new();
        for i in 0..num_layers {
            let prefix = format!("talker.code_predictor.model.layers.{}", i);
            let layer = TransformerLayer::load(
                weights,
                &prefix,
                num_heads,
                num_kv_heads,
                head_dim,
                rms_norm_eps,
            )
            .ok_or_else(|| {
                Qwen3TTSError::ModelLoad(format!("Failed to load code_predictor layer {}", i))
            })?;
            layers.push(layer);
        }
        tracing::debug!("Loaded {} code_predictor layers", layers.len());

        // Load final norm
        let norm = weights
            .rms_norm("talker.code_predictor.model.norm.weight", rms_norm_eps)
            .ok_or_else(|| Qwen3TTSError::ModelLoad("Missing code_predictor norm.weight".into()))?;

        // Load LM heads (15 for codes 1-15)
        let mut lm_heads = Vec::new();
        for i in 0..(num_code_groups - 1) {
            let key = format!("talker.code_predictor.lm_head.{}.weight", i);
            let head = weights
                .linear(&key)
                .ok_or_else(|| Qwen3TTSError::ModelLoad(format!("Missing {key}")))?;
            lm_heads.push(head);
        }
        tracing::debug!("Loaded {} code_predictor LM heads", lm_heads.len());

        // Load optional small_to_mtp_projection (present in 1.7B+ models)
        let small_to_mtp_projection = weights.linear_with_bias(
            "talker.code_predictor.small_to_mtp_projection.weight",
            weights.get("talker.code_predictor.small_to_mtp_projection.bias"),
        );
        if small_to_mtp_projection.is_some() {
            tracing::debug!("Loaded small_to_mtp_projection");
        }

        // Create rotary embedding
        let rotary_emb = RotaryEmbedding::new(
            head_dim,
            config.max_position_embeddings as i64,
            config.rope_theta,
            device,
        );

        Ok(Self {
            code_embeddings,
            layers,
            norm,
            lm_heads,
            rotary_emb,
            small_to_mtp_projection,
        })
    }

    /// Generate codes 1-15 autoregressively.
    ///
    /// # Arguments
    /// * `main_hidden` - Hidden state from main model at last position [1, 1, main_hidden_size]
    /// * `code_0_embedding` - Embedding of code 0 from main codec_embedding [1, 1, main_hidden_size]
    /// * `temperature` - Sampling temperature (0 = greedy)
    /// * `top_k` - Top-k sampling parameter
    pub fn generate_codes(
        &self,
        main_hidden: &Tensor,
        code_0_embedding: &Tensor,
        temperature: f64,
        top_k: i64,
    ) -> Vec<i64> {
        #[cfg(feature = "tch-backend")]
        let _guard = tch::no_grad_guard();
        let mut decoder = Decoder::new(&self.layers, &self.rotary_emb, &self.norm);
        let (codes, _) = self.generate_frame(
            &mut decoder,
            main_hidden,
            code_0_embedding,
            Sampling { temperature, top_k },
            &mut (),
        );
        if codes.is_empty() {
            Vec::new()
        } else {
            Tensor::cat(&codes, 0).to_vec_i64()
        }
    }

    /// Each frame is a separate predictor sequence. Reuse its embedding
    /// lookups to build the next Talker input and keep the IDs on device.
    fn generate_frame(
        &self,
        decoder: &mut Decoder<'_>,
        main_hidden: &Tensor,
        code_0_embedding: &Tensor,
        sampling: Sampling,
        trace: &mut impl Trace,
    ) -> (Vec<Tensor>, Tensor) {
        decoder.reset();
        let mut codes = Vec::with_capacity(self.lm_heads.len() + 1);
        let mut sum = code_0_embedding.shallow_clone();
        let mut input = Tensor::cat(&[main_hidden.shallow_clone(), sum.shallow_clone()], 1);
        for (head, embedding) in self.lm_heads.iter().zip(&self.code_embeddings) {
            if let Some(projection) = &self.small_to_mtp_projection {
                input = projection.forward(&input);
            }
            let hidden = decoder.forward(input);
            let logits = head.forward(&hidden.squeeze_dim(1));
            trace.mark(Stage::PredictorStep, &[&logits]);
            let code = sample(logits, sampling.temperature, sampling.top_k);
            trace.mark(Stage::Sampling, &[&code]);
            input = embedding.index_select(0, &code).unsqueeze(0);
            sum = &sum + &input;
            codes.push(code);
        }

        (codes, sum)
    }
}

/// Talker model for TTS generation.
///
/// This is the main 28-layer transformer that operates on dual-stream
/// (text + codec) embeddings and predicts code 0 at each generation step.
pub struct TalkerModel {
    /// Text embedding layer [151936, 2048]
    text_embedding: Tensor,
    /// The same table in the checkpoint file. When set, rows are read from
    /// there and `text_embedding`, which MLX loads lazily, is never
    /// evaluated and holds no memory.
    #[cfg(feature = "mlx")]
    text_file: Option<text_table::TextTable>,
    text_proj_fc1: Linear,
    text_proj_fc2: Linear,
    /// Main codec embedding [3072, 1024]
    codec_embedding: Tensor,
    /// Transformer layers (28 layers)
    layers: Vec<TransformerLayer>,
    /// Final layer norm
    norm: RMSNorm,
    /// Main codec head for predicting code 0
    codec_head: Linear,
    /// Code predictor sub-transformer for codes 1-15
    code_predictor: CodePredictor,
    /// Rotary position embedding
    rotary_emb: RotaryEmbedding,
    /// Hidden size
    hidden_size: i64,
    /// Device
    device: Device,
}

impl TalkerModel {
    /// Load the Talker model from weights.
    pub fn load(
        weights: &HashMap<String, Tensor>,
        config: &TalkerConfig,
        device: Device,
    ) -> Result<Self> {
        Self::load_with_precision(Checkpoint::Shared(weights), config, device, Precision::Fp32)
    }

    fn load_with_precision(
        weights: Checkpoint<'_>,
        config: &TalkerConfig,
        device: Device,
        precision: Precision,
    ) -> Result<Self> {
        let hidden_size = config.hidden_size as i64;
        let num_layers = config.num_hidden_layers;
        let num_heads = config.num_attention_heads as i64;
        let num_kv_heads = config.num_key_value_heads as i64;
        let rms_norm_eps = config.rms_norm_eps;

        // Calculate head_dim from q_proj weight shape
        let head_dim =
            if let Some(q_proj) = weights.get("talker.model.layers.0.self_attn.q_proj.weight") {
                let q_out = q_proj.size()[0];
                q_out / num_heads
            } else {
                128
            };

        tracing::debug!(
            "Loading TalkerModel with {} layers, hidden_size={}, num_heads={}, num_kv_heads={}, head_dim={}",
            num_layers, hidden_size, num_heads, num_kv_heads, head_dim
        );

        let checkpoint = weights;
        let weights = &WeightLoader::from_checkpoint(checkpoint, device, precision)?;
        let required = |key: &str| {
            weights
                .get(key)
                .ok_or_else(|| Qwen3TTSError::ModelLoad(format!("Missing {key}")))
        };
        let required_linear = |key: &str, bias| {
            weights
                .linear_with_bias(key, bias)
                .ok_or_else(|| Qwen3TTSError::ModelLoad(format!("Missing {key}")))
        };
        // Share the large text table with the CPU checkpoint in INT8 mode.
        // Convert only the rows selected by the prompt to FP32.
        let key = "talker.model.text_embedding.weight";
        let text_embedding = if precision == Precision::Int8 {
            checkpoint
                .get(key)
                .ok_or_else(|| Qwen3TTSError::ModelLoad(format!("Missing {key}")))?
        } else {
            required(key)?
        };
        let text_proj_fc1 = required_linear(
            "talker.text_projection.linear_fc1.weight",
            Some(required("talker.text_projection.linear_fc1.bias")?),
        )?;
        let text_proj_fc2 = required_linear(
            "talker.text_projection.linear_fc2.weight",
            Some(required("talker.text_projection.linear_fc2.bias")?),
        )?;
        let codec_embedding = required("talker.model.codec_embedding.weight")?;

        // Load transformer layers
        let mut layers = Vec::new();
        for i in 0..num_layers {
            let prefix = format!("talker.model.layers.{}", i);
            let layer = TransformerLayer::load(
                weights,
                &prefix,
                num_heads,
                num_kv_heads,
                head_dim,
                rms_norm_eps,
            )
            .ok_or_else(|| {
                Qwen3TTSError::ModelLoad(format!("Failed to load transformer layer {}", i))
            })?;
            layers.push(layer);
        }
        tracing::debug!("Loaded {} transformer layers", layers.len());

        // Load final layer norm
        let norm = weights
            .rms_norm("talker.model.norm.weight", rms_norm_eps)
            .ok_or_else(|| Qwen3TTSError::ModelLoad("Missing norm.weight".into()))?;
        let codec_head = required_linear("talker.codec_head.weight", None)?;
        let code_predictor = CodePredictor::load_prepared(weights, &config.code_predictor_config)?;
        tracing::debug!("Loaded code_predictor");

        // Create rotary embedding
        let rotary_emb = RotaryEmbedding::new(
            head_dim,
            config.max_position_embeddings as i64,
            config.rope_theta,
            device,
        );

        Ok(Self {
            text_embedding,
            #[cfg(feature = "mlx")]
            text_file: None,
            text_proj_fc1,
            text_proj_fc2,
            codec_embedding,
            layers,
            norm,
            codec_head,
            code_predictor,
            rotary_emb,
            hidden_size,
            device,
        })
    }

    /// Read the text table's rows from the checkpoint file at `path` from
    /// now on, if the file stores it in a form the reader serves.
    #[cfg(feature = "mlx")]
    fn read_text_rows_from(&mut self, path: &Path) {
        let key = "talker.model.text_embedding.weight";
        match text_table::TextTable::open(path, key) {
            Ok(Some(table)) if table.shape().as_slice() == self.text_embedding.size() => {
                self.text_file = Some(table);
            }
            Ok(_) => tracing::debug!("Keeping the text table in memory"),
            Err(e) => tracing::warn!("Keeping the text table in memory: {e}"),
        }
    }

    /// Rows of the text table, `[N, 2048]`, in the table's own values.
    fn text_rows(&self, token_ids: &[i64]) -> Tensor {
        #[cfg(feature = "mlx")]
        if let Some(table) = &self.text_file {
            match table.rows(token_ids) {
                Ok(rows) => {
                    let width = table.shape()[1];
                    return Tensor::from_slice_f32(&rows)
                        .view(&[token_ids.len() as i64, width])
                        .to_device(self.device);
                }
                // The file was fine at load. Fall back to the tensor, which
                // reports an id outside the table the way it always did.
                Err(e) => tracing::warn!("Reading text embeddings from the checkpoint: {e}"),
            }
        }
        let ids = Tensor::from_slice_i64(token_ids).to_device(self.device);
        self.text_embedding.index_select(0, &ids)
    }

    /// Embed text token IDs through text_embedding → text_projection (2048 → 1024).
    fn embed_text(&self, token_ids: &[i64]) -> Tensor {
        let embedded = self
            .text_rows(token_ids)
            .to_dtype(self.codec_embedding.kind());

        // Text projection: FC1(2048→2048) with GELU, then FC2(2048→1024)
        let h = self
            .text_proj_fc1
            .forward(&embedded)
            .gelu()
            .to_dtype(embedded.kind());
        let projected = self.text_proj_fc2.forward(&h);

        projected.unsqueeze(0) // [1, N, 1024]
    }

    /// Embed codec token IDs through codec_embedding (3072 → 1024).
    fn embed_codec(&self, token_ids: &[i64]) -> Tensor {
        let ids = Tensor::from_slice_i64(token_ids).to_device(self.device);
        self.codec_embedding.index_select(0, &ids).unsqueeze(0) // [1, N, 1024]
    }

    /// Build the full dual-stream input embeddings for custom_voice mode.
    ///
    /// The input sequence has positions where text embeddings and codec embeddings
    /// are summed together. The structure is:
    /// - Role prefix: 3 text-only positions
    /// - Codec prefix: think tokens + speaker + pad/bos (text_pad summed with codec tokens)
    /// - Text content: text tokens summed with codec_pad
    /// - Final: tts_pad + codec_bos
    #[allow(clippy::too_many_arguments)]
    pub fn build_input_embeddings(
        &self,
        text_token_ids: &[i64],
        speaker_id: i64,
        think: &[i64],
        tts_pad_id: i64,
        tts_bos_id: i64,
        tts_eos_id: i64,
        codec_pad_id: i64,
        codec_bos_id: i64,
    ) -> Tensor {
        // Phase 1: Role prefix (3 text-only positions)
        // Tokenize "<|im_start|>assistant\n" → these are the first 3 tokens of input_id
        // We need the actual token IDs for the role prefix
        let role_embed = self.embed_text(&text_token_ids[..3]); // [1, 3, 1024]

        // Phase 2: Codec prefix (6 positions for custom_voice)
        // Text side: tts_pad * 5 + tts_bos
        let tts_pad_embed = self.embed_text(&[tts_pad_id]); // [1, 1, 1024]
        let tts_bos_embed = self.embed_text(&[tts_bos_id]); // [1, 1, 1024]
        let tts_eos_embed = self.embed_text(&[tts_eos_id]); // [1, 1, 1024]

        // Codec prefix tokens: the think tokens (see `think_tokens`), then
        // [speaker_id, codec_pad_id, codec_bos_id]. 7 positions with a
        // language tag, 6 without.
        let mut prefix = think.to_vec();
        prefix.extend([speaker_id, codec_pad_id, codec_bos_id]);
        let last = prefix.len() as i64 - 1;
        let codec_prefix = self.embed_codec(&prefix);

        // Text side for codec prefix: tts_pad for all but the last two, then tts_bos
        let tts_pads = tts_pad_embed.expand(&[1, last - 1, self.hidden_size], false);
        let text_for_codec = Tensor::cat(&[tts_pads, tts_bos_embed.shallow_clone()], 1);

        // Sum text + codec (all but the last codec prefix position)
        let phase2 = &text_for_codec + &codec_prefix.narrow(1, 0, last);

        // Phase 3: Text content (N positions + tts_eos)
        // text_token_ids[3..] contains the text content + tail tokens
        // In the full token sequence: token[3..N+3] = text, token[N+3..] = tail
        // We need text_token_ids[3..(len-5)] for content
        let text_start = 3;
        let text_end = text_token_ids.len().saturating_sub(5);
        let text_content_ids = &text_token_ids[text_start..text_end];
        let num_text_tokens = text_content_ids.len();

        let text_content_embed = if num_text_tokens > 0 {
            self.embed_text(text_content_ids) // [1, N, 1024]
        } else {
            Tensor::zeros(
                &[1, 0, self.hidden_size],
                self.codec_embedding.kind(),
                self.device,
            )
        };

        // Concatenate text content + tts_eos
        let text_with_eos = Tensor::cat(&[text_content_embed, tts_eos_embed.shallow_clone()], 1); // [1, N+1, 1024]

        // Codec side: codec_pad repeated (N+1) times
        let codec_pad_embed = self.embed_codec(&[codec_pad_id]); // [1, 1, 1024]
        let codec_pad_repeated =
            codec_pad_embed.expand(&[1, (num_text_tokens + 1) as i64, self.hidden_size], false);

        let phase3 = &text_with_eos + &codec_pad_repeated; // [1, N+1, 1024]

        // Phase 4: Final codec_bos
        let codec_bos_embed = codec_prefix.narrow(1, last, 1); // Last position of codec prefix [1, 1, 1024]
        let phase4 = &tts_pad_embed + &codec_bos_embed; // [1, 1, 1024]

        // Concatenate all phases
        let input_embeddings = Tensor::cat(&[role_embed, phase2, phase3, phase4], 1);

        tracing::debug!(
            "Built input embeddings: {} positions (3 role + 6 codec_prefix + {} text + 1 eos + 1 bos)",
            input_embeddings.size()[1],
            num_text_tokens
        );

        input_embeddings
    }

    /// Build dual-stream input embeddings using a speaker embedding (x-vector)
    /// instead of a speaker ID. Used for voice cloning with the Base model.
    #[allow(clippy::too_many_arguments)]
    pub fn build_input_embeddings_with_xvector(
        &self,
        text_token_ids: &[i64],
        speaker_embedding: &Tensor,
        think: &[i64],
        tts_pad_id: i64,
        tts_bos_id: i64,
        tts_eos_id: i64,
        codec_pad_id: i64,
        codec_bos_id: i64,
    ) -> Tensor {
        // Phase 1: Role prefix (3 text-only positions)
        let role_embed = self.embed_text(&text_token_ids[..3]); // [1, 3, 1024]

        // Phase 2: Codec prefix (6 positions)
        // Text side: tts_pad * 5 + tts_bos
        let tts_pad_embed = self.embed_text(&[tts_pad_id]); // [1, 1, 1024]
        let tts_bos_embed = self.embed_text(&[tts_bos_id]); // [1, 1, 1024]
        let tts_eos_embed = self.embed_text(&[tts_eos_id]); // [1, 1, 1024]

        // Codec prefix tokens (without speaker_id — we inject x-vector at position 4)
        let codec_tokens_before_speaker = self.embed_codec(think);
        let last = think.len() as i64 + 2;

        // Speaker embedding: use provided x-vector directly (reshape to [1, 1, 1024])
        let spk_embed = speaker_embedding
            .to_dtype(self.codec_embedding.kind())
            .to_device(self.device);
        let spk_embed = if spk_embed.dim() == 1 {
            spk_embed.unsqueeze(0).unsqueeze(0) // [1024] → [1, 1, 1024]
        } else if spk_embed.dim() == 2 {
            spk_embed.unsqueeze(0) // [1, 1024] → [1, 1, 1024]
        } else {
            spk_embed
        };

        let codec_tokens_after_speaker = self.embed_codec(&[codec_pad_id, codec_bos_id]); // [1, 2, 1024]

        // Full codec prefix: [think, think_bos, language, think_eos, SPEAKER, pad, bos] = [1, 7, 1024]
        let codec_prefix = Tensor::cat(
            &[
                codec_tokens_before_speaker,
                spk_embed,
                codec_tokens_after_speaker,
            ],
            1,
        );

        // Text side for codec prefix: tts_pad for all but the last two, then tts_bos
        let tts_pads = tts_pad_embed.expand(&[1, last - 1, self.hidden_size], false);
        let text_for_codec = Tensor::cat(&[tts_pads, tts_bos_embed.shallow_clone()], 1);

        // Sum text + codec (all but the last codec prefix position)
        let phase2 = &text_for_codec + &codec_prefix.narrow(1, 0, last);

        // Phase 3: Text content (N positions + tts_eos)
        let text_start = 3;
        let text_end = text_token_ids.len().saturating_sub(5);
        let text_content_ids = &text_token_ids[text_start..text_end];
        let num_text_tokens = text_content_ids.len();

        let text_content_embed = if num_text_tokens > 0 {
            self.embed_text(text_content_ids)
        } else {
            Tensor::zeros(
                &[1, 0, self.hidden_size],
                self.codec_embedding.kind(),
                self.device,
            )
        };

        let text_with_eos = Tensor::cat(&[text_content_embed, tts_eos_embed.shallow_clone()], 1);

        let codec_pad_embed = self.embed_codec(&[codec_pad_id]);
        let codec_pad_repeated =
            codec_pad_embed.expand(&[1, (num_text_tokens + 1) as i64, self.hidden_size], false);

        let phase3 = &text_with_eos + &codec_pad_repeated;

        // Phase 4: Final codec_bos
        let codec_bos_embed = codec_prefix.narrow(1, last, 1);
        let phase4 = &tts_pad_embed + &codec_bos_embed;

        // Concatenate all phases
        let input_embeddings = Tensor::cat(&[role_embed, phase2, phase3, phase4], 1);

        tracing::debug!(
            "Built input embeddings (xvector): {} positions (3 role + 6 codec_prefix + {} text + 1 eos + 1 bos)",
            input_embeddings.size()[1],
            num_text_tokens
        );

        input_embeddings
    }

    /// Build dual-stream input embeddings for ICL (In-Context Learning) voice cloning.
    ///
    /// This includes reference text + synthesis text as the text stream, and
    /// reference codec token embeddings as the codec stream. The speaker embedding
    /// (x-vector) is still used in the codec prefix.
    ///
    /// Structure, as in the reference implementation (`generate_icl_prompt`
    /// with `non_streaming_mode`):
    /// - Codec prefix (6 positions): same as x-vector mode with speaker embedding
    /// - ICL text: all ref_text + synth_text tokens + tts_eos, paired with codec_pad
    /// - ICL codec: codec_bos + ref codec frame embeddings (sum of 16 groups), paired with tts_pad
    ///
    /// The prompt ends at the last reference frame, so the model continues
    /// the reference recording with the new text. Do not add a second
    /// `codec_bos` after the reference: that starts a new utterance, and the
    /// result follows the reference's voice and accent less closely.
    #[allow(clippy::too_many_arguments)]
    pub fn build_input_embeddings_with_icl(
        &self,
        ref_text_token_ids: &[i64],
        synth_text_token_ids: &[i64],
        ref_codes: &[Vec<i64>],
        speaker_embedding: &Tensor,
        think: &[i64],
        tts_pad_id: i64,
        tts_bos_id: i64,
        tts_eos_id: i64,
        codec_pad_id: i64,
        codec_bos_id: i64,
    ) -> Tensor {
        // Phase 1: Role prefix (3 text-only positions)
        // First 3 tokens of ref_text are [im_start, assistant, \n] — standalone, no codec pairing
        let role_tokens = &ref_text_token_ids[..3];
        let role_embed = self.embed_text(role_tokens); // [1, 3, 1024]

        // Phase 2: Codec prefix with x-vector (6 summed positions)
        // Text side: tts_pad * 5 + tts_bos
        let tts_pad_embed = self.embed_text(&[tts_pad_id]); // [1, 1, 1024]
        let tts_bos_embed = self.embed_text(&[tts_bos_id]); // [1, 1, 1024]
        let tts_eos_embed = self.embed_text(&[tts_eos_id]); // [1, 1, 1024]

        // Codec prefix tokens (without speaker_id — inject x-vector at position 4)
        let codec_tokens_before_speaker = self.embed_codec(think);
        let last = think.len() as i64 + 2;

        // Speaker embedding
        let spk_embed = speaker_embedding
            .to_dtype(self.codec_embedding.kind())
            .to_device(self.device);
        let spk_embed = if spk_embed.dim() == 1 {
            spk_embed.unsqueeze(0).unsqueeze(0)
        } else if spk_embed.dim() == 2 {
            spk_embed.unsqueeze(0)
        } else {
            spk_embed
        };

        let codec_tokens_after_speaker = self.embed_codec(&[codec_pad_id, codec_bos_id]); // [1, 2, 1024]

        let codec_prefix = Tensor::cat(
            &[
                codec_tokens_before_speaker,
                spk_embed,
                codec_tokens_after_speaker,
            ],
            1,
        ); // [1, 7, 1024]

        // Text side for codec prefix: tts_pad for all but the last two, then tts_bos
        let tts_pads = tts_pad_embed.expand(&[1, last - 1, self.hidden_size], false);
        let text_for_codec = Tensor::cat(&[tts_pads, tts_bos_embed.shallow_clone()], 1);

        // Sum text + codec (all but the last codec prefix position)
        let phase2 = &text_for_codec + &codec_prefix.narrow(1, 0, last);

        // Phase 3: ICL text stream
        // Use pure text tokens only (strip role markers), matching Python:
        //   ref_id = ref_ids[:, 3:-2]  (strips im_start/assistant/\n and im_end/\n)
        //   text_id = input_id[:, 3:-5] (strips im_start/assistant/\n and im_end/\n/im_start/assistant/\n)
        let ref_pure = &ref_text_token_ids[3..ref_text_token_ids.len().saturating_sub(2)];
        let synth_pure = &synth_text_token_ids[3..synth_text_token_ids.len().saturating_sub(5)];
        let mut all_text_ids = Vec::new();
        all_text_ids.extend_from_slice(ref_pure);
        all_text_ids.extend_from_slice(synth_pure);
        let text_embed = self.embed_text(&all_text_ids); // [1, T_text, 1024]
        let text_embed = Tensor::cat(&[text_embed, tts_eos_embed], 1); // [1, T_text+1, 1024]
        let text_len = text_embed.size()[1];

        // Pair each text position with codec_pad
        let codec_pad_embed = self.embed_codec(&[codec_pad_id]); // [1, 1, 1024]
        let codec_pad_repeated = codec_pad_embed.expand(&[1, text_len, self.hidden_size], false);
        let phase3 = &text_embed + &codec_pad_repeated; // [1, T_text+1, 1024]

        // Phase 4: ICL codec stream
        // codec_bos + ref codec frame embeddings, paired with tts_pad
        let codec_bos_embed = self.embed_codec(&[codec_bos_id]); // [1, 1, 1024]

        // Compute ref codec frame embeddings: sum of all 16 codebook group embeddings per frame
        let num_ref_frames = ref_codes.len();
        let codec_stream = if ref_codes.is_empty() {
            codec_bos_embed
        } else {
            let reference = reference_embeddings(
                ref_codes,
                &self.codec_embedding,
                &self.code_predictor.code_embeddings,
            );
            Tensor::cat(&[codec_bos_embed, reference], 1)
        };
        let codec_len = codec_stream.size()[1];

        // Pair each codec position with tts_pad
        let tts_pad_repeated = tts_pad_embed.expand(&[1, codec_len, self.hidden_size], false);
        let phase4 = &codec_stream + &tts_pad_repeated; // [1, 1+R, 1024]

        // Concatenate all phases. Generation continues from the last
        // reference frame.
        let input_embeddings = Tensor::cat(&[role_embed, phase2, phase3, phase4], 1);

        tracing::debug!(
            "Built ICL input embeddings: {} positions (3 role + 6 codec_prefix + {} text + {} codec)",
            input_embeddings.size()[1],
            text_len,
            codec_len
        );
        tracing::debug!(
            "ref_pure={} tokens, synth_pure={} tokens, ref_codec={} frames",
            ref_pure.len(),
            synth_pure.len(),
            num_ref_frames
        );

        input_embeddings
    }

    /// Sample code 0 from normed hidden states at the last position. On MLX
    /// the result is not computed until it is read.
    fn sample_code_0(
        &self,
        normed_hidden: &Tensor,
        sampling: Sampling,
        penalty: &mut RepetitionPenalty,
        trace: &mut impl Trace,
    ) -> Tensor {
        let last_hidden = normed_hidden.select(1, normed_hidden.size()[1] - 1);
        let mut logits = self.codec_head.forward(&last_hidden);
        let stage = if penalty.is_empty() {
            Stage::Prefill
        } else {
            Stage::TalkerDecode
        };
        trace.mark(stage, &[&logits]);

        if !penalty.is_empty() {
            logits = penalty.apply(&logits);
            trace.mark(Stage::RepetitionPenalty, &[&logits]);
        }

        sample(logits, sampling.temperature, sampling.top_k).to_dtype(DType::Int64)
    }

    /// Generate all codes (code 0 from codec_head, codes 1-15 from code predictor).
    pub fn generate_codes(
        &self,
        input_embeddings: &Tensor,
        max_codes: i64,
        temperature: f64,
        top_k: i64,
        eos_code: i64,
        tts_pad_embed: &Tensor,
    ) -> Vec<Vec<i64>> {
        let frames = self.generate_codes_traced(
            input_embeddings,
            max_codes,
            Sampling { temperature, top_k },
            eos_code,
            tts_pad_embed,
            &mut (),
        );
        host_frames(&frames)
    }

    fn generate_codes_traced(
        &self,
        input_embeddings: &Tensor,
        max_codes: i64,
        sampling: Sampling,
        eos_code: i64,
        tts_pad_embed: &Tensor,
        trace: &mut impl Trace,
    ) -> Vec<Tensor> {
        #[cfg(feature = "tch-backend")]
        let _guard = tch::no_grad_guard();
        let mut penalty = RepetitionPenalty::default();
        let mut all_codes = Vec::new();
        let mut decoder = Decoder::new(&self.layers, &self.rotary_emb, &self.norm);
        let predictor = &self.code_predictor;
        let mut predictor_decoder =
            Decoder::new(&predictor.layers, &predictor.rotary_emb, &predictor.norm);
        let mut input = input_embeddings.shallow_clone();

        for step in 0..max_codes {
            trace.mark(Stage::Reset, &[]);
            // A cloning prompt holds the reference recording, hundreds of
            // positions. MLX would allocate the whole pass at once; the
            // limit makes it wait for layers to finish instead.
            #[cfg(feature = "mlx")]
            let prompt_limit = (step == 0 && input.size()[1] > PROMPT_LIMIT_POSITIONS).then(|| {
                crate::backend::mlx::stream::WorkingMemoryLimit::new(PROMPT_WORKING_BYTES)
            });
            let normed_hidden = decoder.forward(input);

            // Predict code 0 from main model (with repetition penalty)
            let token = self.sample_code_0(&normed_hidden, sampling, &mut penalty, trace);

            // MLX only computes a graph when asked. Start the Talker step
            // now and build the predictor graph for this frame while the GPU
            // works, instead of leaving the GPU idle during graph building.
            // The frame is discarded if code 0 turns out to be EOS.
            let ahead = cfg!(feature = "mlx") && trace.runs_ahead();
            let mut known = None;
            if ahead {
                Tensor::start(&[&token]);
            } else {
                let code_0 = token.int64_value(&[0]);
                trace.mark(Stage::Sampling, &[]);
                if code_0 == eos_code {
                    tracing::debug!("EOS detected at step {}", step);
                    break;
                }
                known = Some(code_0);
            }
            #[cfg(feature = "mlx")]
            drop(prompt_limit);

            let code_0_embed = match known {
                // The EOS check already materialized this ID. Slice the row
                // directly instead of uploading a new one-element index tensor.
                Some(code_0) => self.codec_embedding.narrow(0, code_0, 1),
                None => self.codec_embedding.index_select(0, &token),
            }
            .unsqueeze(0);
            let (mut codes, sum) = predictor.generate_frame(
                &mut predictor_decoder,
                &normed_hidden,
                &code_0_embed,
                sampling,
                trace,
            );
            codes.insert(0, token.shallow_clone());
            let frame = Tensor::cat(&codes, 0);
            let next_input = &sum + tts_pad_embed;

            let code_0 = match known {
                Some(code_0) => code_0,
                None => {
                    Tensor::start(&[&next_input, &frame]);
                    let code_0 = token.int64_value(&[0]);
                    if code_0 == eos_code {
                        tracing::debug!("EOS detected at step {}", step);
                        break;
                    }
                    code_0
                }
            };
            penalty.record(code_0);
            input = next_input;
            trace.mark(Stage::FrameComplete, &[&input, &frame]);
            all_codes.push(frame);
            if !trace.on_frame(&all_codes) {
                break;
            }

            if step % 10 == 0 {
                tracing::debug!("Generated {} code frames", step + 1);
            }
        }

        all_codes
    }
}

/// Prompts longer than this are passed under a memory limit on MLX. Preset
/// voices stay below it; a cloning prompt holds the reference recording, 12.5
/// positions a second.
#[cfg(feature = "mlx")]
const PROMPT_LIMIT_POSITIONS: i64 = 128;

/// Memory the prompt pass may add to what is in use before MLX holds back
/// new work: what the vocoder may add for a short clip. Without it the pass
/// adds 0.4 GB for a 15 s recording and 0.7 GB for 47 s. The limit costs no
/// time (within 0.7% either way over four interleaved rounds).
#[cfg(feature = "mlx")]
const PROMPT_WORKING_BYTES: usize =
    VOCODER_WORKING_BYTES.0 + VOCODER_LIMIT_MIN_FRAMES as usize * VOCODER_WORKING_BYTES.1;

/// Most codec frames the vocoder decodes in one pass on MLX (192 frames are
/// 15.4 s of audio). See [`decode_in_segments`].
#[cfg(feature = "mlx")]
const VOCODER_SEGMENT_FRAMES: i64 = 192;

/// Memory the vocoder may add to what is in use before MLX holds back new
/// work: a fixed part and a part for each frame of a pass. 352 MB for 96
/// frames, 640 MB for 192. See [`decode_in_segments`].
#[cfg(feature = "mlx")]
const VOCODER_WORKING_BYTES: (usize, usize) = (64 << 20, 3 << 20);

/// Passes shorter than this get the limit of a pass this long. A tighter
/// limit slowed a two-second clip by 2%.
#[cfg(feature = "mlx")]
const VOCODER_LIMIT_MIN_FRAMES: i64 = 96;

/// Decode `codes` (`[batch, quantizers, frames]`) within bounded memory.
///
/// MLX schedules the vocoder's graph in a few milliseconds and allocates
/// every result as it schedules, so an unbounded pass holds about 290 MB of
/// intermediate buffers per second of audio: 1.8 GB for eight seconds, 4.2 GB
/// for 48. Two measures bound that. Up to 192 frames they cost no speed:
///
/// - A memory limit for the length of the call. Above it MLX waits for
///   running work to finish and release its inputs before scheduling more.
///   The limit must leave room for the few largest activations of a pass,
///   which grow with its length: a pass of 96 frames then holds 0.4 GB and
///   one of 192 frames 0.8 GB.
/// - Utterances over 192 frames go through the causal decoder 192 frames at
///   a time, which gives the same samples to within one 16-bit step.
///
/// Each further segment costs about 12 ms (0.1 to 0.3% of the synthesis
/// call), so segments are as long as the memory allows: 12-frame segments
/// held 0.4 GB whatever the length but made decoding a third slower. Under the limit, reading a segment while the
/// next one computes is 18% slower, and so is building every segment into
/// one graph (24%).
#[cfg(feature = "mlx")]
fn decode_in_segments(mut decoder: VocoderStream<'_>, codes: &Tensor) -> Vec<f32> {
    use crate::backend::mlx::stream;
    let frames = codes.size()[2];
    let (base, per_frame) = VOCODER_WORKING_BYTES;
    let longest_pass = frames.clamp(VOCODER_LIMIT_MIN_FRAMES, VOCODER_SEGMENT_FRAMES) as usize;
    let _limit = stream::WorkingMemoryLimit::new(base + longest_pass * per_frame);
    let read = |pcm: Tensor| pcm.to_dtype(DType::Float32).contiguous().to_vec_f32();
    let mut waveform = Vec::new();
    let mut start = 0;
    while frames - start > VOCODER_SEGMENT_FRAMES {
        let segment = codes.narrow(2, start, VOCODER_SEGMENT_FRAMES);
        waveform.extend(read(decoder.decode(&segment)));
        start += VOCODER_SEGMENT_FRAMES;
    }
    let rest = codes.narrow(2, start, frames - start);
    waveform.extend(read(decoder.finish(&rest)));
    // Metal hands buffers back from callbacks that can run just after the
    // result is read. Wait for them (about 0.1 ms), so that nothing is in
    // flight when the call returns and memory read after a request is the
    // same every time.
    stream::synchronize();
    waveform
}

/// Freed buffers MLX may keep for reuse. The frame loop asks for the same
/// sizes again and again, and 256 MB holds them: 384 MB to 1 GB are no
/// faster, and 128 MB is 1 to 2.5% slower on 48 s clips. MLX adds a freed
/// buffer whenever the cache is below this, so the cache can exceed it by
/// one buffer.
#[cfg(feature = "mlx")]
const MLX_BUFFER_CACHE_BYTES: usize = 256 << 20;

/// TTS Inference engine.
pub struct TTSInference {
    /// Text tokenizer
    tokenizer: Tokenizer,
    /// Model weights (kept for reference)
    #[allow(dead_code)]
    weights: HashMap<String, Tensor>,
    /// Talker model
    talker: TalkerModel,
    /// Vocoder for decoding audio codes to waveform
    vocoder: Option<Vocoder>,
    /// Model configuration
    config: Qwen3TTSConfig,
    /// Device
    device: Device,
    precision: Precision,
    /// Decoder states after recent reference recordings, most recent last.
    reference_states: std::sync::Mutex<Vec<(Vec<Vec<i64>>, VocoderState)>>,
}

/// How many reference recordings keep their decoder state.
const REFERENCE_STATES: usize = 8;

/// The languages of the models by ISO 639-1 code.
const LANGUAGE_CODES: [(&str, &str); 10] = [
    ("zh", "chinese"),
    ("en", "english"),
    ("fr", "french"),
    ("de", "german"),
    ("it", "italian"),
    ("ja", "japanese"),
    ("ko", "korean"),
    ("pt", "portuguese"),
    ("ru", "russian"),
    ("es", "spanish"),
];

/// The name of Cantonese. The models have no language tag for it: they
/// speak it when a prompt without a tag continues a Cantonese recording.
pub const CANTONESE: &str = "cantonese";

/// Whether a language, given by name or code, is Cantonese: `cantonese`,
/// `yue`, `yue-HK`, `zh-yue`, `zh-HK`, `zh-Hant-MO`.
pub fn is_cantonese(language: &str) -> bool {
    let mut parts = language.split(['-', '_']);
    let first = parts.next().unwrap_or_default();
    first.eq_ignore_ascii_case(CANTONESE)
        || first.eq_ignore_ascii_case("yue")
        || (first.eq_ignore_ascii_case("zh")
            && parts.any(|p| {
                ["yue", "hk", "mo"]
                    .iter()
                    .any(|c| p.eq_ignore_ascii_case(c))
            }))
}

/// The name the models use for a language given by code: `zh`, `zh-TW` and
/// `zh_CN` are all `chinese`, and `yue` and `zh-HK` are [`CANTONESE`].
/// Anything else, such as a name, is returned as is.
pub fn language_name(language: &str) -> &str {
    if is_cantonese(language) {
        return CANTONESE;
    }
    let code = language.split(['-', '_']).next().unwrap_or(language);
    LANGUAGE_CODES
        .iter()
        .find(|(known, _)| known.eq_ignore_ascii_case(code))
        .map_or(language, |(_, name)| name)
}

/// Whether `language` is one of the models' languages, by name (`chinese`)
/// or by code (`zh`, `zh-TW`).
pub fn is_language(language: &str) -> bool {
    let name = language_name(language);
    name == CANTONESE
        || LANGUAGE_CODES
            .iter()
            .any(|(_, known)| known.eq_ignore_ascii_case(name))
}

/// The language of a text, for a request that names none: `japanese` when it
/// has kana, `korean` when it has hangul, `chinese` when it has at least as
/// many Chinese characters as words in Latin letters, and `english`
/// otherwise. Other languages in Latin or Cyrillic letters cannot be told
/// apart this way; a request names those.
pub fn detect_language(text: &str) -> &'static str {
    let (mut han, mut kana, mut hangul, mut words, mut in_word) =
        (0usize, 0usize, 0usize, 0usize, false);
    for c in text.chars() {
        let latin = c.is_ascii_alphabetic();
        if latin && !in_word {
            words += 1;
        }
        in_word = latin || (in_word && (c == '\'' || c == '-'));
        match c as u32 {
            0x3040..=0x30FF | 0x31F0..=0x31FF => kana += 1,
            0x1100..=0x11FF | 0x3130..=0x318F | 0xAC00..=0xD7AF => hangul += 1,
            0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F => han += 1,
            _ => {}
        }
    }
    if kana > 0 {
        "japanese"
    } else if hangul > 0 && hangul >= han {
        "korean"
    } else if han > 0 && han >= words {
        "chinese"
    } else {
        "english"
    }
}

#[test]
fn the_language_of_a_text_follows_its_script() {
    for (text, language) in [
        ("Hello, how are you?", "english"),
        ("", "english"),
        ("2026", "english"),
        ("請問最近的捷運站要怎麼走？", "chinese"),
        ("这个 project 的 deadline 是下周五。", "chinese"),
        ("他在一家 AI 公司工作", "chinese"),
        ("Please say 你好 to her when you see her.", "english"),
        ("今日はいい天気ですね。", "japanese"),
        ("東京", "chinese"),
        ("안녕하세요, 반갑습니다.", "korean"),
        ("Guten Morgen, wie geht's?", "english"),
    ] {
        assert_eq!(detect_language(text), language, "{text:?}");
    }
    assert!(is_language("zh-TW") && is_language("EN") && is_language("Chinese"));
    assert!(is_language("yue") && is_language("zh-HK"));
    assert!(
        !is_language("auto") && !is_language("vi") && !is_language("smith") && !is_language("")
    );
}

#[test]
fn language_name_accepts_codes_and_leaves_names_alone() {
    for (given, name) in [
        ("zh", "chinese"),
        ("ZH", "chinese"),
        ("zh-TW", "chinese"),
        ("pt_BR", "portuguese"),
        ("en-US", "english"),
        ("Chinese", "Chinese"),
        ("beijing_dialect", "beijing_dialect"),
        ("auto", "auto"),
        ("vi", "vi"),
        ("", ""),
        ("yue", "cantonese"),
        ("zh-HK", "cantonese"),
        ("zh_Hant_MO", "cantonese"),
        ("Cantonese", "cantonese"),
        ("zh-Hant", "chinese"),
    ] {
        assert_eq!(language_name(given), name, "{given:?}");
    }
}

/// The codec tokens that open a prompt. With a language they carry its tag:
/// `[think, think_bos, language, think_eos]`. Without one ("auto") the prompt
/// has no tag, `[nothink, think_bos, think_eos]`, and the model takes the
/// language from the text and, when cloning, from the recording. This is the
/// reference implementation's prompt for `Auto`.
fn think_tokens(config: &crate::config::TalkerConfig, language_id: Option<i64>) -> Vec<i64> {
    let (bos, eos) = (
        config.codec_think_bos_id as i64,
        config.codec_think_eos_id as i64,
    );
    match language_id {
        Some(id) => vec![config.codec_think_id as i64, bos, id, eos],
        None => vec![config.codec_nothink_id as i64, bos, eos],
    }
}

#[test]
fn a_prompt_without_a_language_has_no_language_tag() {
    let config: crate::config::Qwen3TTSConfig =
        serde_json::from_value(serde_json::json!({"talker_config": {}})).unwrap();
    let config = &config.talker_config;
    assert_eq!(think_tokens(config, Some(2055)), [4202, 4204, 2055, 4205]);
    assert_eq!(think_tokens(config, None), [4203, 4204, 4205]);
}

/// Look up a name in a config ID table, ignoring case. An absent or empty
/// table means the model has no such choice, so the historical ID 0 applies.
fn lookup_id(ids: Option<&HashMap<String, u32>>, name: &str, kind: &str) -> Result<i64> {
    let Some(ids) = ids.filter(|ids| !ids.is_empty()) else {
        return Ok(0);
    };
    if let Some(&id) = ids.get(&name.to_lowercase()) {
        return Ok(id as i64);
    }
    let mut known: Vec<_> = ids.keys().map(String::as_str).collect();
    known.sort_unstable();
    Err(Qwen3TTSError::InvalidInput(format!(
        "Unknown {kind} '{name}'. Available: {}",
        known.join(", ")
    )))
}

#[test]
fn lookup_id_rejects_unknown_names_only_when_the_model_lists_choices() {
    let ids = HashMap::from([("vivian".to_string(), 3065), ("ryan".to_string(), 3061)]);
    assert_eq!(lookup_id(Some(&ids), "Vivian", "voice").unwrap(), 3065);
    let error = lookup_id(Some(&ids), "vivien", "voice").unwrap_err();
    assert_eq!(
        error.to_string(),
        "Invalid input: Unknown voice 'vivien'. Available: ryan, vivian"
    );
    // Base and VoiceDesign configs have no preset table.
    assert_eq!(lookup_id(None, "anything", "voice").unwrap(), 0);
    assert_eq!(
        lookup_id(Some(&HashMap::new()), "anything", "voice").unwrap(),
        0
    );
}

impl TTSInference {
    /// Create an inference engine with the original FP32 computation.
    pub fn new(model_path: &Path, device: Device) -> Result<Self> {
        Self::new_with_precision(model_path, device, Precision::default())
    }

    /// Set the Talker and CodePredictor precision. The vocoder and voice
    /// encoders keep their original precision.
    pub fn new_with_precision(
        model_path: &Path,
        device: Device,
        precision: Precision,
    ) -> Result<Self> {
        let precision = precision.resolve(device);
        precision.check(device)?;
        // Load tokenizer
        let tokenizer_path = model_path.join("tokenizer.json");
        let tokenizer = if tokenizer_path.exists() {
            Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| Qwen3TTSError::Tokenization(e.to_string()))?
        } else {
            let vocab_path = model_path.join("vocab.json");
            let merges_path = model_path.join("merges.txt");

            if vocab_path.exists() && merges_path.exists() {
                use tokenizers::models::bpe::BPE;
                let bpe = BPE::from_file(
                    &vocab_path.to_string_lossy(),
                    &merges_path.to_string_lossy(),
                )
                .build()
                .map_err(|e| Qwen3TTSError::Tokenization(e.to_string()))?;
                Tokenizer::new(bpe)
            } else {
                return Err(Qwen3TTSError::Tokenization(
                    "No tokenizer.json or vocab.json found".into(),
                ));
            }
        };

        // Load model config
        let config_path = model_path.join("config.json");
        let config = Qwen3TTSConfig::from_file(&config_path)?;

        // Load weights
        let weights_path = model_path.join("model.safetensors");
        let tensors = Tensor::load_safetensors(&weights_path)?;
        // Each layer moves its own weights to the compute device. Keep the
        // source map on the host to avoid a second copy of the model in VRAM.
        let weights: HashMap<String, Tensor> = tensors.into_iter().collect();

        tracing::debug!("Loaded {} weight tensors", weights.len());

        // MLX keeps freed buffers for reuse, by default almost without
        // limit. Requests differ in length, so few are reused and a server
        // grew by gigabytes per request. Set the limit before loading, which
        // frees a lot.
        #[cfg(feature = "mlx")]
        crate::backend::mlx::stream::set_cache_limit(MLX_BUFFER_CACHE_BYTES);

        // Load the Talker model. MLX INT8 builds its own quantized matrices
        // and takes each BF16 one out of the map as it goes.
        let weights = std::cell::RefCell::new(weights);
        #[cfg_attr(not(feature = "mlx"), allow(unused_mut))]
        let mut talker = TalkerModel::load_with_precision(
            Checkpoint::Releasing(&weights),
            &config.talker_config,
            device,
            precision,
        )?;
        #[cfg_attr(not(feature = "mlx"), allow(unused_mut))]
        let mut weights = weights.into_inner();
        #[cfg(feature = "mlx")]
        {
            // The Talker holds what it still uses of its own tensors.
            if precision == Precision::Int8 {
                weights.retain(|name, _| !name.starts_with("talker."));
            }
            talker.read_text_rows_from(&weights_path);
            crate::backend::mlx::stream::clear_cache();
        }

        // Try to load vocoder
        let vocoder = {
            let vocoder_path = model_path
                .join("speech_tokenizer")
                .join("model.safetensors");
            if vocoder_path.exists() {
                tracing::debug!("Loading vocoder from: {}", vocoder_path.display());
                match load_vocoder_weights(&vocoder_path, device) {
                    Ok(vocoder_weights) => {
                        let vocoder_config = VocoderConfig::default();
                        match Vocoder::load(&vocoder_weights, vocoder_config, device) {
                            Ok(v) => {
                                tracing::debug!("Vocoder loaded successfully");
                                Some(v)
                            }
                            Err(e) => {
                                tracing::warn!("Failed to load vocoder: {}", e);
                                None
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!("Failed to load vocoder weights: {}", e);
                        None
                    }
                }
            } else {
                tracing::debug!(
                    "No vocoder found at {}, using placeholder audio",
                    vocoder_path.display()
                );
                None
            }
        };

        Ok(Self {
            tokenizer,
            weights,
            talker,
            vocoder,
            config,
            device,
            precision,
            reference_states: Default::default(),
        })
    }

    /// Precision used for the autoregressive models and their KV caches.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Whether a real vocoder is available for decoding audio.
    pub fn has_vocoder(&self) -> bool {
        self.vocoder.is_some()
    }

    /// Tokenize input text.
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| Qwen3TTSError::Tokenization(e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// The decoder's state after a reference recording. The decoder is
    /// causal, so speech that continues the reference can be decoded from
    /// this state without decoding the reference again. The states of the
    /// last few references are kept: each is small (the attention window and
    /// the left context of each convolution).
    fn reference_state(&self, vocoder: &Vocoder, reference: &[Vec<i64>]) -> VocoderState {
        let mut states = self
            .reference_states
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(at) = states.iter().position(|(codes, _)| codes == reference) {
            let entry = states.remove(at);
            let state = entry.1.clone();
            states.push(entry);
            return state;
        }
        let groups = self.config.talker_config.num_code_groups;
        let codes = reference_input(reference, groups, self.device);
        let frames = codes.size()[2];
        let mut decoder = VocoderStream::new(vocoder);
        decoder.prime(&codes);
        #[cfg(feature = "mlx")]
        crate::backend::mlx::stream::synchronize();
        tracing::debug!("Decoder state computed for a reference of {frames} frames");
        let state = decoder.into_state();
        if states.len() >= REFERENCE_STATES {
            states.remove(0);
        }
        states.push((reference.to_vec(), state.clone()));
        state
    }

    /// Decode device-resident frames. With a reference recording (voice
    /// cloning) the frames are decoded as its continuation, and only their
    /// own audio is returned.
    fn decode_codes_to_audio(&self, codes: &[Tensor], reference: &[Vec<i64>]) -> Option<Vec<f32>> {
        let vocoder = self.vocoder.as_ref()?;
        let codes_tensor = vocoder_input(codes)?;
        tracing::debug!("Decoding audio with vocoder...");
        tracing::debug!("Codes tensor shape: {:?}", codes_tensor.size());
        let state = (!reference.is_empty()).then(|| self.reference_state(vocoder, reference));

        #[cfg(feature = "tch-backend")]
        let waveform = {
            let audio_tensor = match state {
                Some(state) => VocoderStream::resume(vocoder, state).decode(&codes_tensor),
                None => vocoder.decode(&codes_tensor),
            };
            tracing::debug!("Vocoder output shape: {:?}", audio_tensor.size());
            let audio_len = audio_tensor.numel();
            audio_tensor
                .view(&[audio_len])
                .to_dtype(DType::Float32)
                .to_vec_f32()
        };
        #[cfg(feature = "mlx")]
        let waveform = {
            let decoder = match state {
                Some(state) => VocoderStream::resume(vocoder, state),
                None => VocoderStream::new(vocoder),
            };
            decode_in_segments(decoder, &codes_tensor)
        };

        tracing::debug!("Decoded {} audio samples", waveform.len());

        Some(waveform)
    }

    /// Generate speech from text.
    pub fn generate(&self, text: &str, speaker: &str, language: &str) -> Result<(Vec<f32>, u32)> {
        self.generate_with_params(text, speaker, language, 0.9, 50, 2048)
    }

    /// Generate speech with configurable parameters.
    pub fn generate_with_params(
        &self,
        text: &str,
        speaker: &str,
        language: &str,
        temperature: f64,
        top_k: i64,
        max_codes: i64,
    ) -> Result<(Vec<f32>, u32)> {
        self.generate_traced(
            text,
            speaker,
            language,
            Sampling { temperature, top_k },
            max_codes,
            &mut (),
        )
    }

    /// Profile the same preset synthesis as [`Self::generate_with_params`].
    /// Requires real vocoder output. Measure time to audio at the return of
    /// this call, since the vocoder decodes the whole utterance at once.
    pub fn generate_profiled(
        &self,
        text: &str,
        speaker: &str,
        language: &str,
        temperature: f64,
        top_k: i64,
        max_codes: i64,
    ) -> Result<(Vec<f32>, u32, InferenceProfile)> {
        if !self.has_vocoder() {
            return Err(Qwen3TTSError::Generation(
                "Profiling requires a vocoder".into(),
            ));
        }
        let mut profiler = Profiler::new(self.device);
        let (samples, sr) = self.generate_traced(
            text,
            speaker,
            language,
            Sampling { temperature, top_k },
            max_codes,
            &mut profiler,
        )?;
        if profiler.stats.frames == 0 {
            return Err(Qwen3TTSError::Generation(
                "No codec frames to profile".into(),
            ));
        }
        Ok((samples, sr, profiler.stats))
    }

    fn generate_traced(
        &self,
        text: &str,
        speaker: &str,
        language: &str,
        sampling: Sampling,
        max_codes: i64,
        trace: &mut impl Trace,
    ) -> Result<(Vec<f32>, u32)> {
        // Get speaker ID
        let speaker_id = self.speaker_id(speaker)?;

        // Get language ID
        let think = self.think_tokens(language)?;

        // Get codec special token IDs from config
        let codec_eos_id = self.config.talker_config.codec_eos_token_id as i64;
        let codec_pad_id = self.config.talker_config.codec_pad_id as i64;
        let codec_bos_id = self.config.talker_config.codec_bos_id as i64;
        let tts_pad_id = self.config.tts_pad_token_id as i64;
        let tts_bos_id = self.config.tts_bos_token_id as i64;
        let tts_eos_id = self.config.tts_eos_token_id as i64;

        tracing::debug!(
            "Speaker: {} (id={}), Language: {} (prefix {:?})",
            speaker,
            speaker_id,
            language,
            think
        );
        tracing::debug!(
            "Codec tokens: eos={}, pad={}, bos={}",
            codec_eos_id,
            codec_pad_id,
            codec_bos_id
        );
        tracing::debug!(
            "TTS tokens: pad={}, bos={}, eos={}",
            tts_pad_id,
            tts_bos_id,
            tts_eos_id
        );

        // Build token sequence manually to ensure special tokens are correct.
        // The tokenizers crate doesn't recognize <|im_start|> etc. as special tokens,
        // so we manually construct: [im_start, assistant, \n] + text + [im_end, \n, im_start, assistant, \n]
        let im_start = self.config.im_start_token_id as i64;
        let im_end = self.config.im_end_token_id as i64;
        let assistant_id = self.config.assistant_token_id as i64;

        // Tokenize just the text content
        trace.mark(Stage::Reset, &[]);
        let text_tokens = self.tokenize(text)?;
        let text_ids: Vec<i64> = text_tokens.iter().map(|&id| id as i64).collect();

        // Tokenize "\n" to get the newline token ID
        let newline_tokens = self.tokenize("\n")?;
        let newline_id = newline_tokens.first().copied().unwrap_or(198) as i64;

        // Build full sequence:
        // [<|im_start|>, assistant, \n] + text_tokens + [<|im_end|>, \n, <|im_start|>, assistant, \n]
        let mut token_ids_i64 = vec![im_start, assistant_id, newline_id];
        token_ids_i64.extend_from_slice(&text_ids);
        token_ids_i64.extend_from_slice(&[im_end, newline_id, im_start, assistant_id, newline_id]);
        trace.mark(Stage::Tokenization, &[]);

        tracing::debug!(
            "Token sequence: {} tokens, first 3 = {:?}, text = {} tokens, last 5 = {:?}",
            token_ids_i64.len(),
            &token_ids_i64[..3],
            text_ids.len(),
            &token_ids_i64[token_ids_i64.len().saturating_sub(5)..],
        );

        // Build dual-stream input embeddings
        tracing::debug!("Building input embeddings...");
        trace.mark(Stage::Reset, &[]);
        let input_embeddings = self.talker.build_input_embeddings(
            &token_ids_i64,
            speaker_id,
            &think,
            tts_pad_id,
            tts_bos_id,
            tts_eos_id,
            codec_pad_id,
            codec_bos_id,
        );

        // Pre-compute tts_pad embedding for trailing text during generation
        let tts_pad_embed = self.talker.embed_text(&[tts_pad_id]); // [1, 1, 1024]
        trace.mark(Stage::Embedding, &[&input_embeddings, &tts_pad_embed]);

        // Generate codes autoregressively
        tracing::debug!(
            "Generating audio codes (temp={}, top_k={}, max={})...",
            sampling.temperature,
            sampling.top_k,
            max_codes
        );
        let codes = self.talker.generate_codes_traced(
            &input_embeddings,
            max_codes,
            sampling,
            codec_eos_id,
            &tts_pad_embed,
            trace,
        );
        tracing::debug!("Generated {} code frames", codes.len());

        // Convert codes to audio using vocoder
        let sample_rate = 24000u32;
        trace.mark(Stage::Reset, &[]);
        let waveform = if let Some(audio) = self.decode_codes_to_audio(&codes, &[]) {
            trace.mark(Stage::Vocoder, &[]);
            audio
        } else if codes.is_empty() {
            tracing::warn!("No codes generated, returning silence");
            vec![0.0; sample_rate as usize * 2]
        } else {
            // Placeholder synthesis when vocoder not loaded
            tracing::warn!("Vocoder not loaded, using placeholder synthesis");
            let samples_per_frame = 200;
            let codebook_size = self.config.talker_config.code_predictor_config.vocab_size as f32;
            let mut samples = Vec::new();

            for (frame_idx, frame_codes) in host_frames(&codes).iter().enumerate() {
                let primary_code = frame_codes.first().copied().unwrap_or(0) as f32;
                let base_freq = 100.0 + (primary_code / codebook_size) * 800.0;

                for sample_idx in 0..samples_per_frame {
                    let t =
                        (frame_idx * samples_per_frame + sample_idx) as f32 / sample_rate as f32;
                    let sample = (2.0 * std::f32::consts::PI * base_freq * t).sin() * 0.3;
                    samples.push(sample);
                }
            }
            samples
        };

        tracing::debug!(
            "Generated {} samples ({:.2} seconds)",
            waveform.len(),
            waveform.len() as f64 / sample_rate as f64
        );

        Ok((waveform, sample_rate))
    }

    /// Generate speech with instruction control.
    ///
    /// Instruction control allows modulating speech characteristics like tone,
    /// emotion, and speaking style through natural language descriptions.
    /// This feature is supported by the 1.7B CustomVoice model.
    ///
    /// # Arguments
    /// * `text` - The text to synthesize
    /// * `speaker` - Speaker name (e.g., "Vivian", "Ryan")
    /// * `language` - Language code (e.g., "english", "chinese")
    /// * `instruct` - Optional instruction for voice control (e.g., "Speak in an urgent voice")
    /// * `temperature` - Sampling temperature (default: 0.9)
    /// * `top_k` - Top-k sampling parameter (default: 50)
    /// * `max_codes` - Maximum number of code frames to generate (default: 2048)
    ///
    /// # Example
    /// ```ignore
    /// let (waveform, sample_rate) = inference.generate_with_instruct(
    ///     "This is urgent news!",
    ///     "Vivian",
    ///     "english",
    ///     "Speak in an urgent and excited voice",
    ///     0.9,
    ///     50,
    ///     2048,
    /// )?;
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_instruct(
        &self,
        text: &str,
        speaker: &str,
        language: &str,
        instruct: &str,
        temperature: f64,
        top_k: i64,
        max_codes: i64,
    ) -> Result<(Vec<f32>, u32)> {
        let codes = self.instructed_codes(
            text,
            speaker,
            language,
            instruct,
            Sampling { temperature, top_k },
            max_codes,
            &mut (),
        )?;
        tracing::debug!("Generated {} code frames", codes.len());

        // Decode with vocoder
        let sample_rate = 24000u32;
        let waveform = self
            .decode_codes_to_audio(&codes, &[])
            .unwrap_or_else(|| vec![0.0; sample_rate as usize * 2]);

        tracing::debug!(
            "Generated {} samples ({:.2} seconds)",
            waveform.len(),
            waveform.len() as f64 / sample_rate as f64
        );

        Ok((waveform, sample_rate))
    }

    #[allow(clippy::too_many_arguments)]
    fn instructed_codes(
        &self,
        text: &str,
        speaker: &str,
        language: &str,
        instruct: &str,
        sampling: Sampling,
        max_codes: i64,
        trace: &mut impl Trace,
    ) -> Result<Vec<Tensor>> {
        // Get speaker ID
        let speaker_id = self.speaker_id(speaker)?;

        // Get language ID
        let think = self.think_tokens(language)?;

        tracing::debug!(
            "Speaker: {} (id={}), Language: {} (prefix {:?})",
            speaker,
            speaker_id,
            language,
            think
        );
        if !instruct.is_empty() {
            tracing::debug!("Instruction: \"{}\"", instruct);
        }

        // Get special token IDs
        let codec_eos_id = self.config.talker_config.codec_eos_token_id as i64;
        let codec_pad_id = self.config.talker_config.codec_pad_id as i64;
        let codec_bos_id = self.config.talker_config.codec_bos_id as i64;
        let tts_pad_id = self.config.tts_pad_token_id as i64;
        let tts_bos_id = self.config.tts_bos_token_id as i64;
        let tts_eos_id = self.config.tts_eos_token_id as i64;

        // Build token sequence
        let im_start = self.config.im_start_token_id as i64;
        let im_end = self.config.im_end_token_id as i64;
        let assistant_id = self.config.assistant_token_id as i64;

        // Tokenize text content
        let text_tokens = self.tokenize(text)?;
        let text_ids: Vec<i64> = text_tokens.iter().map(|&id| id as i64).collect();

        // Tokenize special strings
        let newline_tokens = self.tokenize("\n")?;
        let newline_id = newline_tokens.first().copied().unwrap_or(198) as i64;
        // Qwen's user turn is projected text only. Codec padding belongs to the
        // assistant's synthesis text, which starts after the instruction prefix.
        let instruct_embeddings = if !instruct.is_empty() {
            let user_tokens = self.tokenize("user")?;
            let user_id = user_tokens.first().copied().unwrap_or(882) as i64;
            // Tokenize instruction: <|im_start|>user\n{instruct}<|im_end|>\n
            let instruct_tokens = self.tokenize(instruct)?;
            let instruct_ids: Vec<i64> = instruct_tokens.iter().map(|&id| id as i64).collect();

            let mut instruct_token_ids = vec![im_start, user_id, newline_id];
            instruct_token_ids.extend_from_slice(&instruct_ids);
            instruct_token_ids.extend_from_slice(&[im_end, newline_id]);

            Some(self.talker.embed_text(&instruct_token_ids))
        } else {
            None
        };

        // Build main text token sequence (without instruction)
        // Format: [<|im_start|>, assistant, \n] + text + [<|im_end|>, \n, <|im_start|>, assistant, \n]
        let mut main_token_ids = vec![im_start, assistant_id, newline_id];
        main_token_ids.extend_from_slice(&text_ids);
        main_token_ids.extend_from_slice(&[im_end, newline_id, im_start, assistant_id, newline_id]);

        tracing::debug!(
            "Token sequence: {} instruction + {} main tokens, text = {} tokens",
            instruct_embeddings
                .as_ref()
                .map(|e| e.size()[1])
                .unwrap_or(0),
            main_token_ids.len(),
            text_ids.len(),
        );

        // Build dual-stream input embeddings for main text
        tracing::debug!("Building input embeddings...");
        let main_embeddings = self.talker.build_input_embeddings(
            &main_token_ids,
            speaker_id,
            &think,
            tts_pad_id,
            tts_bos_id,
            tts_eos_id,
            codec_pad_id,
            codec_bos_id,
        );

        // Concatenate instruction prefix (if any) with main embeddings
        let input_embeddings = if let Some(inst_emb) = instruct_embeddings {
            Tensor::cat(&[inst_emb, main_embeddings], 1)
        } else {
            main_embeddings
        };

        // Pre-compute tts_pad embedding
        let tts_pad_embed = self.talker.embed_text(&[tts_pad_id]);

        Ok(self.talker.generate_codes_traced(
            &input_embeddings,
            max_codes,
            sampling,
            codec_eos_id,
            &tts_pad_embed,
            trace,
        ))
    }

    /// Get a reference to the loaded model weights. With INT8 on MLX the
    /// Talker's entries are absent: they were quantized and released.
    pub fn weights(&self) -> &HashMap<String, Tensor> {
        &self.weights
    }

    /// Get a reference to the model configuration.
    pub fn config(&self) -> &Qwen3TTSConfig {
        &self.config
    }

    /// Get the computation device.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Codec ID of a preset voice. A model that lists preset voices rejects
    /// any other name. A model without presets (Base, VoiceDesign) keeps ID 0.
    fn speaker_id(&self, speaker: &str) -> Result<i64> {
        lookup_id(self.config.talker_config.spk_id.as_ref(), speaker, "voice")
    }

    /// Codec ID of a language, given by name or by code (see [`language_name`]),
    /// or `None` for "auto" and for Cantonese, which the models have no ID
    /// for. A model that lists languages rejects any other name.
    fn language_id(&self, language: &str) -> Result<Option<i64>> {
        let ids = self.config.talker_config.codec_language_id.as_ref();
        let name = language_name(language);
        let listed = ids.is_some_and(|ids| ids.keys().any(|k| k.eq_ignore_ascii_case(name)));
        if language.eq_ignore_ascii_case("auto") || (name == CANTONESE && !listed) {
            return Ok(None);
        }
        lookup_id(ids, name, "language").map(Some)
    }

    /// The codec tokens that open a prompt for a language. See [`think_tokens`].
    fn think_tokens(&self, language: &str) -> Result<Vec<i64>> {
        Ok(think_tokens(
            &self.config.talker_config,
            self.language_id(language)?,
        ))
    }

    /// The model's preset voices, sorted. Empty for a model without any.
    pub fn preset_voices(&self) -> Vec<String> {
        let mut names: Vec<_> = self
            .config
            .talker_config
            .spk_id
            .iter()
            .flat_map(|ids| ids.keys().cloned())
            .collect();
        names.sort_unstable();
        names
    }

    /// Check a preset voice name before generating. See [`Self::validate_language`].
    pub fn validate_voice(&self, speaker: &str) -> Result<()> {
        self.speaker_id(speaker).map(drop)
    }

    /// Check a language name before generating, so a caller can reject a
    /// misspelled value instead of receiving speech with the wrong setting.
    pub fn validate_language(&self, language: &str) -> Result<()> {
        self.language_id(language).map(drop)
    }

    /// Reject a speaker embedding that cannot sit between the Talker's codec
    /// embeddings. A backend shape error would otherwise end the process.
    fn check_speaker_embedding(&self, embedding: &Tensor) -> Result<()> {
        let expected = self.config.talker_config.hidden_size as i64;
        let actual = embedding.numel();
        if actual != expected {
            return Err(Qwen3TTSError::Generation(format!(
                "Speaker embedding has {actual} values, but this model needs {expected}"
            )));
        }
        Ok(())
    }

    /// Generate speech using a speaker embedding (x-vector) for voice cloning.
    ///
    /// Similar to `generate_with_params` but uses a speaker embedding tensor
    /// extracted from reference audio instead of a named speaker.
    pub fn generate_with_xvector(
        &self,
        text: &str,
        speaker_embedding: &Tensor,
        language: &str,
        temperature: f64,
        top_k: i64,
        max_codes: i64,
    ) -> Result<(Vec<f32>, u32)> {
        self.check_speaker_embedding(speaker_embedding)?;
        // Get language ID
        let think = self.think_tokens(language)?;

        // Get codec special token IDs from config
        let codec_eos_id = self.config.talker_config.codec_eos_token_id as i64;
        let codec_pad_id = self.config.talker_config.codec_pad_id as i64;
        let codec_bos_id = self.config.talker_config.codec_bos_id as i64;
        let tts_pad_id = self.config.tts_pad_token_id as i64;
        let tts_bos_id = self.config.tts_bos_token_id as i64;
        let tts_eos_id = self.config.tts_eos_token_id as i64;

        tracing::debug!("Voice clone: Language: {} (prefix {:?})", language, think);

        // Build token sequence
        let im_start = self.config.im_start_token_id as i64;
        let im_end = self.config.im_end_token_id as i64;
        let assistant_id = self.config.assistant_token_id as i64;

        let text_tokens = self.tokenize(text)?;
        let text_ids: Vec<i64> = text_tokens.iter().map(|&id| id as i64).collect();

        let newline_tokens = self.tokenize("\n")?;
        let newline_id = newline_tokens.first().copied().unwrap_or(198) as i64;

        let mut token_ids_i64 = vec![im_start, assistant_id, newline_id];
        token_ids_i64.extend_from_slice(&text_ids);
        token_ids_i64.extend_from_slice(&[im_end, newline_id, im_start, assistant_id, newline_id]);

        tracing::debug!(
            "Token sequence: {} tokens, text = {} tokens",
            token_ids_i64.len(),
            text_ids.len(),
        );

        // Build dual-stream input embeddings with speaker embedding
        tracing::debug!("Building input embeddings with speaker x-vector...");
        let input_embeddings = self.talker.build_input_embeddings_with_xvector(
            &token_ids_i64,
            speaker_embedding,
            &think,
            tts_pad_id,
            tts_bos_id,
            tts_eos_id,
            codec_pad_id,
            codec_bos_id,
        );

        // Pre-compute tts_pad embedding for trailing text during generation
        let tts_pad_embed = self.talker.embed_text(&[tts_pad_id]);

        // Generate codes autoregressively
        tracing::debug!(
            "Generating audio codes (temp={}, top_k={}, max={})...",
            temperature,
            top_k,
            max_codes
        );
        let codes = self.talker.generate_codes_traced(
            &input_embeddings,
            max_codes,
            Sampling { temperature, top_k },
            codec_eos_id,
            &tts_pad_embed,
            &mut (),
        );
        tracing::debug!("Generated {} code frames", codes.len());

        // Convert codes to audio using vocoder
        let sample_rate = 24000u32;
        let waveform = self
            .decode_codes_to_audio(&codes, &[])
            .unwrap_or_else(|| vec![0.0; sample_rate as usize * 2]);

        tracing::debug!(
            "Generated {} samples ({:.2} seconds)",
            waveform.len(),
            waveform.len() as f64 / sample_rate as f64
        );

        Ok((waveform, sample_rate))
    }

    /// Generate speech using ICL (In-Context Learning) voice cloning.
    ///
    /// This mode conditions on both the speaker embedding AND reference audio codec
    /// tokens + text transcription for higher fidelity voice cloning.
    ///
    /// The generated frames are decoded as the continuation of the reference
    /// frames, from the decoder state kept for that reference, so only the new
    /// audio is computed and returned.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_icl(
        &self,
        text: &str,
        ref_text: &str,
        ref_codes: &[Vec<i64>],
        speaker_embedding: &Tensor,
        language: &str,
        temperature: f64,
        top_k: i64,
        max_codes: i64,
    ) -> Result<(Vec<f32>, u32)> {
        self.check_speaker_embedding(speaker_embedding)?;
        // Get language ID
        let think = self.think_tokens(language)?;

        // Get codec special token IDs
        let codec_eos_id = self.config.talker_config.codec_eos_token_id as i64;
        let codec_pad_id = self.config.talker_config.codec_pad_id as i64;
        let codec_bos_id = self.config.talker_config.codec_bos_id as i64;
        let tts_pad_id = self.config.tts_pad_token_id as i64;
        let tts_bos_id = self.config.tts_bos_token_id as i64;
        let tts_eos_id = self.config.tts_eos_token_id as i64;

        tracing::debug!(
            "ICL voice clone: Language: {} (prefix {:?})",
            language,
            think
        );
        tracing::debug!("Reference text: \"{}\"", ref_text);
        tracing::debug!("Synthesis text: \"{}\"", text);
        tracing::debug!("Reference codec frames: {}", ref_codes.len());

        // Build token sequences for ref text and synth text
        let im_start = self.config.im_start_token_id as i64;
        let im_end = self.config.im_end_token_id as i64;
        let assistant_id = self.config.assistant_token_id as i64;

        let newline_tokens = self.tokenize("\n")?;
        let newline_id = newline_tokens.first().copied().unwrap_or(198) as i64;

        // Reference text: <|im_start|>assistant\n{ref_text}<|im_end|>\n
        let ref_text_tokens = self.tokenize(ref_text)?;
        let ref_text_ids: Vec<i64> = ref_text_tokens.iter().map(|&id| id as i64).collect();
        let mut ref_token_ids = vec![im_start, assistant_id, newline_id];
        ref_token_ids.extend_from_slice(&ref_text_ids);
        ref_token_ids.extend_from_slice(&[im_end, newline_id]);

        // Synthesis text: <|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n
        let synth_tokens = self.tokenize(text)?;
        let synth_ids: Vec<i64> = synth_tokens.iter().map(|&id| id as i64).collect();
        let mut synth_token_ids = vec![im_start, assistant_id, newline_id];
        synth_token_ids.extend_from_slice(&synth_ids);
        synth_token_ids.extend_from_slice(&[
            im_end,
            newline_id,
            im_start,
            assistant_id,
            newline_id,
        ]);

        tracing::debug!(
            "ref_text tokens: {}, synth_text tokens: {}",
            ref_token_ids.len(),
            synth_token_ids.len()
        );

        // Build ICL input embeddings
        tracing::debug!("Building ICL input embeddings...");
        let input_embeddings = self.talker.build_input_embeddings_with_icl(
            &ref_token_ids,
            &synth_token_ids,
            ref_codes,
            speaker_embedding,
            &think,
            tts_pad_id,
            tts_bos_id,
            tts_eos_id,
            codec_pad_id,
            codec_bos_id,
        );

        // Pre-compute tts_pad embedding for trailing text during generation
        let tts_pad_embed = self.talker.embed_text(&[tts_pad_id]);

        // Generate codes autoregressively
        tracing::debug!(
            "Generating audio codes (temp={}, top_k={}, max={})...",
            temperature,
            top_k,
            max_codes
        );
        let generated_codes = self.talker.generate_codes_traced(
            &input_embeddings,
            max_codes,
            Sampling { temperature, top_k },
            codec_eos_id,
            &tts_pad_embed,
            &mut (),
        );
        tracing::debug!("Generated {} code frames", generated_codes.len());

        // Decode the generated frames as the continuation of the reference.
        let sample_rate = 24000u32;
        let waveform = if generated_codes.is_empty() {
            tracing::warn!("No codes generated, returning silence");
            vec![0.0; sample_rate as usize * 2]
        } else {
            self.decode_codes_to_audio(&generated_codes, ref_codes)
                .unwrap_or_else(|| vec![0.0; sample_rate as usize * 2])
        };

        tracing::debug!(
            "Generated {} samples ({:.2} seconds)",
            waveform.len(),
            waveform.len() as f64 / sample_rate as f64
        );

        Ok((waveform, sample_rate))
    }
}

#[cfg(all(test, feature = "tch-backend"))]
mod tests {
    use super::*;
    use tch::nn::VarStore;

    fn inputs(n: i64, width: i64, shift: f32) -> Tensor {
        let data: Vec<f32> = (0..n * width)
            .map(|i| (i as f32 * 0.37 + shift).sin())
            .collect();
        Tensor::from_slice_f32(&data).view(&[1, n, width])
    }

    // Full causal pass without a KV cache, returning every position at once.
    fn full_pass(decoder: &Decoder<'_>, mut input: Tensor) -> Tensor {
        let mask = causal_mask(input.size()[1], Device::Cpu);
        for layer in decoder.layers {
            input = layer.forward(&input, decoder.rope, Some(&mask));
        }
        decoder.norm.forward(&input)
    }

    #[test]
    fn cached_decoding_matches_causal_pass_across_growth_and_reset() {
        let _guard = tch::no_grad_guard();
        tch::manual_seed(7);
        for kv_heads in [2, 4] {
            let vs = VarStore::new(tch::Device::Cpu);
            let layers: Vec<_> = (0..2)
                .map(|i| TransformerLayer::new(&vs.root().sub(i), 16, 32, 4, kv_heads, 4, 1e-6))
                .collect();
            let rope = RotaryEmbedding::new(4, 64, 10000., Device::Cpu);
            let norm = RMSNorm::new(&vs.root(), 16, 1e-6);
            let mut decoder = Decoder::new(&layers, &rope, &norm);

            for (prompt, length, shift) in [(7, 35, 0.), (2, 16, 2.), (1, 4, 4.)] {
                decoder.reset();
                let x = inputs(length, 16, shift);
                let reference = full_pass(&decoder, x.shallow_clone());
                let mut start = 0;
                for end in prompt..=length {
                    let actual = decoder.forward(x.narrow(1, start, end - start));
                    let expected = reference.narrow(1, end - 1, 1);
                    assert!(
                        actual
                            .as_tch()
                            .allclose(expected.as_tch(), 1e-4, 1e-5, false),
                        "kv_heads={kv_heads}, prompt={prompt}, end={end}"
                    );
                    start = end;
                }
            }
        }
    }

    #[test]
    fn predictor_matches_full_prefix_and_reuses_embeddings() {
        let _guard = tch::no_grad_guard();
        tch::manual_seed(12);
        let vs = VarStore::new(tch::Device::Cpu);
        let root = vs.root();
        let predictor = CodePredictor {
            code_embeddings: (0..15)
                .map(|i| inputs(32, 24, i as f32).squeeze_dim(0))
                .collect(),
            layers: vec![TransformerLayer::new(
                &root.sub("layer"),
                16,
                32,
                4,
                2,
                4,
                1e-6,
            )],
            norm: RMSNorm::new(&root, 16, 1e-6),
            lm_heads: (0..15).map(|i| Linear::new(&root.sub(i), 16, 32)).collect(),
            rotary_emb: RotaryEmbedding::new(4, 32, 10000., Device::Cpu),
            small_to_mtp_projection: Some(Linear::new(&root.sub("projection"), 24, 16)),
        };
        let mut decoder = Decoder::new(&predictor.layers, &predictor.rotary_emb, &predictor.norm);
        for shift in [0., 1.] {
            let main = inputs(1, 24, shift);
            let first = inputs(1, 24, shift + 1.);
            let mut prefix = Tensor::cat(&[main.shallow_clone(), first.shallow_clone()], 1);
            let mut expected = Vec::new();
            for (i, head) in predictor.lm_heads.iter().enumerate() {
                let projected = predictor
                    .small_to_mtp_projection
                    .as_ref()
                    .unwrap()
                    .forward(&prefix);
                let hidden = full_pass(&decoder, projected);
                let logits = head.forward(&hidden.select(1, prefix.size()[1] - 1));
                let id = logits.argmax(-1, false).int64_value(&[0]);
                expected.push(id);
                let row = predictor.code_embeddings[i].narrow(0, id, 1).unsqueeze(0);
                prefix = Tensor::cat(&[prefix, row], 1);
            }
            let (ids, sum) = predictor.generate_frame(
                &mut decoder,
                &main,
                &first,
                Sampling {
                    temperature: 0.,
                    top_k: 0,
                },
                &mut (),
            );
            assert_eq!(Tensor::cat(&ids, 0).to_vec_i64(), expected);
            assert_eq!(predictor.generate_codes(&main, &first, 0., 0), expected);
            let expected_sum = prefix.narrow(1, 1, 16).sum_dim(&[1], true);
            assert!(sum
                .as_tch()
                .allclose(expected_sum.as_tch(), 1e-5, 1e-5, false));
        }
    }

    #[test]
    fn raw_and_vocoder_codes_keep_frame_order_and_reference_prefix() {
        let frames = [
            Tensor::from_slice_i64(&[5, 6, 7]),
            Tensor::from_slice_i64(&[2500, 8, 9]),
        ];
        assert_eq!(host_frames(&frames), [vec![5, 6, 7], vec![2500, 8, 9]]);
        let plain = vocoder_input(&frames).unwrap();
        assert_eq!(plain.kind(), DType::Int64);
        assert_eq!(plain.size(), [1, 3, 2]);
        assert_eq!(plain.to_vec_i64(), [5, 2047, 6, 8, 7, 9]);

        let reference = [vec![1, 2, -1], vec![3], vec![4, 2047, 2048]];
        let prefix = reference_input(&reference, 3, Device::Cpu);
        assert_eq!(prefix.size(), [1, 3, 3]);
        assert_eq!(prefix.to_vec_i64(), [1, 3, 4, 2, 0, 2047, 0, 0, 2047]);
        assert!(vocoder_input(&[]).is_none());
        assert!(host_frames(&[]).is_empty());
    }

    #[test]
    fn reference_codebooks_preserve_frame_order_and_missing_groups() {
        let first = Tensor::from_slice_f32(&[1., 2., 3., 4.]).view(&[2, 2]);
        let second = Tensor::from_slice_f32(&[10., 20., 30., 40.]).view(&[2, 2]);
        let frames = [vec![1, 0], vec![0, 1], vec![1], vec![]];
        for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
            let reference =
                reference_embeddings(&frames, &first.to_dtype(dtype), &[second.to_dtype(dtype)]);
            assert_eq!(reference.kind(), dtype);
            assert_eq!(reference.size(), [1, 4, 2]);
            assert_eq!(reference.to_vec_f32(), [13., 24., 31., 42., 3., 4., 0., 0.]);
        }
    }

    #[test]
    fn sampling_keeps_one_id_per_row() {
        let logits = Tensor::from_slice_f32(&[2., 1., 0., 3.]).view(&[2, 2]);
        for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
            for (temperature, top_k) in [(0., 0), (0.9, 1)] {
                let ids = sample(logits.to_dtype(dtype), temperature, top_k);
                assert_eq!(ids.size(), [2]);
                assert_eq!(ids.to_vec_i64(), [0, 1]);
            }
        }
    }
}

// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Neural network layer implementations for Qwen3 TTS.
//!
//! This module implements the core neural network layers used by the
//! TTS model, including attention, MLP, normalization, and vocoder layers.

#[cfg(feature = "mlx")]
use crate::backend::mlx;
use crate::tensor::{DType, Device, Tensor};
use std::cell::RefCell;
use std::collections::HashMap;
#[cfg(feature = "tch-backend")]
use tch::nn;

#[cfg(feature = "tch-backend")]
mod int8;

/// Where a [`WeightLoader`] reads checkpoint tensors from.
#[derive(Clone, Copy)]
pub(crate) enum Checkpoint<'a> {
    /// The tensors stay in the map.
    Shared(&'a HashMap<String, Tensor>),
    /// A matrix leaves the map once a layer holds its own quantized copy.
    /// MLX keeps an evaluated tensor's data for as long as the map refers to
    /// it, so INT8 loading otherwise holds the whole BF16 model next to the
    /// 8-bit one until it is done.
    Releasing(&'a RefCell<HashMap<String, Tensor>>),
}

impl Checkpoint<'_> {
    pub(crate) fn get(&self, name: &str) -> Option<Tensor> {
        match self {
            Checkpoint::Shared(map) => map.get(name).map(Tensor::shallow_clone),
            Checkpoint::Releasing(map) => map.borrow().get(name).map(Tensor::shallow_clone),
        }
    }

    #[cfg(feature = "mlx")]
    fn release(&self, name: &str) {
        if let Checkpoint::Releasing(map) = self {
            map.borrow_mut().remove(name);
        }
    }
}

/// Prepare each parameter directly from the checkpoint, without first
/// building a full FP32 model on the accelerator.
pub(crate) struct WeightLoader<'a> {
    tensors: Checkpoint<'a>,
    pub(crate) device: Device,
    dtype: DType,
    pack_projections: bool,
    #[cfg(feature = "tch-backend")]
    quantizer: Option<int8::Quantizer>,
    #[cfg(feature = "mlx")]
    quantize: bool,
}

impl<'a> WeightLoader<'a> {
    pub(crate) fn new(tensors: &'a HashMap<String, Tensor>, device: Device, dtype: DType) -> Self {
        Self::reading(Checkpoint::Shared(tensors), device, dtype)
    }

    fn reading(tensors: Checkpoint<'a>, device: Device, dtype: DType) -> Self {
        Self {
            tensors,
            device,
            dtype,
            pack_projections: matches!(device, Device::Gpu(_)),
            #[cfg(feature = "tch-backend")]
            quantizer: None,
            #[cfg(feature = "mlx")]
            quantize: false,
        }
    }

    pub(crate) fn from_checkpoint(
        tensors: Checkpoint<'a>,
        device: Device,
        precision: crate::tensor::Precision,
    ) -> crate::error::Result<Self> {
        Ok(Self {
            #[cfg(feature = "tch-backend")]
            quantizer: if precision == crate::tensor::Precision::Int8 {
                Some(int8::Quantizer::new(tch::get_num_threads() as usize)?)
            } else {
                None
            },
            #[cfg(feature = "mlx")]
            quantize: precision == crate::tensor::Precision::Int8,
            ..Self::reading(tensors, device, precision.dtype())
        })
    }

    fn get_as(&self, name: &str, dtype: DType) -> Option<Tensor> {
        Some(self.tensors.get(name)?.to_device_dtype(self.device, dtype))
    }

    pub(crate) fn get(&self, name: &str) -> Option<Tensor> {
        self.get_as(name, self.dtype)
    }

    pub(crate) fn norm(&self, name: &str) -> Option<Tensor> {
        self.get_as(name, DType::Float32)
    }

    /// An RMSNorm layer set up for this loader's activation dtype.
    pub(crate) fn rms_norm(&self, name: &str, eps: f64) -> Option<RMSNorm> {
        Some(RMSNorm::from_weights(self.norm(name)?, eps).for_activations(self.dtype))
    }

    pub(crate) fn linear(&self, name: &str) -> Option<Linear> {
        self.linear_with_bias(name, None)
    }

    pub(crate) fn linear_with_bias(&self, name: &str, bias: Option<Tensor>) -> Option<Linear> {
        let linear = self.prepare_linear(&self.matrix(name)?, bias);
        self.release_quantized(name, &linear);
        Some(linear)
    }

    fn matrix(&self, name: &str) -> Option<Tensor> {
        let weight = self.tensors.get(name)?;
        match weight.size().as_slice() {
            [rows, cols] if *rows > 0 && *cols > 0 => Some(weight),
            _ => None,
        }
    }

    /// Drop the checkpoint's copy of a matrix that `linear` replaced with
    /// quantized data of its own.
    #[cfg_attr(not(feature = "mlx"), allow(unused_variables))]
    fn release_quantized(&self, name: &str, linear: &Linear) {
        #[cfg(feature = "mlx")]
        if matches!(linear.weight, LinearWeight::Quantized { .. }) {
            self.tensors.release(name);
        }
    }

    fn prepare_linear(&self, source: &Tensor, bias: Option<Tensor>) -> Linear {
        #[cfg(feature = "tch-backend")]
        if let Some(quantizer) = &self.quantizer {
            return Linear {
                weight: LinearWeight::Int8(Box::new(quantizer.quantize(source))),
                bias,
            };
        }
        #[cfg(feature = "mlx")]
        if self.quantize && source.size()[1] % QUANT_GROUP == 0 {
            // Quantize from FP32 values. Scales and biases take the activation
            // type, so that the product does not promote its input.
            let (weight, scales, biases) = mlx::ops::quantize(
                source.to_dtype(DType::Float32).as_mlx(),
                QUANT_GROUP as i32,
                QUANT_BITS,
            );
            let weight = Tensor::from_mlx(weight);
            let scales = Tensor::from_mlx(scales).to_dtype(self.dtype);
            let biases = Tensor::from_mlx(biases).to_dtype(self.dtype);
            for part in [&weight, &scales, &biases] {
                part.as_mlx().eval();
            }
            return Linear {
                weight: LinearWeight::Quantized {
                    weight,
                    scales,
                    biases,
                },
                bias,
            };
        }
        Linear::from_prepared(source.to_device_dtype(self.device, self.dtype), bias)
    }

    fn projections<const N: usize>(
        &self,
        prefix: &str,
        names: [&str; N],
    ) -> Option<Projections<N>> {
        let keys = names.map(|name| format!("{prefix}.{name}.weight"));
        let mut owned = Vec::with_capacity(N);
        for key in &keys {
            owned.push(self.matrix(key)?);
        }
        let sources: [&Tensor; N] = owned.iter().collect::<Vec<_>>().try_into().ok()?;
        let prepare = |w: &Tensor| self.prepare_linear(w, None);
        // Pack before transfer so CUDA only allocates the combined matrix.
        // Keep sharing checkpoint storage when no conversion is needed,
        // including BF16 checkpoints in MLX unified memory.
        let first = sources.first()?;
        #[cfg(feature = "tch-backend")]
        if let Some(quantizer) = &self.quantizer {
            if sources.iter().any(|w| w.size()[1] != first.size()[1]) {
                return None;
            }
            return Some(Projections::Packed {
                widths: sources.map(|w| w.size()[0]),
                linear: Linear {
                    weight: LinearWeight::Int8(Box::new(quantizer.quantize_group(&sources))),
                    bias: None,
                },
            });
        }
        if self.pack_projections
            && (first.device() != self.device || first.kind() != self.dtype)
            && sources
                .iter()
                .all(|w| w.device() == first.device() && w.kind() == first.kind())
        {
            let packed = Tensor::cat(&sources.map(Tensor::shallow_clone), 0);
            Some(Projections::Packed {
                widths: sources.map(|w| w.size()[0]),
                linear: prepare(&packed),
            })
        } else {
            let linears = sources.map(prepare);
            for (key, linear) in keys.iter().zip(&linears) {
                self.release_quantized(key, linear);
            }
            Some(Projections::Separate(linears))
        }
    }
}

/// RMS Normalization layer.
pub struct RMSNorm {
    weight: Tensor,
    /// The weight in a reduced activation dtype (MLX only). See `for_activations`.
    #[cfg(feature = "mlx")]
    reduced: Option<Tensor>,
    eps: f64,
}

impl RMSNorm {
    /// Create a new RMSNorm layer.
    #[cfg(feature = "tch-backend")]
    pub fn new(vs: &nn::Path, hidden_size: i64, eps: f64) -> Self {
        let weight = vs.var("weight", &[hidden_size], nn::Init::Const(1.0));
        Self {
            weight: Tensor::from_tch(weight),
            eps,
        }
    }

    /// Load RMSNorm from pre-loaded weights.
    pub fn from_weights(weight: Tensor, eps: f64) -> Self {
        // Convert to float32 for stable computation
        Self {
            weight: weight.to_dtype(DType::Float32),
            #[cfg(feature = "mlx")]
            reduced: None,
            eps,
        }
    }

    /// Prepare for inputs of `dtype`. The MLX kernel sums squares and scales
    /// in FP32 whatever the input type, and writes the common type of input
    /// and weight. With a weight of the input's type it reads and writes the
    /// reduced type directly, which gives the same values as converting to
    /// FP32 and back but without the two conversion kernels.
    #[allow(unused_mut, unused_variables)]
    pub(crate) fn for_activations(mut self, dtype: DType) -> Self {
        #[cfg(feature = "mlx")]
        if dtype != DType::Float32 {
            let reduced = self.weight.to_dtype(dtype);
            // Only when the weight survives the conversion unchanged.
            if reduced.to_dtype(DType::Float32).to_vec_f32() == self.weight.to_vec_f32() {
                self.reduced = Some(reduced);
            }
        }
        self
    }

    /// Apply RMS normalization.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        // Use MLX fused RMS norm kernel for better performance on Apple Silicon
        #[cfg(feature = "mlx")]
        {
            if let Some(weight) = self.reduced.as_ref().filter(|w| w.kind() == x.kind()) {
                return Tensor::from_mlx(mlx::ops::fast_rms_norm(
                    x.as_mlx(),
                    weight.as_mlx(),
                    self.eps as f32,
                ));
            }
            Tensor::from_mlx(mlx::ops::fast_rms_norm(
                x.to_dtype(DType::Float32).as_mlx(),
                self.weight.as_mlx(),
                self.eps as f32,
            ))
            .to_dtype(x.kind())
        }
        #[cfg(not(feature = "mlx"))]
        {
            let x_f32 = x.to_dtype(DType::Float32);

            // Calculate RMS: sqrt(mean(x^2) + eps)
            let variance = x_f32.pow_scalar(2.0).mean_dim(&[-1], true);
            let rms = (variance + self.eps).sqrt();

            // Clamp RMS to avoid division by zero
            let rms = rms.clamp_min(1e-8);

            // Normalize and scale
            let normalized = &x_f32 / &rms;
            let output = normalized * &self.weight;

            output.to_dtype(x.kind())
        }
    }
}

enum LinearWeight {
    Dense(Tensor),
    #[cfg(feature = "tch-backend")]
    Int8(Box<int8::Int8Weight>),
    /// 8-bit affine weights for MLX's quantized matrix product.
    #[cfg(feature = "mlx")]
    Quantized {
        weight: Tensor,
        scales: Tensor,
        biases: Tensor,
    },
}

/// MLX quantizes each row in groups of this many columns.
#[cfg(feature = "mlx")]
const QUANT_GROUP: i64 = 64;
#[cfg(feature = "mlx")]
const QUANT_BITS: i32 = 8;

/// Linear layer with optional bias.
pub struct Linear {
    weight: LinearWeight,
    bias: Option<Tensor>,
}

impl Linear {
    /// Create a new Linear layer with Xavier initialization.
    #[cfg(feature = "tch-backend")]
    pub fn new(vs: &nn::Path, in_features: i64, out_features: i64) -> Self {
        // Use Xavier/Glorot uniform initialization as a reasonable default
        let std = (2.0 / (in_features + out_features) as f64).sqrt();
        let weight = vs.var(
            "weight",
            &[out_features, in_features],
            nn::Init::Uniform { lo: -std, up: std },
        );
        Self::from_prepared(Tensor::from_tch(weight), None)
    }

    /// Load Linear from pre-loaded weight tensor (no bias).
    pub fn from_weights(weight: Tensor) -> Self {
        // Convert to float32 for stable computation
        Self::from_prepared(weight.to_dtype(DType::Float32), None)
    }

    /// Load Linear from pre-loaded weight and bias tensors.
    pub fn from_weights_with_bias(weight: Tensor, bias: Tensor) -> Self {
        Self::from_prepared(
            weight.to_dtype(DType::Float32),
            Some(bias.to_dtype(DType::Float32)),
        )
    }

    // The loader has already selected the storage and compute dtype.
    pub(crate) fn from_prepared(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self {
            weight: LinearWeight::Dense(weight),
            bias,
        }
    }

    /// Apply linear transformation: x @ W^T + bias.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let out = match &self.weight {
            LinearWeight::Dense(weight) => x.matmul(&weight.tr()),
            #[cfg(feature = "tch-backend")]
            LinearWeight::Int8(weight) => weight.forward(x),
            #[cfg(feature = "mlx")]
            LinearWeight::Quantized {
                weight,
                scales,
                biases,
            } => Tensor::from_mlx(mlx::ops::quantized_matmul(
                x.as_mlx(),
                weight.as_mlx(),
                scales.as_mlx(),
                biases.as_mlx(),
                QUANT_GROUP as i32,
                QUANT_BITS,
            )),
        };
        if let Some(ref bias) = self.bias {
            &out + bias
        } else {
            out
        }
    }
}

/// Bias-free projections with a common input. The packed form issues one
/// matrix product and splits the result into views, even for unequal GQA widths.
enum Projections<const N: usize> {
    Separate([Linear; N]),
    Packed { linear: Linear, widths: [i64; N] },
}

impl<const N: usize> Projections<N> {
    fn forward(&self, input: &Tensor) -> [Tensor; N] {
        match self {
            Self::Separate(layers) => layers.each_ref().map(|layer| layer.forward(input)),
            Self::Packed { linear, widths } => {
                let output = linear.forward(input);
                let mut offset = 0;
                widths.map(|width| {
                    let part = output.narrow(-1, offset, width);
                    offset += width;
                    part
                })
            }
        }
    }
}

/// Rotary Position Embedding (RoPE).
#[allow(dead_code)]
pub struct RotaryEmbedding {
    cos_cache: Tensor,
    sin_cache: Tensor,
    dim: i64,
    _theta: f64,
}

impl RotaryEmbedding {
    /// Create new rotary embeddings with the given dimension and max sequence length.
    pub fn new(dim: i64, max_seq_len: i64, theta: f64, device: Device) -> Self {
        let half_dim = dim / 2;

        // Create inverse frequencies
        let inv_freq: Vec<f32> = (0..half_dim)
            .map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / dim as f32))
            .collect();
        let inv_freq = Tensor::from_slice_f32(&inv_freq).to_device(device);

        // Create position indices
        let positions: Vec<f32> = (0..max_seq_len).map(|i| i as f32).collect();
        let positions = Tensor::from_slice_f32(&positions)
            .view(&[max_seq_len, 1])
            .to_device(device);

        // Compute frequencies: positions * inv_freq (outer product)
        let freqs = positions.matmul(&inv_freq.view(&[1, half_dim]));

        // Compute cos and sin caches
        let cos_cache = freqs.cos();
        let sin_cache = freqs.sin();

        Self {
            cos_cache,
            sin_cache,
            dim,
            _theta: theta,
        }
    }

    /// Apply rotary embedding to query and key tensors.
    pub fn forward(&self, q: &Tensor, k: &Tensor, seq_len: i64) -> (Tensor, Tensor) {
        self.forward_at(q, k, seq_len, 0)
    }

    #[allow(unused_variables)]
    fn forward_at(&self, q: &Tensor, k: &Tensor, seq_len: i64, offset: i64) -> (Tensor, Tensor) {
        // Use MLX fused RoPE kernel for better performance on Apple Silicon
        #[cfg(feature = "mlx")]
        {
            // fast_rope applies RoPE using dim -2 as the sequence dimension.
            // Our inputs are [batch, heads, seq, head_dim], where dim -2 = seq.
            // Do NOT transpose — the layout is already correct.
            let base = Some(self._theta as f32);

            let q_rope = Tensor::from_mlx(mlx::ops::fast_rope(
                q.as_mlx(),
                self.dim as i32,
                false, // GPT-NeoX style (not traditional)
                base,
                1.0, // scale
                offset as i32,
            ));
            let k_rope = Tensor::from_mlx(mlx::ops::fast_rope(
                k.as_mlx(),
                self.dim as i32,
                false,
                base,
                1.0,
                offset as i32,
            ));

            (q_rope, k_rope)
        }
        #[cfg(not(feature = "mlx"))]
        {
            let cos = self.cos_cache.narrow(0, offset, seq_len);
            let sin = self.sin_cache.narrow(0, offset, seq_len);

            let q_embed = self.apply_rope(q, &cos, &sin);
            let k_embed = self.apply_rope(k, &cos, &sin);

            (q_embed, k_embed)
        }
    }

    #[cfg(not(feature = "mlx"))]
    fn apply_rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
        let half_dim = self.dim / 2;

        // x has shape [batch, heads, seq, dim]
        // cos/sin have shape [seq, half_dim]
        // We need to reshape cos/sin for broadcasting: [1, 1, seq, half_dim]

        // Split into first and second half along last dimension
        let x1 = x.narrow(-1, 0, half_dim); // [batch, heads, seq, half_dim]
        let x2 = x.narrow(-1, half_dim, half_dim); // [batch, heads, seq, half_dim]

        // Reshape cos/sin for broadcasting: [seq, half_dim] -> [1, 1, seq, half_dim]
        let cos = cos.view(&[1, 1, -1, half_dim]);
        let sin = sin.view(&[1, 1, -1, half_dim]);

        // Apply rotation to each half:
        // out1 = x1 * cos - x2 * sin
        // out2 = x1 * sin + x2 * cos
        let out1 = &x1 * &cos - &x2 * &sin;
        let out2 = &x1 * &sin + &x2 * &cos;

        // Concatenate back
        Tensor::cat(&[out1, out2], -1)
    }
}

/// Per-layer state of a single autoregressive sequence. Keys are already
/// rotated. Both tensors keep the compact [batch, kv_heads, time, dim] shape.
#[derive(Default)]
pub(crate) struct KvCache {
    len: i64,
    buffers: Option<(Tensor, Tensor)>,
}

impl KvCache {
    /// Start a new sequence, retaining the allocated storage for the predictor.
    pub(crate) fn reset(&mut self) {
        self.len = 0;
        #[cfg(feature = "mlx")]
        {
            self.buffers = None;
        }
    }

    #[cfg(feature = "tch-backend")]
    fn append(&mut self, key: Tensor, value: Tensor) -> (Tensor, Tensor) {
        let mut shape = key.size();
        let added = shape[2];
        let end = self.len + added;
        // Grow geometrically. Avoid copying the prefix on every decode step
        // or reserving max_codes worth of memory for short utterances.
        if self.buffers.as_ref().is_none_or(|(k, _)| k.size()[2] < end) {
            shape[2] = (end as usize).next_power_of_two().max(16) as i64;
            let allocate = || Tensor::zeros(&shape, key.kind(), key.device());
            let buffers = (allocate(), allocate());
            if let Some((old_k, old_v)) = self.buffers.take() {
                buffers
                    .0
                    .as_tch()
                    .narrow(2, 0, self.len)
                    .copy_(&old_k.as_tch().narrow(2, 0, self.len));
                buffers
                    .1
                    .as_tch()
                    .narrow(2, 0, self.len)
                    .copy_(&old_v.as_tch().narrow(2, 0, self.len));
            }
            self.buffers = Some(buffers);
        }
        let (k, v) = self.buffers.as_ref().unwrap();
        k.as_tch().narrow(2, self.len, added).copy_(key.as_tch());
        v.as_tch().narrow(2, self.len, added).copy_(value.as_tch());
        self.len = end;
        (k.narrow(2, 0, end), v.narrow(2, 0, end))
    }

    #[cfg(feature = "mlx")]
    fn append(&mut self, key: Tensor, value: Tensor) -> (Tensor, Tensor) {
        self.len += key.size()[2];
        let (k, v) = match self.buffers.take() {
            Some((k, v)) => (Tensor::cat(&[k, key], 2), Tensor::cat(&[v, value], 2)),
            None => (key, value),
        };
        self.buffers = Some((k.shallow_clone(), v.shallow_clone()));
        (k, v)
    }
}

/// Qwen3 normalizes queries and keys per head (RMS norm over `head_dim`).
/// Takes (batch, seq, heads, head_dim) and returns FP32 whatever the input
/// type. The weight has either one entry per position of a head, or one per
/// position of every head.
fn head_norm(x: Tensor, weight: Option<&Tensor>, heads: i64, head_dim: i64) -> Tensor {
    const EPS: f64 = 1e-6;
    let Some(weight) = weight else {
        return x.to_dtype(DType::Float32);
    };
    let shape = weight.size();
    let per_head = shape == [heads * head_dim];
    // One fused kernel instead of seven elementwise ones. It computes in
    // FP32 and returns the weight's type, so the input needs no conversion.
    #[cfg(feature = "mlx")]
    if shape == [head_dim] && !per_head {
        return Tensor::from_mlx(mlx::ops::fast_rms_norm(
            x.as_mlx(),
            weight.as_mlx(),
            EPS as f32,
        ));
    }
    let x = x.to_dtype(DType::Float32);
    let variance = x.pow_scalar(2.0).mean_dim(&[-1], true);
    let rms = (variance + EPS).sqrt().clamp_min(1e-8);
    let normalized = x / rms;
    if per_head {
        // Reshape from [heads * head_dim] to [1, 1, heads, head_dim]
        normalized * weight.view(&[1, 1, heads, head_dim])
    } else if shape == [head_dim] {
        normalized * weight
    } else {
        tracing::warn!("Unexpected q/k norm shape {shape:?}");
        normalized
    }
}

/// Multi-Head Attention with Grouped Query Attention (GQA) support.
pub struct Attention {
    qkv: Projections<3>,
    o_proj: Linear,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
}

impl Attention {
    /// Create a new grouped-query attention module.
    #[cfg(feature = "tch-backend")]
    pub fn new(
        vs: &nn::Path,
        hidden_size: i64,
        num_heads: i64,
        num_kv_heads: i64,
        head_dim: i64,
    ) -> Self {
        Self {
            qkv: Projections::Separate([
                Linear::new(&vs.sub("q_proj"), hidden_size, num_heads * head_dim),
                Linear::new(&vs.sub("k_proj"), hidden_size, num_kv_heads * head_dim),
                Linear::new(&vs.sub("v_proj"), hidden_size, num_kv_heads * head_dim),
            ]),
            o_proj: Linear::new(&vs.sub("o_proj"), num_heads * head_dim, hidden_size),
            q_norm: None,
            k_norm: None,
            num_heads,
            num_kv_heads,
            head_dim,
        }
    }

    /// Load Attention from pre-loaded weights.
    pub fn from_weights(
        weights: &HashMap<String, Tensor>,
        prefix: &str,
        _hidden_size: i64,
        num_heads: i64,
        num_kv_heads: i64,
        head_dim: i64,
        device: Device,
    ) -> Option<Self> {
        Self::load(
            &WeightLoader::new(weights, device, DType::Float32),
            prefix,
            num_heads,
            num_kv_heads,
            head_dim,
        )
    }

    fn load(
        weights: &WeightLoader<'_>,
        prefix: &str,
        num_heads: i64,
        num_kv_heads: i64,
        head_dim: i64,
    ) -> Option<Self> {
        Some(Self {
            qkv: weights.projections(prefix, ["q_proj", "k_proj", "v_proj"])?,
            o_proj: weights.linear(&format!("{prefix}.o_proj.weight"))?,
            q_norm: weights.norm(&format!("{prefix}.q_norm.weight")),
            k_norm: weights.norm(&format!("{prefix}.k_norm.weight")),
            num_heads,
            num_kv_heads,
            head_dim,
        })
    }

    /// Apply multi-head attention with rotary embeddings.
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        rotary_emb: &RotaryEmbedding,
        attention_mask: Option<&Tensor>,
    ) -> Tensor {
        self.forward_with_cache(hidden_states, rotary_emb, attention_mask, None)
    }

    fn forward_with_cache(
        &self,
        hidden_states: &Tensor,
        rotary_emb: &RotaryEmbedding,
        attention_mask: Option<&Tensor>,
        cache: Option<&mut KvCache>,
    ) -> Tensor {
        let size = hidden_states.size();
        let batch_size = size[0];
        let seq_len = size[1];

        // Project Q, K, V
        // Normalize and rotate in FP32. FP16 can overflow before the RMS reduction.
        let [query, key, value] = self.qkv.forward(hidden_states);

        // Split into heads: (batch, seq, heads, head_dim)
        let query = query.view(&[batch_size, seq_len, self.num_heads, self.head_dim]);
        let key = key.view(&[batch_size, seq_len, self.num_kv_heads, self.head_dim]);
        let value = value.view(&[batch_size, seq_len, self.num_kv_heads, self.head_dim]);

        // Apply Q/K normalization if present (RMS norm per head), while the
        // projection output is still contiguous, then move heads forward:
        // (batch, heads, seq, head_dim)
        let query =
            head_norm(query, self.q_norm.as_ref(), self.num_heads, self.head_dim).transpose(1, 2);
        let key =
            head_norm(key, self.k_norm.as_ref(), self.num_kv_heads, self.head_dim).transpose(1, 2);
        let value = value.transpose(1, 2);

        let offset = cache.as_ref().map_or(0, |c| c.len);
        let (query, key) = rotary_emb.forward_at(&query, &key, seq_len, offset);
        // Cache K and V in the projection dtype. Only convert new positions.
        let dtype = value.kind();
        let query = query.to_dtype(dtype);
        let key = key.to_dtype(dtype);
        let (key, value) = match cache {
            Some(cache) => cache.append(key, value),
            None => (key, value),
        };

        // Compute attention
        #[cfg(feature = "mlx")]
        let attn_output = {
            // Use MLX fused scaled dot-product attention kernel
            let scale = 1.0 / (self.head_dim as f64).sqrt();
            let mask = attention_mask.map(|m| m.to_dtype(dtype));
            Tensor::from_mlx(mlx::ops::fast_scaled_dot_product_attention(
                query.as_mlx(),
                key.as_mlx(),
                value.as_mlx(),
                scale as f32,
                mask.as_ref().map(|m| m.as_mlx()),
            ))
        };
        #[cfg(not(feature = "mlx"))]
        let attn_output = {
            let scale = (self.head_dim as f64).sqrt();
            // Group queries by KV head, avoiding expansion of the entire
            // key/value history at every token. Restore heads for mask broadcast.
            let kv_len = key.size()[2];
            let grouped_len = (self.num_heads / self.num_kv_heads) * seq_len;
            let query = query.reshape(&[batch_size, self.num_kv_heads, grouped_len, self.head_dim]);
            let attn_weights = query
                .matmul(&key.transpose(-2, -1))
                .to_dtype(DType::Float32)
                .view(&[batch_size, self.num_heads, seq_len, kv_len])
                / scale;

            // Clamp attention weights to prevent overflow in softmax
            let attn_weights = attn_weights.clamp(-100.0, 100.0);

            // Apply attention mask if provided
            let attn_weights = if let Some(mask) = attention_mask {
                attn_weights + mask
            } else {
                attn_weights
            };

            // Softmax with numerical stability
            let attn_weights = attn_weights.softmax(-1).to_dtype(dtype);

            // Apply attention to values
            attn_weights
                .view(&[batch_size, self.num_kv_heads, grouped_len, kv_len])
                .matmul(&value)
                .view(&[batch_size, self.num_heads, seq_len, self.head_dim])
        };

        // Reshape back: (batch, heads, seq, head_dim) -> (batch, seq, hidden)
        let attn_output = attn_output.transpose(1, 2).contiguous().view(&[
            batch_size,
            seq_len,
            self.num_heads * self.head_dim,
        ]);

        // Output projection
        self.o_proj.forward(&attn_output)
    }

    /// Forward with debug output
    #[cfg(feature = "tch-backend")]
    pub fn forward_debug(
        &self,
        hidden_states: &Tensor,
        rotary_emb: &RotaryEmbedding,
        attention_mask: Option<&Tensor>,
    ) -> Tensor {
        use tch::Kind;

        let check_nan = |name: &str, t: &Tensor| {
            let mean: f64 = t.as_tch().mean(Kind::Float).try_into().unwrap_or(f64::NAN);
            tracing::debug!("attn {}: mean={:.6} nan={}", name, mean, mean.is_nan());
        };

        let size = hidden_states.size();
        let batch_size = size[0];
        let seq_len = size[1];

        // Project Q, K, V
        // Square and rotate in FP32. FP16 can overflow before the RMS reduction.
        let [query, key, value] = self.qkv.forward(hidden_states);
        let query = query.to_dtype(DType::Float32);
        let key = key.to_dtype(DType::Float32);
        check_nan("q_proj", &query);
        check_nan("k_proj", &key);
        check_nan("v_proj", &value);

        // Reshape to (batch, heads, seq, head_dim)
        let query = query
            .view(&[batch_size, seq_len, self.num_heads, self.head_dim])
            .transpose(1, 2);
        let key = key
            .view(&[batch_size, seq_len, self.num_kv_heads, self.head_dim])
            .transpose(1, 2);
        let value = value
            .view(&[batch_size, seq_len, self.num_kv_heads, self.head_dim])
            .transpose(1, 2);

        // Apply Q/K normalization if present
        let query = if let Some(ref q_norm) = self.q_norm {
            let eps = 1e-6;
            let variance = query.pow_scalar(2.0).mean_dim(&[-1], true);
            let rms = (variance + eps).sqrt().clamp_min(1e-8);
            let normalized = &query / &rms;
            check_nan("q_normalized", &normalized);
            let q_norm_shape = q_norm.size();
            if q_norm_shape.len() == 1 && q_norm_shape[0] == self.head_dim {
                let result = &normalized * q_norm;
                check_nan("q_after_norm", &result);
                result
            } else {
                normalized
            }
        } else {
            query
        };
        let key = if let Some(ref k_norm) = self.k_norm {
            let eps = 1e-6;
            let variance = key.pow_scalar(2.0).mean_dim(&[-1], true);
            let rms = (variance + eps).sqrt().clamp_min(1e-8);
            let normalized = &key / &rms;
            let k_norm_shape = k_norm.size();
            if k_norm_shape.len() == 1 && k_norm_shape[0] == self.head_dim {
                &normalized * k_norm
            } else {
                normalized
            }
        } else {
            key
        };
        check_nan("after_qk_norm", &query);

        // Apply rotary embeddings
        let (query, key) = rotary_emb.forward(&query, &key, seq_len);
        check_nan("after_rope_q", &query);
        check_nan("after_rope_k", &key);

        // Expand KV heads for GQA if needed
        let (key, value) = if self.num_kv_heads != self.num_heads {
            let repeat_factor = self.num_heads / self.num_kv_heads;
            let key = key
                .unsqueeze(2)
                .expand(
                    &[
                        batch_size,
                        self.num_kv_heads,
                        repeat_factor,
                        seq_len,
                        self.head_dim,
                    ],
                    false,
                )
                .reshape(&[batch_size, self.num_heads, seq_len, self.head_dim]);
            let value = value
                .unsqueeze(2)
                .expand(
                    &[
                        batch_size,
                        self.num_kv_heads,
                        repeat_factor,
                        seq_len,
                        self.head_dim,
                    ],
                    false,
                )
                .reshape(&[batch_size, self.num_heads, seq_len, self.head_dim]);
            (key, value)
        } else {
            (key, value)
        };

        // Compute attention scores
        let scale = (self.head_dim as f64).sqrt();
        let attn_weights = query.matmul(&key.transpose(-2, -1)) / scale;
        check_nan("attn_scores", &attn_weights);

        // Apply attention mask if provided
        let attn_weights = if let Some(mask) = attention_mask {
            attn_weights + mask
        } else {
            attn_weights
        };
        check_nan("attn_masked", &attn_weights);

        // Softmax
        let attn_weights = attn_weights.softmax(-1).to_dtype(value.kind());
        check_nan("attn_softmax", &attn_weights);

        // Apply attention to values
        let attn_output = attn_weights.matmul(&value);
        check_nan("attn_output", &attn_output);

        // Reshape back
        let attn_output = attn_output.transpose(1, 2).contiguous().view(&[
            batch_size,
            seq_len,
            self.num_heads * self.head_dim,
        ]);

        // Output projection
        let result = self.o_proj.forward(&attn_output);
        check_nan("o_proj", &result);
        result
    }
}

/// SwiGLU MLP layer.
pub struct MLP {
    gate_up: Projections<2>,
    down_proj: Linear,
}

impl MLP {
    /// Create a new SwiGLU MLP.
    #[cfg(feature = "tch-backend")]
    pub fn new(vs: &nn::Path, hidden_size: i64, intermediate_size: i64) -> Self {
        Self {
            gate_up: Projections::Separate([
                Linear::new(&vs.sub("gate_proj"), hidden_size, intermediate_size),
                Linear::new(&vs.sub("up_proj"), hidden_size, intermediate_size),
            ]),
            down_proj: Linear::new(&vs.sub("down_proj"), intermediate_size, hidden_size),
        }
    }

    /// Load MLP from pre-loaded weights.
    pub fn from_weights(
        weights: &HashMap<String, Tensor>,
        prefix: &str,
        device: Device,
    ) -> Option<Self> {
        Self::load(&WeightLoader::new(weights, device, DType::Float32), prefix)
    }

    fn load(weights: &WeightLoader<'_>, prefix: &str) -> Option<Self> {
        Some(Self {
            gate_up: weights.projections(prefix, ["gate_proj", "up_proj"])?,
            down_proj: weights.linear(&format!("{prefix}.down_proj.weight"))?,
        })
    }

    /// Apply SwiGLU MLP: down(silu(gate(x)) * up(x)).
    pub fn forward(&self, x: &Tensor) -> Tensor {
        // SwiGLU: down(silu(gate(x)) * up(x))
        let [gate, up] = self.gate_up.forward(x);
        let hidden = gate.silu() * up;
        self.down_proj.forward(&hidden)
    }
}

/// Single Transformer decoder layer.
pub struct TransformerLayer {
    self_attn: Attention,
    mlp: MLP,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
}

impl TransformerLayer {
    /// Create a new transformer decoder layer.
    #[cfg(feature = "tch-backend")]
    pub fn new(
        vs: &nn::Path,
        hidden_size: i64,
        intermediate_size: i64,
        num_heads: i64,
        num_kv_heads: i64,
        head_dim: i64,
        rms_norm_eps: f64,
    ) -> Self {
        Self {
            self_attn: Attention::new(
                &vs.sub("self_attn"),
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
            ),
            mlp: MLP::new(&vs.sub("mlp"), hidden_size, intermediate_size),
            input_layernorm: RMSNorm::new(&vs.sub("input_layernorm"), hidden_size, rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(
                &vs.sub("post_attention_layernorm"),
                hidden_size,
                rms_norm_eps,
            ),
        }
    }

    /// Load TransformerLayer from pre-loaded weights.
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        weights: &HashMap<String, Tensor>,
        prefix: &str,
        _hidden_size: i64,
        _intermediate_size: i64,
        num_heads: i64,
        num_kv_heads: i64,
        head_dim: i64,
        rms_norm_eps: f64,
        device: Device,
    ) -> Option<Self> {
        Self::load(
            &WeightLoader::new(weights, device, DType::Float32),
            prefix,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
        )
    }

    pub(crate) fn load(
        weights: &WeightLoader<'_>,
        prefix: &str,
        num_heads: i64,
        num_kv_heads: i64,
        head_dim: i64,
        rms_norm_eps: f64,
    ) -> Option<Self> {
        let self_attn = Attention::load(
            weights,
            &format!("{prefix}.self_attn"),
            num_heads,
            num_kv_heads,
            head_dim,
        )?;
        let mlp = MLP::load(weights, &format!("{prefix}.mlp"))?;
        Some(Self {
            self_attn,
            mlp,
            input_layernorm: weights
                .rms_norm(&format!("{prefix}.input_layernorm.weight"), rms_norm_eps)?,
            post_attention_layernorm: weights.rms_norm(
                &format!("{prefix}.post_attention_layernorm.weight"),
                rms_norm_eps,
            )?,
        })
    }

    /// Apply the transformer layer (attention + MLP with residuals).
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        rotary_emb: &RotaryEmbedding,
        attention_mask: Option<&Tensor>,
    ) -> Tensor {
        self.forward_with_cache(hidden_states, rotary_emb, attention_mask, None)
    }

    pub(crate) fn forward_with_cache(
        &self,
        hidden_states: &Tensor,
        rotary_emb: &RotaryEmbedding,
        attention_mask: Option<&Tensor>,
        cache: Option<&mut KvCache>,
    ) -> Tensor {
        // Self-attention with residual
        let residual = hidden_states;
        let hidden = self.input_layernorm.forward(hidden_states);
        let hidden = self
            .self_attn
            .forward_with_cache(&hidden, rotary_emb, attention_mask, cache);
        let hidden = residual + hidden;

        // MLP with residual
        let residual = &hidden;
        let hidden_norm = self.post_attention_layernorm.forward(&hidden);
        let hidden = self.mlp.forward(&hidden_norm);

        residual + hidden
    }

    /// Forward with debug output (for first layer only)
    #[cfg(feature = "tch-backend")]
    pub fn forward_debug(
        &self,
        hidden_states: &Tensor,
        rotary_emb: &RotaryEmbedding,
        attention_mask: Option<&Tensor>,
    ) -> Tensor {
        let check_nan = |name: &str, t: &Tensor| {
            let mean: f64 = t
                .as_tch()
                .mean(tch::Kind::Float)
                .try_into()
                .unwrap_or(f64::NAN);
            let has_nan = mean.is_nan();
            tracing::debug!("{}: mean={:.6} nan={}", name, mean, has_nan);
        };

        check_nan("input", hidden_states);

        // Self-attention with residual
        let residual = hidden_states;
        let hidden = self.input_layernorm.forward(hidden_states);
        check_nan("after_layernorm", &hidden);

        // Use attention debug
        let hidden = self
            .self_attn
            .forward_debug(&hidden, rotary_emb, attention_mask);
        check_nan("after_attn", &hidden);

        let hidden = residual + hidden;
        check_nan("after_residual1", &hidden);

        // MLP with residual
        let residual = &hidden;
        let hidden_norm = self.post_attention_layernorm.forward(&hidden);
        check_nan("after_post_ln", &hidden_norm);

        let hidden = self.mlp.forward(&hidden_norm);
        check_nan("after_mlp", &hidden);

        let output = residual + hidden;
        check_nan("output", &output);

        output
    }
}

/// Snake activation function for vocoder.
/// snake(x) = x + (1/alpha) * sin(alpha * x)^2
pub fn snake_activation(x: &Tensor, alpha: &Tensor) -> Tensor {
    let sin_part = (x * alpha).sin();
    let sin_sq = sin_part.pow_scalar(2.0);
    x + (sin_sq / alpha)
}

/// 1D Convolution layer.
#[cfg(feature = "tch-backend")]
pub fn conv1d(
    vs: &nn::Path,
    in_channels: i64,
    out_channels: i64,
    kernel_size: i64,
    config: nn::ConvConfig,
) -> nn::Conv1D {
    nn::conv1d(vs, in_channels, out_channels, kernel_size, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Precision;

    #[test]
    fn reduced_precision_preserves_cache_dtype_and_normalizes_in_fp32() {
        let device = Device::select("cpu").unwrap();
        let matrix = |rows, cols| {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (i as f32 * 0.37).sin() * 0.1)
                .collect();
            Tensor::from_slice_f32(&data).view(&[rows, cols])
        };
        let mut weights = HashMap::new();
        for (index, (name, rows, cols)) in [
            ("self_attn.q_proj", 16, 16),
            ("self_attn.k_proj", 8, 16),
            ("self_attn.v_proj", 8, 16),
            ("self_attn.o_proj", 16, 16),
            ("mlp.gate_proj", 32, 16),
            ("mlp.up_proj", 32, 16),
            ("mlp.down_proj", 16, 32),
        ]
        .into_iter()
        .enumerate()
        {
            weights.insert(
                format!("test.{name}.weight"),
                matrix(rows, cols) * (1.0 - 0.1 * index as f64),
            );
        }
        for (name, width) in [
            ("input_layernorm", 16),
            ("post_attention_layernorm", 16),
            ("self_attn.q_norm", 4),
            ("self_attn.k_norm", 4),
        ] {
            weights.insert(
                format!("test.{name}.weight"),
                Tensor::ones(&[width], DType::Float32, device),
            );
        }
        let rope = RotaryEmbedding::new(4, 32, 10000., device);
        let input = matrix(17, 16).unsqueeze(0);
        let mask = Tensor::zeros(&[16, 16], DType::Float32, device)
            .masked_fill(
                &Tensor::ones(&[16, 16], DType::Bool, device).triu(1),
                f64::NEG_INFINITY,
            )
            .view(&[1, 1, 16, 16]);
        let run = |precision: Precision, pack: bool| {
            precision.check(device).unwrap();
            let dtype = precision.dtype();
            // Exercise the GPU loader policy on the CPU. Force a conversion so
            // each precision can use the packed path without duplicating weights.
            let source = if dtype == DType::Float32 {
                DType::Float16
            } else {
                DType::Float32
            };
            let checkpoint = weights
                .iter()
                .map(|(name, w)| (name.clone(), w.to_dtype(source)))
                .collect();
            let mut loader = WeightLoader::new(&checkpoint, device, dtype);
            loader.pack_projections = pack;
            let layer = TransformerLayer::load(&loader, "test", 4, 2, 4, 1e-6).unwrap();
            assert_eq!(
                matches!(layer.self_attn.qkv, Projections::Packed { .. }),
                pack
            );
            assert_eq!(
                matches!(layer.mlp.gate_up, Projections::Packed { .. }),
                pack
            );
            let qkv = match &layer.self_attn.qkv {
                Projections::Separate(layers) => &layers[0],
                Projections::Packed { linear, .. } => linear,
            };
            assert!(matches!(&qkv.weight, LinearWeight::Dense(w) if w.kind() == dtype));
            assert_eq!(
                layer.self_attn.k_norm.as_ref().unwrap().kind(),
                DType::Float32
            );
            assert_eq!(layer.input_layernorm.weight.kind(), DType::Float32);
            // Squaring 512 in FP16 would overflow and collapse the result to zero.
            let large = (Tensor::ones(&[1, 1, 16], DType::Float32, device) * 512.).to_dtype(dtype);
            let normed = layer.input_layernorm.forward(&large);
            assert_eq!(normed.kind(), dtype);
            assert_eq!(normed.to_vec_f32(), vec![1.; 16]);

            let x = input.to_dtype(dtype);
            let mut cache = KvCache::default();
            let prompt =
                layer.forward_with_cache(&x.narrow(1, 0, 16), &rope, Some(&mask), Some(&mut cache));
            let next = layer.forward_with_cache(&x.narrow(1, 16, 1), &rope, None, Some(&mut cache));
            assert_eq!(cache.len, 17);
            let (k, v) = cache.buffers.unwrap();
            for tensor in [&prompt, &next, &k, &v] {
                assert_eq!(tensor.kind(), dtype);
            }
            Tensor::cat(&[prompt, next], 1).to_vec_f32()
        };
        let reference = run(Precision::Fp32, false);
        for (precision, atol) in [
            (Precision::Fp32, 1e-5),
            (Precision::Fp16, 0.002),
            (Precision::Bf16, 0.015),
        ] {
            let separate = run(precision, false);
            let packed = run(precision, true);
            // One packed product and three separate ones can round differently in
            // reduced precision (one FP16 step on MLX). Allow the same budget
            // there as against the FP32 reference.
            let packing = if precision == Precision::Fp32 {
                1e-5
            } else {
                atol
            };
            for ((actual, original), expected) in packed.iter().zip(&separate).zip(&reference) {
                assert!(
                    (actual - original).abs() < packing,
                    "{precision}: {actual} vs {original}"
                );
                assert!(
                    (actual - expected).abs() < atol,
                    "{precision}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    #[cfg(feature = "tch-backend")]
    fn int8_loads_projection_groups_and_bias_without_changing_checkpoint() {
        let weight = Tensor::from_slice_f32(&[127., 0., 0., -127.]).view(&[2, 2]);
        let weights = ["gate_proj", "up_proj"]
            .map(|name| (format!("test.{name}.weight"), weight.shallow_clone()))
            .into_iter()
            .collect();
        let loader = WeightLoader::from_checkpoint(
            Checkpoint::Shared(&weights),
            Device::Cpu,
            Precision::Int8,
        )
        .unwrap();
        let group = loader
            .projections("test", ["gate_proj", "up_proj"])
            .unwrap();
        let Projections::Packed { linear, widths } = &group else {
            panic!("INT8 projections must share a dispatch");
        };
        assert_eq!(*widths, [2, 2]);
        assert!(matches!(linear.weight, LinearWeight::Int8(_)));
        let x = Tensor::from_slice_f32(&[2., 1.]).view(&[1, 1, 2]);
        for result in group.forward(&x) {
            assert_eq!(result.to_vec_f32(), [254., -127.]);
        }
        let bias = Tensor::from_slice_f32(&[0.5, 1.5]);
        let biased = loader
            .linear_with_bias("test.gate_proj.weight", Some(bias))
            .unwrap();
        assert!(matches!(biased.weight, LinearWeight::Int8(_)));
        assert_eq!(biased.forward(&x).to_vec_f32(), [254.5, -125.5]);
        assert_eq!(weight.to_vec_f32(), [127., 0., 0., -127.]);
    }

    #[test]
    #[cfg(feature = "mlx")]
    fn quantized_linear_stays_close_to_the_dense_one() {
        let device = Device::select("cpu").unwrap();
        let matrix = |rows: i64, cols: i64| {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (i as f32 * 0.37).sin() * 0.1)
                .collect();
            Tensor::from_slice_f32(&data).view(&[rows, cols])
        };
        let weights: HashMap<String, Tensor> = [("wide", 128), ("narrow", 48)]
            .map(|(name, cols)| (format!("{name}.weight"), matrix(24, cols)))
            .into_iter()
            .collect();
        let dense = WeightLoader::new(&weights, device, DType::Float32);
        let mut quantized = WeightLoader::new(&weights, device, DType::Float32);
        quantized.quantize = true;

        let input: Vec<f32> = (0..2 * 128).map(|i| (i as f32 * 0.11).cos()).collect();
        let input = Tensor::from_slice_f32(&input).view(&[1, 2, 128]);
        let bias = || Some(Tensor::from_slice_f32(&[0.25; 24]));
        let exact = dense.linear_with_bias("wide.weight", bias()).unwrap();
        let approximate = quantized.linear_with_bias("wide.weight", bias()).unwrap();
        assert!(matches!(approximate.weight, LinearWeight::Quantized { .. }));
        let exact = exact.forward(&input).to_vec_f32();
        let approximate = approximate.forward(&input).to_vec_f32();
        assert_eq!(exact.len(), 2 * 24);
        let scale = exact.iter().fold(0f32, |m, v| m.max(v.abs()));
        // 8-bit rounding noise sums to under 1% here. A wrong layout would be off by the full scale.
        for (a, b) in exact.iter().zip(&approximate) {
            assert!((a - b).abs() < 0.02 * scale, "{a} vs {b}");
        }

        // MLX quantizes in groups of 64 columns. Other widths stay dense.
        let narrow = quantized.linear("narrow.weight").unwrap();
        assert!(matches!(narrow.weight, LinearWeight::Dense(_)));
    }

    #[test]
    #[cfg(feature = "mlx")]
    fn quantizing_takes_the_matrix_out_of_a_releasing_checkpoint() {
        let device = Device::select("cpu").unwrap();
        let matrix =
            |cols: i64| Tensor::from_slice_f32(&vec![0.5; 8 * cols as usize]).view(&[8, cols]);
        let names = ["q_proj", "k_proj", "narrow"];
        let weights: HashMap<String, Tensor> = names
            .into_iter()
            .zip([64, 128, 48])
            .map(|(name, cols)| (format!("layer.{name}.weight"), matrix(cols)))
            .collect();
        let has = |map: &RefCell<HashMap<String, Tensor>>, name: &str| {
            map.borrow().contains_key(&format!("layer.{name}.weight"))
        };

        // A shared checkpoint keeps everything.
        let loader =
            WeightLoader::from_checkpoint(Checkpoint::Shared(&weights), device, Precision::Int8)
                .unwrap();
        loader.linear("layer.q_proj.weight").unwrap();
        assert_eq!(weights.len(), 3);

        let weights = RefCell::new(weights);
        let checkpoint = Checkpoint::Releasing(&weights);
        let loader = WeightLoader::from_checkpoint(checkpoint, device, Precision::Int8).unwrap();
        let linear = loader.linear("layer.q_proj.weight").unwrap();
        assert!(matches!(linear.weight, LinearWeight::Quantized { .. }));
        assert!(!has(&weights, "q_proj"));
        // The layer works without the source.
        let x = Tensor::from_slice_f32(&[1.0; 64]).view(&[1, 1, 64]);
        assert!((linear.forward(&x).to_vec_f32()[0] - 32.0).abs() < 0.5);

        // 48 columns stay dense and share the checkpoint's tensor: keep it.
        loader.linear("layer.narrow.weight").unwrap();
        assert!(has(&weights, "narrow"));
        // Projection groups release each member they quantized.
        loader.projections("layer", ["k_proj"]).unwrap();
        assert!(!has(&weights, "k_proj"));

        // Without INT8 nothing is quantized, so nothing leaves.
        let loader = WeightLoader::from_checkpoint(checkpoint, device, Precision::Bf16).unwrap();
        loader.linear("layer.narrow.weight").unwrap();
        assert!(has(&weights, "narrow"));
    }

    #[test]
    fn matching_checkpoint_storage_stays_shared() {
        let device = Device::select("cpu").unwrap();
        let weights = ["gate_proj", "up_proj"]
            .map(|name| {
                (
                    format!("test.{name}.weight"),
                    Tensor::ones(&[4, 2], DType::BFloat16, device),
                )
            })
            .into_iter()
            .collect();
        let mut loader = WeightLoader::new(&weights, device, DType::BFloat16);
        loader.pack_projections = true;
        let projections = loader
            .projections("test", ["gate_proj", "up_proj"])
            .unwrap();
        assert!(matches!(projections, Projections::Separate(_)));
    }

    #[test]
    fn test_snake_activation() {
        // MLX needs a device before the first tensor. A no-op on libtorch.
        Device::select("cpu").unwrap();
        let x = Tensor::from_slice_f32(&[0.0f32, 1.0, 2.0]);
        let alpha = Tensor::from_slice_f32(&[1.0f32, 1.0, 1.0]);

        let result = snake_activation(&x, &alpha);
        assert_eq!(result.size(), vec![3]);
    }
}

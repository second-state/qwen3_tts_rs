// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Neural network layer implementations for Qwen3 TTS.
//!
//! This module implements the core neural network layers used by the
//! TTS model, including attention, MLP, normalization, and vocoder layers.

use std::collections::HashMap;
use crate::tensor::{Tensor, Device, DType};
#[cfg(feature = "tch-backend")]
use tch::nn;
#[cfg(feature = "mlx")]
use crate::backend::mlx;

/// RMS Normalization layer.
pub struct RMSNorm {
    weight: Tensor,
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
            eps,
        }
    }

    /// Apply RMS normalization.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        // Use MLX fused RMS norm kernel for better performance on Apple Silicon
        #[cfg(feature = "mlx")]
        {
            return Tensor::from_mlx(mlx::ops::fast_rms_norm(
                x.as_mlx(),
                self.weight.as_mlx(),
                self.eps as f32,
            ))
            .to_dtype(x.kind());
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

/// Linear layer with optional bias.
pub struct Linear {
    weight: Tensor,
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
        Self {
            weight: Tensor::from_tch(weight),
            bias: None,
        }
    }

    /// Load Linear from pre-loaded weight tensor (no bias).
    pub fn from_weights(weight: Tensor) -> Self {
        // Convert to float32 for stable computation
        Self {
            weight: weight.to_dtype(DType::Float32),
            bias: None,
        }
    }

    /// Load Linear from pre-loaded weight and bias tensors.
    pub fn from_weights_with_bias(weight: Tensor, bias: Tensor) -> Self {
        Self {
            weight: weight.to_dtype(DType::Float32),
            bias: Some(bias.to_dtype(DType::Float32)),
        }
    }

    /// Apply linear transformation: x @ W^T + bias.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let out = x.matmul(&self.weight.tr());
        if let Some(ref bias) = self.bias {
            &out + bias
        } else {
            out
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
            let base = mlx::array::MlxArray::scalar_f32(self._theta as f32);

            let q_rope = Tensor::from_mlx(mlx::ops::fast_rope(
                q.as_mlx(),
                self.dim as i32,
                false, // GPT-NeoX style (not traditional)
                Some(&base),
                1.0, // scale
                offset as i32,
            ));
            let k_rope = Tensor::from_mlx(mlx::ops::fast_rope(
                k.as_mlx(),
                self.dim as i32,
                false,
                Some(&base),
                1.0,
                offset as i32,
            ));

            return (q_rope, k_rope);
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

/// Multi-Head Attention with Grouped Query Attention (GQA) support.
pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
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
            q_proj: Linear::new(&vs.sub("q_proj"), hidden_size, num_heads * head_dim),
            k_proj: Linear::new(&vs.sub("k_proj"), hidden_size, num_kv_heads * head_dim),
            v_proj: Linear::new(&vs.sub("v_proj"), hidden_size, num_kv_heads * head_dim),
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
        let q_proj = weights
            .get(&format!("{}.q_proj.weight", prefix))?
            .to_device(device)
            .to_dtype(DType::Float32);
        let k_proj = weights
            .get(&format!("{}.k_proj.weight", prefix))?
            .to_device(device)
            .to_dtype(DType::Float32);
        let v_proj = weights
            .get(&format!("{}.v_proj.weight", prefix))?
            .to_device(device)
            .to_dtype(DType::Float32);
        let o_proj = weights
            .get(&format!("{}.o_proj.weight", prefix))?
            .to_device(device)
            .to_dtype(DType::Float32);

        // Load Q/K norm if present
        let q_norm = weights
            .get(&format!("{}.q_norm.weight", prefix))
            .map(|t| t.to_device(device).to_dtype(DType::Float32));
        let k_norm = weights
            .get(&format!("{}.k_norm.weight", prefix))
            .map(|t| t.to_device(device).to_dtype(DType::Float32));

        Some(Self {
            q_proj: Linear::from_weights(q_proj),
            k_proj: Linear::from_weights(k_proj),
            v_proj: Linear::from_weights(v_proj),
            o_proj: Linear::from_weights(o_proj),
            q_norm,
            k_norm,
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
        let query = self.q_proj.forward(hidden_states);
        let key = self.k_proj.forward(hidden_states);
        let value = self.v_proj.forward(hidden_states);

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

        // Apply Q/K normalization if present (RMS norm per head)
        // Qwen3 QK norm weights have shape [num_heads, head_dim] and need to be reshaped
        let query = if let Some(ref q_norm) = self.q_norm {
            let eps = 1e-6;
            let variance = query.pow_scalar(2.0).mean_dim(&[-1], true);
            let rms = (variance + eps).sqrt().clamp_min(1e-8);
            let normalized = query / rms;
            // q_norm is [num_heads * head_dim], reshape to [1, num_heads, 1, head_dim] for broadcasting
            let q_norm_shape = q_norm.size();
            if q_norm_shape.len() == 1 && q_norm_shape[0] == self.num_heads * self.head_dim {
                // Reshape from [num_heads * head_dim] to [1, num_heads, 1, head_dim]
                let q_norm_reshaped = q_norm.view(&[1, self.num_heads, 1, self.head_dim]);
                normalized * q_norm_reshaped
            } else if q_norm_shape.len() == 1 && q_norm_shape[0] == self.head_dim {
                // Shape is [head_dim], broadcast directly
                normalized * q_norm
            } else {
                // Unknown shape, skip norm
                println!("Warning: Unexpected q_norm shape {:?}", q_norm_shape);
                normalized
            }
        } else {
            query
        };
        let key = if let Some(ref k_norm) = self.k_norm {
            let eps = 1e-6;
            let variance = key.pow_scalar(2.0).mean_dim(&[-1], true);
            let rms = (variance + eps).sqrt().clamp_min(1e-8);
            let normalized = key / rms;
            // k_norm might be [num_kv_heads * head_dim] for GQA
            let k_norm_shape = k_norm.size();
            if k_norm_shape.len() == 1 && k_norm_shape[0] == self.num_kv_heads * self.head_dim {
                // Reshape from [num_kv_heads * head_dim] to [1, num_kv_heads, 1, head_dim]
                let k_norm_reshaped = k_norm.view(&[1, self.num_kv_heads, 1, self.head_dim]);
                normalized * k_norm_reshaped
            } else if k_norm_shape.len() == 1 && k_norm_shape[0] == self.head_dim {
                // Shape is [head_dim], broadcast directly
                normalized * k_norm
            } else {
                // Unknown shape, skip norm
                println!("Warning: Unexpected k_norm shape {:?}", k_norm_shape);
                normalized
            }
        } else {
            key
        };

        let offset = cache.as_ref().map_or(0, |c| c.len);
        let (query, key) = rotary_emb.forward_at(&query, &key, seq_len, offset);
        let (key, value) = match cache {
            Some(cache) => cache.append(key, value),
            None => (key, value),
        };

        // Compute attention
        #[cfg(feature = "mlx")]
        let attn_output = {
            // Use MLX fused scaled dot-product attention kernel
            let scale = 1.0 / (self.head_dim as f64).sqrt();
            Tensor::from_mlx(mlx::ops::fast_scaled_dot_product_attention(
                query.as_mlx(),
                key.as_mlx(),
                value.as_mlx(),
                scale as f32,
                attention_mask.map(|m| m.as_mlx()),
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
            let attn_weights = query.matmul(&key.transpose(-2, -1)).view(&[
                batch_size,
                self.num_heads,
                seq_len,
                kv_len,
            ]) / scale;

            // Clamp attention weights to prevent overflow in softmax
            let attn_weights = attn_weights.clamp(-100.0, 100.0);

            // Apply attention mask if provided
            let attn_weights = if let Some(mask) = attention_mask {
                attn_weights + mask
            } else {
                attn_weights
            };

            // Softmax with numerical stability
            let attn_weights = attn_weights.softmax(-1);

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
            println!(
                "      attn {}: mean={:.6} nan={}",
                name,
                mean,
                mean.is_nan()
            );
        };

        let size = hidden_states.size();
        let batch_size = size[0];
        let seq_len = size[1];

        // Project Q, K, V
        let query = self.q_proj.forward(hidden_states);
        let key = self.k_proj.forward(hidden_states);
        let value = self.v_proj.forward(hidden_states);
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
        let attn_weights = attn_weights.softmax(-1);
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
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl MLP {
    /// Create a new SwiGLU MLP.
    #[cfg(feature = "tch-backend")]
    pub fn new(vs: &nn::Path, hidden_size: i64, intermediate_size: i64) -> Self {
        Self {
            gate_proj: Linear::new(&vs.sub("gate_proj"), hidden_size, intermediate_size),
            up_proj: Linear::new(&vs.sub("up_proj"), hidden_size, intermediate_size),
            down_proj: Linear::new(&vs.sub("down_proj"), intermediate_size, hidden_size),
        }
    }

    /// Load MLP from pre-loaded weights.
    pub fn from_weights(
        weights: &HashMap<String, Tensor>,
        prefix: &str,
        device: Device,
    ) -> Option<Self> {
        let gate_proj = weights
            .get(&format!("{}.gate_proj.weight", prefix))?
            .to_device(device)
            .to_dtype(DType::Float32);
        let up_proj = weights
            .get(&format!("{}.up_proj.weight", prefix))?
            .to_device(device)
            .to_dtype(DType::Float32);
        let down_proj = weights
            .get(&format!("{}.down_proj.weight", prefix))?
            .to_device(device)
            .to_dtype(DType::Float32);

        Some(Self {
            gate_proj: Linear::from_weights(gate_proj),
            up_proj: Linear::from_weights(up_proj),
            down_proj: Linear::from_weights(down_proj),
        })
    }

    /// Apply SwiGLU MLP: down(silu(gate(x)) * up(x)).
    pub fn forward(&self, x: &Tensor) -> Tensor {
        // SwiGLU: down(silu(gate(x)) * up(x))
        let gate = self.gate_proj.forward(x).silu();
        let up = self.up_proj.forward(x);
        let hidden = gate * up;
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
        hidden_size: i64,
        _intermediate_size: i64,
        num_heads: i64,
        num_kv_heads: i64,
        head_dim: i64,
        rms_norm_eps: f64,
        device: Device,
    ) -> Option<Self> {
        let self_attn = Attention::from_weights(
            weights,
            &format!("{}.self_attn", prefix),
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            device,
        )?;

        let mlp = MLP::from_weights(weights, &format!("{}.mlp", prefix), device)?;

        let input_layernorm_weight = weights
            .get(&format!("{}.input_layernorm.weight", prefix))?
            .to_device(device)
            .to_dtype(DType::Float32);
        let post_attention_layernorm_weight = weights
            .get(&format!("{}.post_attention_layernorm.weight", prefix))?
            .to_device(device)
            .to_dtype(DType::Float32);

        Some(Self {
            self_attn,
            mlp,
            input_layernorm: RMSNorm::from_weights(input_layernorm_weight, rms_norm_eps),
            post_attention_layernorm: RMSNorm::from_weights(
                post_attention_layernorm_weight,
                rms_norm_eps,
            ),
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
            println!("    {}: mean={:.6} nan={}", name, mean, has_nan);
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

    #[test]
    fn test_snake_activation() {
        let x = Tensor::from_slice_f32(&[0.0f32, 1.0, 2.0]);
        let alpha = Tensor::from_slice_f32(&[1.0f32, 1.0, 1.0]);

        let result = snake_activation(&x, &alpha);
        assert_eq!(result.size(), vec![3]);
    }
}

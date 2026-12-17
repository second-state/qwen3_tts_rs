// SPDX-License-Identifier: Apache-2.0

//! CPU weight-only INT8. Quantize once and accumulate dot products in FP32.

use crate::error::{Qwen3TTSError, Result};
use crate::tensor::Tensor;
use rayon::{prelude::*, ThreadPool, ThreadPoolBuilder};
use std::sync::Arc;
use tch::{Kind, Tensor as Torch};

// Bound temporary FP32 storage to about 2 MiB per matrix during conversion.
fn tile_rows(cols: usize) -> usize {
    (512 * 1024 / cols).max(1)
}

/// One pool shared by the Talker and CodePredictor. Respect libtorch's CPU
/// thread count without changing the global pool used by the tokenizer.
#[derive(Clone)]
pub(super) struct Quantizer(Option<Arc<ThreadPool>>);

impl Quantizer {
    pub(super) fn new(threads: usize) -> Result<Self> {
        if threads <= 1 {
            return Ok(Self(None));
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| Qwen3TTSError::ModelLoad(format!("INT8 worker pool: {e}")))?;
        Ok(Self(Some(Arc::new(pool))))
    }

    pub(super) fn quantize(&self, source: &Tensor) -> Int8Weight {
        let (rows, cols) = source
            .as_tch()
            .size2()
            .expect("linear weights must be matrices");
        let (rows, cols) = (rows as usize, cols as usize);
        let mut values = vec![0i8; rows * cols];
        let mut factors = vec![0f32; rows];
        let block = tile_rows(cols);
        for start in (0..rows).step_by(block) {
            let len = block.min(rows - start);
            let w = source
                .as_tch()
                .narrow(0, start as i64, len as i64)
                .to_kind(Kind::Float);
            // Symmetric quantization per output channel. A zero row stays zero.
            let scales = (w.abs().amax([1], false) / 127.).clamp_min(f32::MIN_POSITIVE as f64);
            let q = (w / scales.unsqueeze(1))
                .round_()
                .clamp_(-127, 127)
                .to_kind(Kind::Int8);
            q.copy_data(&mut values[start * cols..], len * cols);
            scales.copy_data(&mut factors[start..], len);
        }
        Int8Weight {
            values,
            scales: factors,
            cols,
            workers: self.clone(),
        }
    }
}

pub(super) struct Int8Weight {
    values: Vec<i8>,
    scales: Vec<f32>,
    cols: usize,
    workers: Quantizer,
}

impl Int8Weight {
    pub(super) fn forward(&self, input: &Tensor) -> Tensor {
        let mut shape = input.size();
        let width = shape.last_mut().expect("linear input needs a feature axis");
        assert_eq!(*width, self.cols as i64);
        let rows = self.scales.len();
        *width = rows as i64;
        let tokens = input.numel() as usize / self.cols;
        // For prompt prefill, reuse each FP32 tile across all input tokens.
        if tokens > 2 {
            let parts: Vec<_> = self
                .values
                .chunks(tile_rows(self.cols) * self.cols)
                .map(|tile| {
                    let w = Torch::from_slice(tile)
                        .view([-1, self.cols as i64])
                        .to_kind(Kind::Float);
                    input.as_tch().matmul(&w.tr())
                })
                .collect();
            return Tensor::from_tch(Torch::cat(&parts, -1) * Torch::from_slice(&self.scales));
        }

        // Decode normally has one token. The predictor starts with two.
        let x = input.contiguous().to_vec_f32();
        let mut output = vec![0.; tokens * rows];
        for (x, y) in x.chunks_exact(self.cols).zip(output.chunks_mut(rows)) {
            let project = |offset: usize, dst: &mut [f32]| {
                let weights = &self.values[offset * self.cols..];
                let scales = &self.scales[offset..];
                for ((out, row), scale) in dst
                    .iter_mut()
                    .zip(weights.chunks_exact(self.cols))
                    .zip(scales)
                {
                    *out = dot(row, x) * scale;
                }
            };
            if let Some(pool) = &self.workers.0 {
                const BLOCK: usize = 128;
                pool.install(|| {
                    y.par_chunks_mut(BLOCK)
                        .enumerate()
                        .for_each(|(i, chunk)| project(i * BLOCK, chunk));
                });
            } else {
                project(0, y);
            }
        }
        Tensor::from_slice_f32(&output).view(&shape)
    }
}

#[inline]
fn dot(w: &[i8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: Both target features were checked on the current CPU.
        return unsafe { dot_avx2(w, x) };
    }
    dot_blocks::<false>(w, x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(w: &[i8], x: &[f32]) -> f32 {
    dot_blocks::<true>(w, x)
}

// Independent accumulators let the compiler vectorize the conversion and
// multiply-add without reassociating floating-point operations.
#[inline(always)]
fn dot_blocks<const FMA: bool>(w: &[i8], x: &[f32]) -> f32 {
    let mut sums = [0f32; 32];
    let (chunks, w_tail) = w.as_chunks::<32>();
    let (inputs, x_tail) = x.as_chunks::<32>();
    for (w, x) in chunks.iter().zip(inputs) {
        for i in 0..32 {
            let weight = f32::from(w[i]);
            sums[i] = if FMA {
                weight.mul_add(x[i], sums[i])
            } else {
                weight * x[i] + sums[i]
            };
        }
    }
    sums.iter().sum::<f32>()
        + w_tail
            .iter()
            .zip(x_tail)
            .map(|(&w, &x)| f32::from(w) * x)
            .sum::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::DType;

    #[test]
    fn symmetric_rows_keep_zero_and_independent_scales() {
        let w =
            Tensor::from_slice_f32(&[0., 0., 0., 127., -64., -127., -0.5, 0., 0.5]).view(&[3, 3]);
        let q = Quantizer::new(1).unwrap().quantize(&w);
        assert_eq!(q.values, [0, 0, 0, 127, -64, -127, -127, 0, 127]);
        assert!(q.scales.iter().all(|s| s.is_finite() && *s > 0.));
        assert_eq!(q.scales[1..], [1., 0.5 / 127.]);
        let result = q.forward(&Tensor::from_slice_f32(&[1., 2., 3.]));
        assert_eq!(result.kind(), DType::Float32);
        assert_eq!(result.size(), [3]);
        assert_eq!(result.to_vec_f32(), [0., -382., 1.]);
    }

    #[test]
    fn decode_and_prefill_match_dequantized_weights_including_partial_tiles() {
        // Cover non-vector-aligned widths, a partial parallel block, and a
        // final prefill tile containing a single channel.
        let cols = 1057;
        let rows = tile_rows(cols) + 1;
        let values: Vec<_> = (0..rows * cols).map(|i| (i as f32 * 0.001).sin()).collect();
        let source = Tensor::from_slice_f32(&values)
            .view(&[rows as i64, cols as i64])
            .to_dtype(DType::BFloat16);
        let serial = Quantizer::new(1).unwrap().quantize(&source);
        let parallel = Quantizer::new(2).unwrap().quantize(&source);
        assert_eq!(serial.values.len(), rows * cols);
        let dequant = Torch::from_slice(&serial.values)
            .view([rows as i64, cols as i64])
            .to_kind(Kind::Float)
            * Torch::from_slice(&serial.scales).unsqueeze(1);
        let max_error = (&dequant - source.as_tch()).abs().max().double_value(&[]);
        assert!(max_error <= 0.5 / 127. + 1e-6);
        for (batch, steps) in [(1, 1), (1, 2), (2, 1), (2, 3)] {
            let x = Tensor::from_slice_f32(&values[..batch * steps * cols])
                .view(&[batch as i64, cols as i64, steps as i64])
                .transpose(1, 2);
            let reference = x.as_tch().matmul(&dequant.tr());
            let y = parallel.forward(&x);
            assert_eq!(y.size(), [batch as i64, steps as i64, rows as i64]);
            assert!(y.as_tch().allclose(&reference, 1e-5, 5e-4, false));
            assert_eq!(y.to_vec_f32(), serial.forward(&x).to_vec_f32());
        }
    }

    #[test]
    fn portable_and_detected_dot_products_handle_tails() {
        for len in [1, 31, 32, 33, 128, 3072] {
            let w: Vec<i8> = (0..len).map(|i| (i % 251 - 125) as i8).collect();
            let x: Vec<_> = (0..len).map(|i| (i % 17) as f32 / 16.).collect();
            let expected: f32 = w.iter().zip(&x).map(|(&w, &x)| w as f32 * x).sum();
            assert_eq!(dot_blocks::<false>(&w, &x), expected);
            assert_eq!(dot(&w, &x), expected);
        }
    }
}

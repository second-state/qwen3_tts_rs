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
        self.quantize_group(&[source])
    }

    // Fill one allocation in projection order, with no full-size FP32 or
    // checkpoint-dtype concatenation during loading.
    pub(super) fn quantize_group(&self, sources: &[&Tensor]) -> Int8Weight {
        let cols = sources[0].size()[1] as usize;
        let rows: usize = sources.iter().map(|w| w.size()[0] as usize).sum();
        let mut packed = Int8Weight {
            values: vec![0; rows * cols],
            scales: vec![0.; rows],
            cols,
            workers: self.clone(),
        };
        let mut offset = 0;
        for source in sources {
            let (rows, width) = source
                .as_tch()
                .size2()
                .expect("linear weights must be matrices");
            assert_eq!(width as usize, cols);
            let rows = rows as usize;
            Self::quantize_into(
                source,
                cols,
                &mut packed.values[offset * cols..],
                &mut packed.scales[offset..offset + rows],
            );
            offset += rows;
        }
        packed
    }

    fn quantize_into(source: &Tensor, cols: usize, values: &mut [i8], factors: &mut [f32]) {
        let rows = factors.len();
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
        // Reuse a 4 MiB FP32 tile across the prompt. Conversion at load
        // time has several simultaneous temporaries and uses half this size.
        if tokens > 2 {
            let parts: Vec<_> = self
                .values
                .chunks(2 * tile_rows(self.cols) * self.cols)
                .map(|tile| {
                    // SAFETY: tile is a whole number of contiguous INT8 rows.
                    // CPU conversion reads synchronously, creates independent
                    // FP32 storage and drops the borrowed view before returning.
                    let shape = [(tile.len() / self.cols) as i64, self.cols as i64];
                    let w = unsafe {
                        Torch::from_blob(
                            tile.as_ptr().cast(),
                            &shape,
                            &[],
                            Kind::Int8,
                            tch::Device::Cpu,
                        )
                    }
                    .to_kind(Kind::Float);
                    input.as_tch().matmul(&w.tr())
                })
                .collect();
            return Tensor::from_tch(Torch::cat(&parts, -1) * Torch::from_slice(&self.scales));
        }

        // Decode normally has one token. The predictor starts with two.
        let x = input.contiguous().to_vec_f32();
        let mut output = vec![0.; tokens * rows];
        if tokens == 0 {
            return Tensor::from_slice_f32(&output).view(&shape);
        }
        let (first, second) = output.split_at_mut(rows);
        let (x0, x1) = x.split_at(self.cols);
        let project = |offset: usize, dst: &mut [f32], other: &mut [f32]| {
            let weights = &self.values[offset * self.cols..];
            let scales = &self.scales[offset..];
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: Both target features were checked on the current CPU.
                return unsafe { project_avx2(weights, scales, x0, x1, dst, other) };
            }
            project_rows::<false>(weights, scales, x0, x1, dst, other);
        };
        if let Some(pool) = &self.workers.0 {
            const BLOCK: usize = 128;
            pool.install(|| {
                let chunks = first.par_chunks_mut(BLOCK).enumerate();
                if second.is_empty() {
                    chunks.for_each(|(i, chunk)| project(i * BLOCK, chunk, &mut []));
                } else {
                    chunks
                        .zip(second.par_chunks_mut(BLOCK))
                        .for_each(|((i, chunk), other)| project(i * BLOCK, chunk, other));
                }
            });
        } else {
            project(0, first, second);
        }
        Tensor::from_slice_f32(&output).view(&shape)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn project_avx2(
    weights: &[i8],
    scales: &[f32],
    x0: &[f32],
    x1: &[f32],
    dst: &mut [f32],
    other: &mut [f32],
) {
    project_rows::<true>(weights, scales, x0, x1, dst, other)
}

#[inline(always)]
fn project_rows<const FMA: bool>(
    weights: &[i8],
    scales: &[f32],
    x0: &[f32],
    x1: &[f32],
    dst: &mut [f32],
    other: &mut [f32],
) {
    for (i, ((out, row), scale)) in dst
        .iter_mut()
        .zip(weights.chunks_exact(x0.len()))
        .zip(scales)
        .enumerate()
    {
        *out = dot_blocks::<FMA>(row, x0) * scale;
        if !other.is_empty() {
            other[i] = dot_blocks::<FMA>(row, x1) * scale;
        }
    }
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
    fn packed_projections_preserve_unequal_widths_and_scales() {
        let q = Quantizer::new(2).unwrap();
        let a = Tensor::from_slice_f32(&[127., 0., 0., -254.]).view(&[2, 2]);
        let b = Tensor::from_slice_f32(&[0., 63.5]).view(&[1, 2]);
        let weights = q.quantize_group(&[&a, &b]);
        assert_eq!(weights.scales, [1., 2., 0.5]);
        for n in 1..=3 {
            let x =
                Tensor::from_slice_f32(&[1., 2., 3., 4., 5., 6.][..n * 2]).view(&[1, n as i64, 2]);
            let expected = Tensor::cat(
                &[q.quantize(&a).forward(&x), q.quantize(&b).forward(&x)],
                -1,
            );
            assert_eq!(weights.forward(&x).to_vec_f32(), expected.to_vec_f32());
        }
    }

    #[test]
    fn decode_and_prefill_match_dequantized_weights_including_partial_tiles() {
        // Cover non-vector-aligned widths, a partial parallel block, and a
        // final prefill tile containing a single channel.
        let cols = 1057;
        let rows = 2 * tile_rows(cols) + 1;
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
    fn portable_and_fused_dot_products_handle_tails() {
        for len in [1, 31, 32, 33, 128, 3072] {
            let w: Vec<i8> = (0..len).map(|i| (i % 251 - 125) as i8).collect();
            let x: Vec<_> = (0..len).map(|i| (i % 17) as f32 / 16.).collect();
            let expected: f32 = w.iter().zip(&x).map(|(&w, &x)| w as f32 * x).sum();
            assert_eq!(dot_blocks::<false>(&w, &x), expected);
            assert_eq!(dot_blocks::<true>(&w, &x), expected);
        }
    }
}

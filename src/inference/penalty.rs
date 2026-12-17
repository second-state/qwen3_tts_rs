// SPDX-License-Identifier: Apache-2.0

//! Per-utterance Talker repetition penalty.

use crate::tensor::{DType, Device, Tensor};

const PENALTY: f32 = 1.05; // generation_config.json

// Bound device work for degenerate sequences with many copies of one ID.
// The host path still applies every occurrence when this bound is exceeded.
const MAX_MASKS: usize = 8;

#[derive(Default)]
pub(super) struct RepetitionPenalty {
    history: Vec<i64>,
    device: Option<DeviceMasks>,
}

impl RepetitionPenalty {
    pub(super) fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    pub(super) fn record(&mut self, code: i64) {
        self.history.push(code);
    }

    /// Called once per step after prefill, with one new ID in the history.
    pub(super) fn apply(&mut self, logits: &Tensor) -> Tensor {
        if self.history.len() == 1 && matches!(logits.device(), Device::Gpu(_)) {
            self.device = Some(DeviceMasks::new(logits));
        }
        if let Some(device) = &mut self.device {
            if let Some(adjusted) = device.apply(logits, *self.history.last().unwrap()) {
                return adjusted;
            }
            self.device = None;
        }
        let mut scores = logits.to_vec_f32();
        for &code in &self.history {
            if let Some(score) = scores.get_mut(code as usize) {
                if *score > 0. {
                    *score /= PENALTY;
                } else {
                    *score *= PENALTY;
                }
            }
        }
        Tensor::from_slice_f32(&scores)
            .reshape(&logits.size())
            .to_device(logits.device())
    }
}

/// Mask k selects tokens seen at least k+1 times. This preserves successive
/// FP32 rounding for duplicates and avoids exponentiating a large count.
struct DeviceMasks {
    counts: Vec<usize>,
    masks: Vec<Tensor>,
    ids: Tensor,
    penalty: Tensor,
    zero: Tensor,
}

impl DeviceMasks {
    fn new(logits: &Tensor) -> Self {
        let device = logits.device();
        Self {
            counts: vec![0; logits.numel() as usize],
            masks: Vec::new(),
            ids: Tensor::arange(0, logits.numel(), device),
            penalty: Tensor::full(&[1], PENALTY.into(), DType::Float32, device),
            zero: Tensor::zeros(&[1], DType::Float32, device),
        }
    }

    fn apply(&mut self, logits: &Tensor, code: i64) -> Option<Tensor> {
        let count = self.counts.get_mut(code as usize)?;
        if *count == MAX_MASKS {
            return None;
        }
        let current = self.ids.eq_i32(code.try_into().ok()?);
        if let Some(mask) = self.masks.get_mut(*count) {
            *mask = mask.logical_or(&current);
        } else {
            self.masks.push(current);
        }
        *count += 1;

        let mut scores = logits.to_dtype(DType::Float32);
        let positive = self.zero.lt_tensor(&scores);
        for mask in &self.masks {
            let penalized =
                positive.where_cond(&(&scores / &self.penalty), &(&scores * &self.penalty));
            scores = mask.where_cond(&penalized, &scores);
        }
        Some(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_masks_match_per_occurrence_penalty_and_fall_back_without_truncating() {
        Device::select("cpu").unwrap();
        for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
            let logits = Tensor::from_slice_f32(&[2.25, -5., 0., 4.5])
                .view(&[1, 4])
                .to_dtype(dtype);
            let mut reference = RepetitionPenalty::default();
            let mut accelerated = RepetitionPenalty {
                device: Some(DeviceMasks::new(&logits)),
                ..Default::default()
            };
            for code in [1, 0, 1, 2, 0, 2]
                .into_iter()
                .chain(std::iter::repeat_n(0, MAX_MASKS))
            {
                reference.record(code);
                accelerated.record(code);
                let expected = reference.apply(&logits);
                let actual = accelerated.apply(&logits);
                let repeats = reference.history.iter().filter(|&&id| id == 0).count();
                assert_eq!(accelerated.device.is_some(), repeats <= MAX_MASKS);
                assert_eq!(actual.size(), [1, 4]);
                assert_eq!(actual.kind(), DType::Float32);
                for (a, b) in actual.to_vec_f32().iter().zip(expected.to_vec_f32()) {
                    assert!((a - b).abs() < 1e-6, "{dtype:?}: {a} vs {b}");
                }
            }
            assert!(accelerated.device.is_none());
            assert_eq!(logits.to_vec_f32(), [2.25, -5., 0., 4.5]);
        }
    }
}

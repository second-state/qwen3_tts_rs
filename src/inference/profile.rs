// SPDX-License-Identifier: Apache-2.0

//! Per-call wall-clock measurements for preset speech synthesis.

use crate::tensor::{Device, Tensor};
use std::time::{Duration, Instant};

/// Non-overlapping stage times for one synthesis call. Synchronizing each
/// stage can slow accelerators, so use ordinary generation for throughput.
#[derive(Debug, Default)]
pub struct InferenceProfile {
    /// Text tokenization and construction of the prompt token sequence.
    pub tokenization: Duration,
    /// Prompt and pad embeddings.
    pub embedding: Duration,
    /// First Talker pass over the prompt, including the codec head.
    pub prefill: Duration,
    /// Subsequent single-position Talker passes, including any EOS decision.
    pub talker_decode: Duration,
    /// CodePredictor passes, codebook lookups, frame packing and next-frame input.
    pub code_predictor: Duration,
    /// Greedy or stochastic selection across both decoders.
    pub sampling: Duration,
    /// Talker repetition penalty, including any fallback logits transfers.
    pub repetition_penalty: Duration,
    /// Code packing, vocoder and waveform extraction.
    pub vocoder: Duration,
    /// Elapsed time until the first complete codec frame, before audio decoding.
    pub first_frame: Option<Duration>,
    /// Completed codec frames, excluding EOS.
    pub frames: usize,
    /// Talker steps after prefill. Can include a final step that produces EOS.
    pub decode_steps: usize,
    /// Number of residual codebook predictions across all frames.
    pub predictor_steps: usize,
}

pub(super) enum Stage {
    Reset,
    Tokenization,
    Embedding,
    Prefill,
    TalkerDecode,
    PredictorStep,
    FrameComplete,
    Sampling,
    RepetitionPenalty,
    Vocoder,
}

// Ordinary inference monomorphizes to the no-op implementation. In particular
// it takes no timestamps and introduces no extra device synchronization.
pub(super) trait Trace {
    fn mark(&mut self, _stage: Stage, _outputs: &[&Tensor]) {}

    // The PCM sink consumes complete frames and can stop generation.
    fn on_frame(&mut self, _frames: &[Tensor]) -> bool {
        true
    }

    /// Whether generation may run ahead of the EOS check. The profiler says
    /// no, because it times each stage by waiting for it.
    fn runs_ahead(&self) -> bool {
        true
    }
}

impl Trace for () {}

pub(super) struct Profiler {
    #[cfg(feature = "tch-backend")]
    device: Device,
    start: Instant,
    last: Instant,
    pub(super) stats: InferenceProfile,
}

impl Profiler {
    pub(super) fn new(_device: Device) -> Self {
        let start = Instant::now();
        Self {
            #[cfg(feature = "tch-backend")]
            device: _device,
            start,
            last: start,
            stats: InferenceProfile::default(),
        }
    }

    fn record(&mut self, stage: Stage, now: Instant) {
        let elapsed = now.duration_since(self.last);
        self.last = now;
        let stats = &mut self.stats;
        match stage {
            Stage::Reset => {}
            Stage::Tokenization => stats.tokenization += elapsed,
            Stage::Embedding => stats.embedding += elapsed,
            Stage::Prefill => stats.prefill += elapsed,
            Stage::TalkerDecode => {
                stats.talker_decode += elapsed;
                stats.decode_steps += 1;
            }
            Stage::PredictorStep => {
                stats.code_predictor += elapsed;
                stats.predictor_steps += 1;
            }
            Stage::FrameComplete => {
                stats.code_predictor += elapsed;
                stats.frames += 1;
                stats
                    .first_frame
                    .get_or_insert(now.duration_since(self.start));
            }
            Stage::Sampling => stats.sampling += elapsed,
            Stage::RepetitionPenalty => stats.repetition_penalty += elapsed,
            Stage::Vocoder => stats.vocoder += elapsed,
        }
    }
}

impl Trace for Profiler {
    fn runs_ahead(&self) -> bool {
        false
    }

    fn mark(&mut self, stage: Stage, outputs: &[&Tensor]) {
        // CPU work and host reads already block. Fence device-resident outputs
        // so their computation isn't charged to the next readback.
        if !outputs.is_empty() {
            #[cfg(feature = "tch-backend")]
            if let Device::Gpu(index) = self.device {
                tch::Cuda::synchronize(index as i64);
            }
            #[cfg(feature = "mlx")]
            for output in outputs {
                // MLX is lazy even on the CPU. Synchronizing the stream alone
                // would leave the expression graph unevaluated.
                output.as_mlx().eval();
            }
        }
        self.record(stage, Instant::now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_are_exclusive_and_only_completed_frames_count() {
        let mut profiler = Profiler::new(Device::Cpu);
        let start = profiler.start;
        let mut mark = |stage, ms| profiler.record(stage, start + Duration::from_millis(ms));
        mark(Stage::Reset, 5);
        mark(Stage::Tokenization, 6);
        mark(Stage::Embedding, 8);
        mark(Stage::Prefill, 11);
        mark(Stage::Sampling, 12);
        mark(Stage::PredictorStep, 17);
        mark(Stage::Sampling, 18);
        mark(Stage::FrameComplete, 20);
        mark(Stage::TalkerDecode, 24);
        mark(Stage::RepetitionPenalty, 26);
        mark(Stage::Sampling, 27);
        mark(Stage::PredictorStep, 32);
        mark(Stage::Sampling, 33);
        mark(Stage::FrameComplete, 34);
        // The last Talker step produced EOS, so it has no predictor steps.
        mark(Stage::TalkerDecode, 38);
        mark(Stage::RepetitionPenalty, 40);
        mark(Stage::Sampling, 41);
        mark(Stage::Reset, 44);
        mark(Stage::Vocoder, 50);
        let p = profiler.stats;
        assert_eq!(p.tokenization.as_millis(), 1);
        assert_eq!(p.embedding.as_millis(), 2);
        assert_eq!(p.prefill.as_millis(), 3);
        assert_eq!(p.talker_decode.as_millis(), 8);
        assert_eq!(p.code_predictor.as_millis(), 13);
        assert_eq!(p.sampling.as_millis(), 5);
        assert_eq!(p.repetition_penalty.as_millis(), 4);
        assert_eq!(p.vocoder.as_millis(), 6);
        assert_eq!(p.first_frame, Some(Duration::from_millis(20)));
        assert_eq!((p.frames, p.decode_steps, p.predictor_steps), (2, 2, 2));
    }
}

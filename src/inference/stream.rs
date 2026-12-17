// SPDX-License-Identifier: Apache-2.0

use super::{vocoder_input, DType, Qwen3TTSError, Result, Sampling, TTSInference, Tensor, Trace};
use crate::vocoder::VocoderStream;

struct PcmSink<'a, F> {
    decoder: VocoderStream<'a>,
    callback: F,
    batch: usize,
    sent: usize,
    cancelled: bool,
}

impl<F: FnMut(&[f32]) -> bool> PcmSink<'_, F> {
    fn flush(&mut self, frames: &[Tensor]) -> bool {
        let Some(codes) = vocoder_input(&frames[self.sent..], &[]) else {
            return true;
        };
        let pcm = self
            .decoder
            .decode(&codes)
            .to_dtype(DType::Float32)
            .contiguous()
            .to_vec_f32();
        self.sent = frames.len();
        self.cancelled = !(self.callback)(&pcm);
        !self.cancelled
    }
}

impl<F: FnMut(&[f32]) -> bool> Trace for PcmSink<'_, F> {
    fn on_frame(&mut self, frames: &[Tensor]) -> bool {
        frames.len() - self.sent < self.batch || self.flush(frames)
    }
}

impl TTSInference {
    /// Generate a preset voice in batches of codec frames (80 ms per frame).
    /// The callback receives the next contiguous 24 kHz mono PCM samples
    /// during decoding, including any final partial batch. Return false to
    /// cancel generation. The method returns false if the callback cancelled.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_with_instruct(
        &self,
        text: &str,
        speaker: &str,
        language: &str,
        instruct: &str,
        temperature: f64,
        top_k: i64,
        max_codes: i64,
        batch_frames: usize,
        callback: impl FnMut(&[f32]) -> bool,
    ) -> Result<bool> {
        if batch_frames == 0 {
            return Err(Qwen3TTSError::InvalidInput(
                "batch_frames must be positive".into(),
            ));
        }
        let vocoder = self
            .vocoder
            .as_ref()
            .ok_or_else(|| Qwen3TTSError::Generation("PCM streaming requires a vocoder".into()))?;
        let mut sink = PcmSink {
            decoder: VocoderStream::new(vocoder),
            callback,
            batch: batch_frames,
            sent: 0,
            cancelled: false,
        };
        let frames = self.instructed_codes(
            text,
            speaker,
            language,
            instruct,
            Sampling { temperature, top_k },
            max_codes,
            &mut sink,
        )?;
        if frames.is_empty() {
            return Err(Qwen3TTSError::Generation(
                "No codec frames to stream".into(),
            ));
        }
        Ok(!sink.cancelled && sink.flush(&frames))
    }
}

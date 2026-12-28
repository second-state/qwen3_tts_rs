// SPDX-License-Identifier: Apache-2.0

use super::{vocoder_input, DType, Qwen3TTSError, Result, Sampling, TTSInference, Tensor, Trace};
use crate::config::TalkerConfig;
use crate::vocoder::{Vocoder, VocoderStream};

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

fn require_preset(config: &TalkerConfig, speaker: &str) -> Result<()> {
    if !config
        .spk_id
        .as_ref()
        .is_some_and(|ids| ids.contains_key(&speaker.to_lowercase()))
    {
        return Err(Qwen3TTSError::InvalidInput(format!(
            "Preset voice '{speaker}' is unavailable on the loaded model"
        )));
    }
    Ok(())
}

impl TTSInference {
    // Check the same prerequisites before sending SSE headers and before
    // starting a stream directly from Rust.
    pub(crate) fn validate_stream(&self, speaker: &str) -> Result<&Vocoder> {
        require_preset(&self.config.talker_config, speaker)?;
        self.vocoder
            .as_ref()
            .ok_or_else(|| Qwen3TTSError::Generation("PCM streaming requires a vocoder".into()))
    }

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
        let vocoder = self.validate_stream(speaker)?;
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
        let complete = !sink.cancelled && sink.flush(&frames);
        // The last batch started context for a batch that never comes, and
        // Metal returns buffers just after a result is read. The audio is
        // already with the caller; wait so that memory after the call is
        // the same every time.
        #[cfg(feature = "mlx")]
        crate::backend::mlx::stream::synchronize();
        Ok(complete)
    }
}

#[test]
fn frame_streaming_requires_a_named_preset_even_with_speaker_zero() {
    let mut config = TalkerConfig::default();
    assert!(require_preset(&config, "vivian").is_err());
    config.spk_id = Some(Default::default());
    assert!(require_preset(&config, "vivian").is_err());
    config.spk_id = Some([("vivian".into(), 0)].into());
    assert!(require_preset(&config, "Vivian").is_ok());
    assert!(require_preset(&config, "missing").is_err());
}

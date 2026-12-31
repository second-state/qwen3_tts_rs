// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Decoding a recording in the formats clients send.
//!
//! [`decode_audio`] takes the bytes of a file and returns mono samples and
//! their sample rate. WAV is read by `hound` as before. Everything else
//! (MP3, FLAC, Ogg Vorbis, AAC in MP4/M4A, WebM, AIFF, CAF) goes through
//! `symphonia`, and Opus, which `symphonia` can find in Ogg and WebM files
//! but cannot decode, through libopus.

use crate::error::{Qwen3TTSError, Result};
use std::io::Cursor;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL, CODEC_TYPE_OPUS};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatOptions, FormatReader, Track};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// The formats named in error messages.
pub const FORMATS: &str = "WAV, MP3, FLAC, Ogg (Vorbis or Opus), M4A/MP4 (AAC), WebM or AIFF";

/// Opus always decodes at this rate.
const OPUS_RATE: u32 = 48_000;
/// The longest Opus frame: 120 ms.
const OPUS_MAX_FRAME: usize = 5760;

fn audio_error(message: impl Into<String>) -> Qwen3TTSError {
    Qwen3TTSError::Audio(message.into())
}

/// Mono samples in [-1, 1] and the sample rate of an audio file's bytes.
///
/// Channels are averaged. The format is recognized from the content, not
/// from a file name.
pub fn decode_audio(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.is_empty() {
        return Err(audio_error("The recording is empty"));
    }
    if bytes.starts_with(b"RIFF") {
        // The reader this crate has always used for WAV, so that WAV input
        // gives the same samples as before. A WAV file it cannot read (ADPCM,
        // more than two channels) falls through to the general decoder.
        if let Ok((samples, rate)) = wav(bytes) {
            return Ok((samples, rate));
        }
    }
    decode_with_symphonia(bytes)
}

/// WAV by `hound`, any number of channels averaged to one.
fn wav(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| audio_error(format!("Failed to parse WAV data: {e}")))?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .collect::<std::result::Result<_, _>>(),
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|s| s as f32 / scale))
                .collect::<std::result::Result<_, _>>()
        }
    }
    .map_err(|e| audio_error(format!("Failed to read WAV samples: {e}")))?;
    Ok((downmix(samples, spec.channels as usize), spec.sample_rate))
}

/// Average interleaved channels into one.
fn downmix(samples: Vec<f32>, channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return samples;
    }
    samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

fn decode_with_symphonia(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let unknown = || audio_error(format!("Unrecognized audio format. Send {FORMATS}"));
    let source = MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            source,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|_| unknown())?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .cloned()
        .ok_or_else(unknown)?;
    if track.codec_params.codec == CODEC_TYPE_OPUS {
        return decode_opus(format.as_mut(), &track);
    }

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| audio_error(format!("Unsupported audio codec: {e}. Send {FORMATS}")))?;
    let mut samples = Vec::new();
    let mut rate = track.codec_params.sample_rate;
    let mut channels = track.codec_params.channels.map(|c| c.count());
    while let Some(packet) = next_packet(format.as_mut(), track.id)? {
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                rate = Some(spec.rate);
                channels = Some(spec.channels.count());
                let mut buffer = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                buffer.copy_interleaved_ref(decoded);
                samples.extend_from_slice(buffer.samples());
            }
            // A damaged packet: skip it, as players do.
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(audio_error(format!("Failed to decode audio: {e}"))),
        }
    }
    let rate = rate.ok_or_else(|| audio_error("The recording does not state its sample rate"))?;
    Ok((downmix(samples, channels.unwrap_or(1)), rate))
}

/// The next packet of one track, or `None` at the end of the file.
fn next_packet(
    format: &mut dyn FormatReader,
    track: u32,
) -> Result<Option<symphonia::core::formats::Packet>> {
    loop {
        match format.next_packet() {
            Ok(packet) if packet.track_id() == track => return Ok(Some(packet)),
            Ok(_) => continue,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Ok(None)
            }
            Err(SymphoniaError::ResetRequired) => return Ok(None),
            Err(e) => return Err(audio_error(format!("Failed to read audio: {e}"))),
        }
    }
}

/// Opus packets of an Ogg or WebM file, decoded by libopus at 48 kHz.
fn decode_opus(format: &mut dyn FormatReader, track: &Track) -> Result<(Vec<f32>, u32)> {
    use audiopus::coder::Decoder;
    use audiopus::{Channels, SampleRate};

    // The identification header ("OpusHead"): channel count in byte 9,
    // samples to drop at the start in bytes 10 and 11.
    let head = track
        .codec_params
        .extra_data
        .as_deref()
        .filter(|head| head.len() >= 12 && head.starts_with(b"OpusHead"));
    let channels = head
        .map(|head| head[9] as usize)
        .or(track.codec_params.channels.map(|c| c.count()))
        .unwrap_or(1);
    let skip = head.map_or(0, |head| u16::from_le_bytes([head[10], head[11]]) as usize);
    let layout = match channels {
        1 => Channels::Mono,
        2 => Channels::Stereo,
        n => {
            return Err(audio_error(format!(
                "Opus audio with {n} channels is not supported. Send mono or stereo"
            )))
        }
    };
    let opus_error = |e: audiopus::Error| audio_error(format!("Failed to decode Opus audio: {e}"));
    let mut decoder = Decoder::new(SampleRate::Hz48000, layout).map_err(opus_error)?;
    let mut frame = vec![0f32; OPUS_MAX_FRAME * channels];
    let mut samples = Vec::new();
    while let Some(packet) = next_packet(format, track.id)? {
        let decoded = decoder
            .decode_float(Some(&packet.data[..]), &mut frame[..], false)
            .map_err(opus_error)?;
        samples.extend_from_slice(&frame[..decoded * channels]);
    }
    let mut mono = downmix(samples, channels);
    mono.drain(..skip.min(mono.len()));
    Ok((mono, OPUS_RATE))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WAV file of interleaved 16-bit samples.
    fn wav_bytes(channels: u16, rate: u32, frames: &[i16]) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut bytes = Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut bytes, spec).unwrap();
        for &s in frames {
            writer.write_sample(s).unwrap();
        }
        writer.finalize().unwrap();
        bytes.into_inner()
    }

    #[test]
    fn wav_keeps_rate_and_averages_channels() {
        let (mono, rate) = decode_audio(&wav_bytes(1, 16_000, &[0, 16384, -16384])).unwrap();
        assert_eq!(rate, 16_000);
        assert_eq!(mono, vec![0.0, 0.5, -0.5]);

        let (stereo, rate) =
            decode_audio(&wav_bytes(2, 44_100, &[16384, 0, -16384, -16384])).unwrap();
        assert_eq!(rate, 44_100);
        assert_eq!(stereo, vec![0.25, -0.5]);

        // Three channels: one frame, the mean of its samples.
        let (three, _) = decode_audio(&wav_bytes(3, 48_000, &[16384, 16384, -16384])).unwrap();
        assert_eq!(three.len(), 1);
        assert!((three[0] - 0.5 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_what_is_not_audio() {
        assert!(decode_audio(&[]).is_err());
        let message = decode_audio(b"this is not a recording, just some text to probe")
            .unwrap_err()
            .to_string();
        assert!(message.contains("Unrecognized audio format"), "{message}");
        // A WAV header without a body is an error, not an empty recording.
        assert!(decode_audio(b"RIFF\0\0\0\0WAVE").is_err());
    }
}

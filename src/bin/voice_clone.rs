// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Clone a voice from reference audio and generate speech.
//!
//! Usage:
//!   voice_clone <model_path> <ref_audio> [text] [language] [ref_text]
//!
//! Without ref_text (x-vector only mode):
//!   voice_clone models/Qwen3-TTS-12Hz-0.6B-Base ref.wav \
//!     "Hello world, this is a voice cloning test." english
//!
//! With ref_text (ICL mode, higher quality):
//!   voice_clone models/Qwen3-TTS-12Hz-0.6B-Base ref.wav \
//!     "Hello world, this is a voice cloning test." english \
//!     "This is the transcript of the reference audio."

use clap::Parser;
use qwen3_tts_rs::api::chunking::chunk_text;
use qwen3_tts_rs::audio::write_wav_file;
use qwen3_tts_rs::audio_encoder::AudioEncoder;
use qwen3_tts_rs::inference::TTSInference;
use qwen3_tts_rs::speaker_encoder::SpeakerEncoder;
use qwen3_tts_rs::tensor::{Device, Precision};
use std::path::Path;

/// Clone a voice using an optional reference transcript for ICL.
#[derive(Parser)]
struct Args {
    /// Compute device (auto, cpu, cuda, cuda:N or metal, depending on backend).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Decoder precision. `auto` is BF16 on the MLX GPU and FP32 elsewhere.
    /// INT8 quantizes linear weights (libtorch CPU or MLX GPU).
    #[arg(long, value_enum, default_value_t)]
    precision: Precision,
    model_path: String,
    ref_audio: String,
    #[arg(
        allow_hyphen_values = true,
        default_value = "Hello! This is a test of voice cloning with Qwen3 TTS."
    )]
    text: String,
    #[arg(default_value = "english")]
    language: String,
    #[arg(allow_hyphen_values = true)]
    ref_text: Option<String>,
}

fn main() -> anyhow::Result<()> {
    qwen3_tts_rs::init_cli_logging();
    let args = Args::parse();
    let model_path = &args.model_path;
    let ref_audio_path = &args.ref_audio;
    let text = args.text.as_str();
    let language = args.language.as_str();
    let ref_text = args.ref_text.as_deref();
    let icl_mode = ref_text.is_some();

    println!("=== Qwen3 TTS Voice Clone Demo ===");
    if icl_mode {
        println!("Mode: ICL (In-Context Learning)");
    } else {
        println!("Mode: X-vector only");
    }
    println!();

    let device = Device::select(&args.device)?;
    println!(
        "Device: {device}, precision: {}",
        args.precision.resolve(device)
    );

    // Step 1: Load model
    println!("Loading model from: {}", model_path);
    let inference =
        TTSInference::new_with_precision(Path::new(model_path), device, args.precision)?;

    // Step 2: Load speaker encoder from the same weights
    println!();
    println!("Loading speaker encoder...");
    let se_config = inference.config().speaker_encoder_config.clone();
    let speaker_encoder = SpeakerEncoder::load(inference.weights(), &se_config, device)?;

    // Step 3: Load reference audio
    println!();
    println!("Loading reference audio: {}", ref_audio_path);
    let (ref_samples, ref_sr) = qwen3_tts_rs::audio::load_wav_file(ref_audio_path)?;
    println!(
        "  {} samples at {} Hz ({:.2}s)",
        ref_samples.len(),
        ref_sr,
        ref_samples.len() as f64 / ref_sr as f64
    );

    // Resample to 24kHz if needed
    let ref_samples = if ref_sr != se_config.sample_rate {
        println!(
            "  Resampling from {} Hz to {} Hz...",
            ref_sr, se_config.sample_rate
        );
        qwen3_tts_rs::audio::resample(&ref_samples, ref_sr, se_config.sample_rate)?
    } else {
        ref_samples
    };

    // Step 4: Extract speaker embedding
    println!("Extracting speaker embedding...");
    let speaker_embedding = speaker_encoder.extract_embedding(&ref_samples)?;
    println!("  Speaker embedding shape: {:?}", speaker_embedding.size());
    let emb_sq = &speaker_embedding * &speaker_embedding;
    let emb_norm = emb_sq.mean_all().try_into_f64().unwrap_or(0.0).sqrt()
        * (speaker_embedding.numel() as f64).sqrt();
    println!("  Speaker embedding norm: {:.4}", emb_norm);

    // Step 5: Generate speech
    println!();
    println!("Generating speech...");
    println!("  Text: \"{}\"", text);
    println!("  Language: {}", language);
    if let Some(rt) = ref_text {
        println!("  Reference text: \"{}\"", rt);
    }
    println!();

    // Chinese as the model reads it best, in the text and in the transcript
    // of the reference recording: Simplified characters, and Taiwan's
    // readings for `zh-TW`. See `qwen3_tts_rs::chinese`.
    let chunks: Vec<String> = chunk_text(text, 400)
        .iter()
        .map(|chunk| qwen3_tts_rs::chinese::for_model(chunk, language).into_owned())
        .collect();
    let ref_text = ref_text.map(|text| qwen3_tts_rs::chinese::for_model(text, language));
    let ref_text = ref_text.as_deref();
    let num_chunks = chunks.len();

    // Pre-load audio encoder and encode reference audio once (for ICL mode)
    let icl_data = if icl_mode {
        let ref_text_str = ref_text.unwrap();

        println!("=== ICL Mode: Encoding reference audio ===");
        let speech_tokenizer_path = Path::new(model_path)
            .join("speech_tokenizer")
            .join("model.safetensors");
        let audio_encoder = AudioEncoder::load(&speech_tokenizer_path, device)?;

        println!();
        println!("Encoding reference audio to codec tokens...");
        let ref_codes = audio_encoder.encode(&ref_samples)?;
        println!("  Encoded {} codec frames", ref_codes.len());

        Some((ref_codes, ref_text_str))
    } else {
        None
    };

    println!();
    println!("=== Generating speech ===");

    let mut all_waveform: Vec<f32> = Vec::new();
    let mut sample_rate = 24000u32;

    for (i, chunk) in chunks.iter().enumerate() {
        if num_chunks > 1 {
            println!("Generating chunk {}/{}...", i + 1, num_chunks);
            println!("  Chunk: \"{}\"", chunk);
        }

        let (waveform, sr) = if let Some((ref ref_codes, ref_text_str)) = &icl_data {
            inference.generate_with_icl(
                chunk,
                ref_text_str,
                ref_codes,
                &speaker_embedding,
                language,
                0.9,
                50,
                2048,
            )?
        } else {
            inference.generate_with_xvector(chunk, &speaker_embedding, language, 0.9, 50, 2048)?
        };

        sample_rate = sr;
        all_waveform.extend_from_slice(&waveform);
    }

    // Write output
    let output_path = "output_voice_clone.wav";
    println!();
    println!("Writing output to: {}", output_path);
    write_wav_file(output_path, &all_waveform, sample_rate)?;

    println!(
        "Done! Generated {} samples at {} Hz",
        all_waveform.len(),
        sample_rate
    );
    println!(
        "Duration: {:.2} seconds",
        all_waveform.len() as f64 / sample_rate as f64
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyphenated_dialogue_and_transcript_can_be_mixed_with_device() {
        let args = Args::try_parse_from([
            "voice_clone",
            "model",
            "ref.wav",
            "- Do you hear me?",
            "english",
            "-- Yes, I do.",
            "--device",
            "cpu",
        ])
        .unwrap();
        assert_eq!(args.text, "- Do you hear me?");
        assert_eq!(args.ref_text.as_deref(), Some("-- Yes, I do."));
        assert_eq!(args.device, "cpu");
    }

    #[test]
    fn device_option_is_not_consumed_as_optional_text_or_transcript() {
        for extra in [vec![], vec!["hello", "english"]] {
            let mut args = vec!["voice_clone", "model", "ref.wav"];
            args.extend(extra);
            args.extend(["--device", "cuda:1", "--precision", "bf16"]);
            let args = Args::try_parse_from(args).unwrap();
            assert_eq!(args.device, "cuda:1");
            assert_eq!(args.precision, Precision::Bf16);
            assert!(args.ref_text.is_none());
        }
    }
}

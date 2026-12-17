// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Generate speech from text using Qwen3 TTS.

use clap::Parser;
use qwen3_tts_rs::api::narration::Narration;
use qwen3_tts_rs::api::prosody::Prosody;
use qwen3_tts_rs::audio::write_wav_file;
use qwen3_tts_rs::inference::TTSInference;
use qwen3_tts_rs::tensor::{Device, Precision};
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;

/// Generate speech with a Qwen3 CustomVoice model.
#[derive(Parser, Debug)]
struct Args {
    /// Compute device (auto, cpu, cuda, cuda:N or metal, depending on backend).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Decoder precision. INT8 quantizes linear weights on libtorch CPU only.
    #[arg(long, value_enum, default_value_t)]
    precision: Precision,
    model_path: PathBuf,
    #[arg(default_value = "Hello! This is a test of the Qwen3 TTS system.")]
    text: String,
    #[arg(default_value = "Vivian")]
    speaker: String,
    #[arg(default_value = "english")]
    language: String,
    /// Optional style direction for 1.7B CustomVoice.
    #[arg(default_value = "")]
    instruction: String,
    #[command(flatten)]
    prosody: Prosody,
    #[command(flatten)]
    narration: Narration,
    /// WAV to guide pitch variation and pauses while keeping the preset voice.
    #[arg(long)]
    prosody_reference: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let Args {
        device,
        precision,
        model_path,
        text,
        speaker,
        language,
        instruction,
        prosody,
        narration,
        prosody_reference,
    } = Args::parse();
    anyhow::ensure!(!text.trim().is_empty(), "Input text is empty");
    let reference = prosody_reference
        .map(File::open)
        .transpose()?
        .map(BufReader::new);
    let chunks =
        narration.plan_with_reader(prosody, &text, &language, &instruction, false, reference)?;

    let device = Device::select(&device)?;
    println!("Device: {device}, precision: {precision}");

    println!("Loading model from: {}", model_path.display());

    let inference = TTSInference::new_with_precision(&model_path, device, precision)?;

    println!();
    println!("Generating speech...");
    println!("  Text: \"{}\"", text);
    println!("  Speaker: {}", speaker);
    println!("  Language: {}", language);
    if !instruction.is_empty() {
        println!("  Instruction: \"{}\"", instruction);
    }
    println!();

    prosody
        .validate_plan(inference.config(), &chunks, false)
        .map_err(anyhow::Error::msg)?;
    let num_chunks = chunks.len();

    let mut all_waveform: Vec<f32> = Vec::new();
    let mut sample_rate = 24000u32;

    for (i, chunk) in chunks.iter().enumerate() {
        if num_chunks > 1 {
            println!("Generating chunk {}/{}...", i + 1, num_chunks);
            println!("  Chunk: \"{}\"", chunk.text);
        }

        let (mut waveform, sr) = inference.generate_with_instruct(
            &chunk.text,
            &speaker,
            &language,
            &chunk.instruction,
            0.9,  // temperature
            50,   // top_k
            2048, // max_codes
        )?;

        sample_rate = sr;
        prosody.limit_pauses(&mut waveform, sr);
        all_waveform.extend_from_slice(&waveform);
    }

    let output_path = "output.wav";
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
    fn narration_flags_keep_the_requested_voice() {
        let args = Args::try_parse_from([
            "tts",
            "model",
            "你猜？\n三分鐘！",
            "Vivian",
            "chinese",
            "--emotion",
            "好奇",
            "--emotion",
            "驚喜",
            "--emphasis",
            "三分鐘",
            "--pace",
            "brisk",
            "--prosody-reference",
            "story.wav",
        ])
        .unwrap();
        assert_eq!(args.speaker, "Vivian");
        assert_eq!(args.narration.emotions, ["好奇", "驚喜"]);
        assert_eq!(args.narration.emphasis, ["三分鐘"]);
        assert_eq!(args.prosody_reference, Some("story.wav".into()));
    }

    #[test]
    fn precision_defaults_to_fp32_and_rejects_unknown_values() {
        let args = Args::try_parse_from(["tts", "model"]).unwrap();
        assert_eq!(args.precision, Precision::Fp32);
        for precision in [Precision::Fp16, Precision::Bf16, Precision::Int8] {
            let args =
                Args::try_parse_from(["tts", "model", "--precision", &precision.to_string()])
                    .unwrap();
            assert_eq!(args.precision, precision);
        }
        assert!(Args::try_parse_from(["tts", "model", "--precision", "int4"]).is_err());
    }

    #[test]
    fn positional_instruction_and_style_flags_are_independent() {
        let args = Args::try_parse_from([
            "tts",
            "models/voice",
            "Hello!",
            "Vivian",
            "english",
            "Be cheerful",
        ])
        .unwrap();
        assert_eq!(args.instruction, "Be cheerful");
        assert!(!args.prosody.expressive);
        let args = Args::try_parse_from([
            "tts",
            "models/voice",
            "你好？",
            "Vivian",
            "chinese",
            "--expressive",
            "--max-pause-ms",
            "250",
        ])
        .unwrap();
        assert!(args.instruction.is_empty());
        assert!(args.prosody.expressive);
        assert_eq!(args.prosody.max_pause_ms, Some(250));
    }
}

// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Generate speech from text using Qwen3 TTS.

use clap::Parser;
use qwen3_tts_rs::api::narration::Narration;
use qwen3_tts_rs::api::prosody::Prosody;
use qwen3_tts_rs::audio::write_wav;
use qwen3_tts_rs::inference::TTSInference;
use qwen3_tts_rs::tensor::{Device, Precision};
use same_file::Handle;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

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
    /// Destination WAV. Must differ from the prosody reference.
    #[arg(long, default_value = "output.wav")]
    output: PathBuf,
}

fn check_destination(reference: &Handle, output: &Handle) -> anyhow::Result<()> {
    anyhow::ensure!(
        reference != output,
        "The output would overwrite --prosody-reference. Choose a different --output path."
    );
    Ok(())
}

fn open_reference(path: &Path, output: &Path) -> anyhow::Result<Handle> {
    let reference = Handle::from_file(File::open(path)?)?;
    if output.try_exists()? {
        // Check identity without requiring read access or changing the file.
        let file = File::options().write(true).truncate(false).open(output)?;
        check_destination(&reference, &Handle::from_file(file)?)?;
    }
    Ok(reference)
}

fn open_output(path: &Path, reference: Option<&Handle>) -> anyhow::Result<File> {
    let Some(reference) = reference else {
        return Ok(File::create(path)?);
    };
    // The destination may have changed during synthesis. Check the actual
    // file we will write before truncating it, including links to the input.
    let file = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    check_destination(reference, &Handle::from_file(file.try_clone()?)?)?;
    file.set_len(0)?;
    Ok(file)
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
        output,
    } = Args::parse();
    anyhow::ensure!(!text.trim().is_empty(), "Input text is empty");
    let reference = prosody_reference
        .as_deref()
        .map(|path| open_reference(path, &output))
        .transpose()?;
    let reader = reference
        .as_ref()
        .map(|file| BufReader::new(file.as_file()));
    let chunks =
        narration.plan_with_reader(prosody, &text, &language, &instruction, false, reader)?;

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

    println!();
    println!("Writing output to: {}", output.display());

    let file = open_output(&output, reference.as_ref())?;
    write_wav(BufWriter::new(file), &all_waveform, sample_rate)?;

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
        assert_eq!(args.output, Path::new("output.wav"));
    }

    #[test]
    fn rejects_reference_aliases_before_synthesis_and_before_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let reference = dir.path().join("output.wav");
        let output = dir.path().join("new.wav");
        std::fs::write(&reference, b"recording").unwrap();
        assert!(open_reference(&reference, &reference).is_err());
        let input = open_reference(&reference, &output).unwrap();
        assert!(!output.exists());

        // A link created during synthesis must not bypass the initial check.
        std::fs::hard_link(&reference, &output).unwrap();
        assert!(open_reference(&reference, &output).is_err());
        assert!(open_output(&output, Some(&input)).is_err());
        #[cfg(unix)]
        {
            let link = dir.path().join("alias.wav");
            std::os::unix::fs::symlink(&reference, &link).unwrap();
            assert!(open_reference(&link, &reference).is_err());
            assert!(open_output(&link, Some(&input)).is_err());
        }
        assert_eq!(std::fs::read(reference).unwrap(), b"recording");
    }

    #[cfg(unix)]
    #[test]
    fn write_only_output_is_checked_without_truncating_it() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let reference = dir.path().join("reference.wav");
        let output = dir.path().join("output.wav");
        std::fs::write(&reference, b"recording").unwrap();
        std::fs::write(&output, [0; 100]).unwrap();
        std::fs::set_permissions(&output, std::fs::Permissions::from_mode(0o200)).unwrap();

        let input = open_reference(&reference, &output).unwrap();
        assert_eq!(output.metadata().unwrap().len(), 100);
        let file = open_output(&output, Some(&input)).unwrap();
        let samples = [0.25, -0.5];
        write_wav(BufWriter::new(file), &samples, 24000).unwrap();
        std::fs::set_permissions(&output, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            std::fs::read(output).unwrap(),
            qwen3_tts_rs::audio::write_wav_bytes(&samples, 24000).unwrap()
        );
        assert_eq!(std::fs::read(reference).unwrap(), b"recording");
    }

    #[test]
    fn previous_output_can_guide_synthesis_to_a_different_file() {
        let dir = tempfile::tempdir().unwrap();
        let reference = dir.path().join("output.wav");
        let output = dir.path().join("new.wav");
        let args = Args::try_parse_from([
            "tts",
            "model",
            "--prosody-reference",
            reference.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ])
        .unwrap();
        std::fs::write(&reference, b"recording").unwrap();
        std::fs::write(&output, [0; 100]).unwrap();
        let input =
            open_reference(args.prosody_reference.as_deref().unwrap(), &args.output).unwrap();
        let file = open_output(&args.output, Some(&input)).unwrap();
        let samples = [0.2, -0.5];
        write_wav(BufWriter::new(file), &samples, 24000).unwrap();
        assert_eq!(
            std::fs::read(output).unwrap(),
            qwen3_tts_rs::audio::write_wav_bytes(&samples, 24000).unwrap()
        );
        assert_eq!(std::fs::read(reference).unwrap(), b"recording");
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
    fn v2_is_opt_in_and_keeps_style_and_pause_overrides() {
        let default = Args::try_parse_from(["tts", "model"]).unwrap();
        assert!(!default.prosody.expressive_v2);
        let args = Args::try_parse_from([
            "tts",
            "model",
            "知道嗎？只要三分鐘！",
            "Vivian",
            "chinese",
            "輕聲。",
            "--expressive-v2",
            "--max-pause-ms",
            "0",
        ])
        .unwrap();
        assert!(args.prosody.expressive_v2);
        assert!(!args.prosody.expressive);
        assert_eq!(args.prosody.max_pause_ms, Some(0));
        let plan = args
            .narration
            .plan(
                args.prosody,
                &args.text,
                &args.language,
                &args.instruction,
                false,
                None,
            )
            .unwrap();
        assert_eq!(plan.len(), 2);
        assert!(plan[1].instruction.starts_with("輕聲。"));
        assert!(plan[1].instruction.contains("重讀「三分鐘」"));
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

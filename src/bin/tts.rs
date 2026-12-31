// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Generate speech from text using Qwen3 TTS.

use clap::Parser;
use qwen3_tts_rs::api::narration::Narration;
use qwen3_tts_rs::api::prosody::Prosody;
use qwen3_tts_rs::audio::write_wav;
use qwen3_tts_rs::audio_encoder::AudioEncoder;
use qwen3_tts_rs::config::Qwen3TTSConfig;
use qwen3_tts_rs::inference::{detect_language, language_name, TTSInference};
use qwen3_tts_rs::speaker_encoder::SpeakerEncoder;
use qwen3_tts_rs::tensor::{Device, Precision, Tensor};
use qwen3_tts_rs::voices::VoiceFolder;
use same_file::Handle;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

/// Generate speech with a preset voice of a Qwen3 CustomVoice model, or with
/// a reference voice of a voices folder on any model.
#[derive(Parser, Debug)]
struct Args {
    /// Compute device (auto, cpu, cuda, cuda:N or metal, depending on backend).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Decoder precision. `auto` is BF16 on the MLX GPU and FP32 elsewhere.
    /// INT8 quantizes linear weights (libtorch CPU or MLX GPU).
    #[arg(long, value_enum, default_value_t)]
    precision: Precision,
    model_path: PathBuf,
    #[arg(default_value = "Hello! This is a test of the Qwen3 TTS system.")]
    text: String,
    /// A preset voice of the model, or a voice of the --voices folder.
    #[arg(default_value = "Vivian")]
    speaker: String,
    /// Language name or code. Without it a voice of the --voices folder
    /// speaks its own language, or else the language of the text, and a
    /// preset voice speaks English.
    language: Option<String>,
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
    /// Folder of reference voices: `<name>.wav` with `<name>.txt`, and
    /// `<name>.<language>.wav` for a recording per language.
    #[arg(long)]
    voices: Option<PathBuf>,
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
    qwen3_tts_rs::init_cli_logging();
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
        voices,
        output,
    } = Args::parse();
    anyhow::ensure!(!text.trim().is_empty(), "Input text is empty");
    // A voice of the folder, if the name is one. Its language tags are
    // checked once the model is loaded.
    let folder = voices
        .as_deref()
        .map(|dir| VoiceFolder::load(dir, |_| Ok(())))
        .transpose()?;
    // A model's own preset of that name comes first.
    let presets: Vec<String> = Qwen3TTSConfig::from_file(&model_path.join("config.json"))
        .ok()
        .and_then(|config| config.talker_config.spk_id)
        .map(|ids| ids.keys().map(|name| name.to_lowercase()).collect())
        .unwrap_or_default();
    let named = folder
        .as_ref()
        .and_then(|folder| folder.resolve(&speaker, &presets));
    // A model without presets has only the folder's voices to name.
    if let (Some(folder), None, true) = (&folder, named, presets.is_empty()) {
        let names: Vec<&str> = folder.voices.keys().map(String::as_str).collect();
        anyhow::ensure!(
            names.is_empty(),
            "Unknown voice '{speaker}'. Reference voices: {}",
            names.join(", ")
        );
    }
    // The language: the one given, else the voice's. Without either, a
    // reference voice takes it from the text and a preset speaks English.
    let tag = language
        .or_else(|| named.and_then(|(_, voice)| voice.language.clone()))
        .or_else(|| named.is_none().then(|| "english".to_owned()));
    // The narration planner compares names, so a code becomes a name here.
    let language = match &tag {
        Some(tag) => language_name(tag).to_owned(),
        None => detect_language(&text).to_owned(),
    };
    let reference = prosody_reference
        .as_deref()
        .map(|path| open_reference(path, &output))
        .transpose()?;
    let reader = reference
        .as_ref()
        .map(|file| BufReader::new(file.as_file()));
    let mut chunks =
        narration.plan_with_reader(prosody, &text, &language, &instruction, false, reader)?;
    // Chinese as the model reads it best: Simplified characters, and
    // Taiwan's readings for `zh-TW`. See `qwen3_tts_rs::chinese`.
    for chunk in &mut chunks {
        let tag = tag
            .as_deref()
            .unwrap_or_else(|| detect_language(&chunk.text));
        chunk.text = qwen3_tts_rs::chinese::for_model(&chunk.text, tag).into_owned();
    }

    let device = Device::select(&device)?;
    println!("Device: {device}, precision: {}", precision.resolve(device));

    println!("Loading model from: {}", model_path.display());

    let inference = TTSInference::new_with_precision(&model_path, device, precision)?;

    println!();
    println!("Generating speech...");
    println!("  Text: \"{}\"", text);
    match named {
        Some((name, _)) => println!("  Voice: {name} (reference voice)"),
        None => println!("  Speaker: {}", speaker),
    }
    println!("  Language: {}", language);
    if !instruction.is_empty() {
        println!("  Instruction: \"{}\"", instruction);
    }
    println!();

    if let Some(tag) = &tag {
        inference.validate_language(tag)?;
    }
    prosody
        .validate_plan(inference.config(), &chunks, named.is_some())
        .map_err(anyhow::Error::msg)?;
    let num_chunks = chunks.len();

    // A reference voice is cloned as the API server does it: the model
    // continues the recording. The speaker encoder of a Base model adds the
    // speaker's x-vector; other models use zeros in its place.
    let encoders = match named {
        Some(_) => {
            let tokenizer = model_path
                .join("speech_tokenizer")
                .join("model.safetensors");
            let config = inference.config().speaker_encoder_config.clone();
            let speaker = SpeakerEncoder::load(inference.weights(), &config, device).ok();
            Some((
                AudioEncoder::load(&tokenizer, device)?,
                speaker,
                config.sample_rate,
            ))
        }
        None => None,
    };
    // Each recording of the voice, encoded when a chunk first needs it.
    let mut encoded: Vec<Option<(Tensor, Vec<Vec<i64>>)>> = Vec::new();
    encoded.resize_with(named.map_or(0, |(_, voice)| voice.recordings.len()), || {
        None
    });

    let mut all_waveform: Vec<f32> = Vec::new();
    let mut sample_rate = 24000u32;

    for (i, chunk) in chunks.iter().enumerate() {
        if num_chunks > 1 {
            println!("Generating chunk {}/{}...", i + 1, num_chunks);
            println!("  Chunk: \"{}\"", chunk.text);
        }

        let language = match &tag {
            Some(_) => language.as_str(),
            None => detect_language(&chunk.text),
        };
        let (mut waveform, sr) = if let (Some((_, voice)), Some((audio, speaker, rate))) =
            (named, &encoders)
        {
            let at = voice.recording_for(language);
            let recording = &voice.recordings[at];
            if encoded[at].is_none() {
                let samples = if recording.rate == *rate {
                    recording.samples.clone()
                } else {
                    qwen3_tts_rs::audio::resample(&recording.samples, recording.rate, *rate)?
                };
                let embedding = match speaker {
                    Some(speaker) => speaker.extract_embedding(&samples)?,
                    None => {
                        Tensor::from_slice_f32(&vec![
                            0.0;
                            inference.config().talker_config.hidden_size
                        ])
                    }
                };
                encoded[at] = Some((embedding, audio.encode(&samples)?));
            }
            let (embedding, codes) = encoded[at].as_ref().expect("encoded above");
            inference.generate_with_icl(
                &chunk.text,
                &recording.text,
                codes,
                embedding,
                language,
                0.9,
                50,
                2048,
            )?
        } else {
            inference.generate_with_instruct(
                &chunk.text,
                &speaker,
                language,
                &chunk.instruction,
                0.9,  // temperature
                50,   // top_k
                2048, // max_codes
            )?
        };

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
    fn precision_defaults_to_auto_and_rejects_unknown_values() {
        let args = Args::try_parse_from(["tts", "model"]).unwrap();
        assert_eq!(args.precision, Precision::Auto);
        for precision in [
            Precision::Fp32,
            Precision::Fp16,
            Precision::Bf16,
            Precision::Int8,
        ] {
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

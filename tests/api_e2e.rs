// SPDX-License-Identifier: Apache-2.0

//! End-to-end test of the API server with real weights.
//!
//! It starts the `api_server` binary on a free port and sends it what
//! clients send: plain OpenAI speech requests, and requests that bring a
//! reference recording in each of the forms the server accepts. It runs on
//! either backend and with any model; what a model cannot do (clone a voice
//! without a transcript, on a CustomVoice model) is expected as an error.
//!
//! ```bash
//! cargo test --release --test api_e2e -- --ignored --nocapture
//! QWEN3_TTS_E2E_MODEL=models/Qwen3-TTS-12Hz-0.6B-CustomVoice cargo test ...
//! ```
//!
//! | Variable | Default |
//! |----------|---------|
//! | `QWEN3_TTS_E2E_MODEL` | `models/Qwen3-TTS-12Hz-1.7B-Base` |
//! | `QWEN3_TTS_E2E_VOICES` | `voices` (the folder of the repository) |
//! | `QWEN3_TTS_TEST_DEVICE` | `auto` |
//! | `QWEN3_TTS_TEST_PRECISION` | `auto` |
//!
//! Every case is run and reported, and the test fails at the end if any
//! did. The server's log is in `target/tmp/api_e2e.log`.

use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use qwen3_tts_rs::api::types::OPENAI_VOICES;
use qwen3_tts_rs::audio::decode::decode_audio;
use qwen3_tts_rs::audio::write_wav_bytes;
use qwen3_tts_rs::config::{Qwen3TTSConfig, TTSModelType};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// The sentence most requests speak.
const TEXT: &str = "The meeting has moved to Thursday afternoon at three.";
/// A short one, for cases that only differ in the voice.
const SHORT: &str = "Good morning, everyone.";
/// What the reference recordings made during the test say.
const REFERENCE_TEXT: &str =
    "Thank you for calling. Your order has been confirmed and will arrive on Friday.";

/// The running server. Stopped when dropped.
struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Response {
    status: u16,
    content_type: String,
    body: Vec<u8>,
}

impl Response {
    /// The `error.message` of an error response.
    fn message(&self) -> String {
        serde_json::from_slice::<Value>(&self.body)
            .ok()
            .and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
            .unwrap_or_else(|| {
                String::from_utf8_lossy(&self.body)
                    .chars()
                    .take(200)
                    .collect()
            })
    }
}

impl Server {
    fn start(model: &Path, voices: Option<&Path>) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .expect("a free port")
            .port();
        let log_path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("api_e2e.log");
        let log = std::fs::File::create(&log_path).expect("the server log");
        let mut command = Command::new(env!("CARGO_BIN_EXE_api_server"));
        command.arg(model).args(["--port", &port.to_string()]);
        if let Some(voices) = voices {
            command.arg("--voices").arg(voices);
        }
        for (variable, option) in [
            ("QWEN3_TTS_TEST_DEVICE", "--device"),
            ("QWEN3_TTS_TEST_PRECISION", "--precision"),
        ] {
            if let Ok(value) = std::env::var(variable) {
                command.args([option, &value]);
            }
        }
        let child = command
            .env("RUST_LOG", "info")
            .stdout(Stdio::from(log.try_clone().expect("the server log")))
            .stderr(Stdio::from(log))
            .spawn()
            .expect("start api_server");
        let mut server = Server { child, port };
        let started = Instant::now();
        loop {
            if let Some(status) = server.child.try_wait().expect("server status") {
                panic!("api_server exited ({status}); see {}", log_path.display());
            }
            if server
                .try_request("GET", "/health", None)
                .is_some_and(|r| r.status == 200)
            {
                return server;
            }
            assert!(
                started.elapsed() < Duration::from_secs(600),
                "api_server did not come up; see {}",
                log_path.display()
            );
            std::thread::sleep(Duration::from_millis(500));
        }
    }

    /// One HTTP exchange, or `None` when the server is not reachable.
    fn try_request(&self, method: &str, path: &str, body: Option<&[u8]>) -> Option<Response> {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).ok()?;
        stream
            .set_read_timeout(Some(Duration::from_secs(1800)))
            .ok()?;
        let body = body.unwrap_or_default();
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            body.len()
        );
        // A server that refuses a body by its size answers before it has
        // read it all, so a failed write is not the end of the exchange.
        let _ = stream
            .write_all(head.as_bytes())
            .and_then(|_| stream.write_all(body));
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
        let head = String::from_utf8_lossy(&raw[..split]).to_lowercase();
        let status = head.split_whitespace().nth(1)?.parse().ok()?;
        let header = |name: &str| {
            head.lines()
                .find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))
                .map(|value| value.trim().to_owned())
                .unwrap_or_default()
        };
        let mut body = raw[split + 4..].to_vec();
        if header("transfer-encoding").contains("chunked") {
            body = dechunk(&body);
        }
        Some(Response {
            status,
            content_type: header("content-type"),
            body,
        })
    }

    fn get(&self, path: &str) -> Response {
        self.try_request("GET", path, None).expect("a response")
    }

    fn speech(&self, body: &Value) -> Response {
        self.try_request(
            "POST",
            "/v1/audio/speech",
            Some(body.to_string().as_bytes()),
        )
        .expect("a response")
    }
}

/// The payload of a chunked HTTP body.
fn dechunk(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(end) = body.windows(2).position(|w| w == b"\r\n") {
        let size = std::str::from_utf8(&body[..end])
            .ok()
            .and_then(|line| usize::from_str_radix(line.split(';').next()?.trim(), 16).ok());
        let Some(size) = size.filter(|size| *size > 0 && end + 2 + size <= body.len()) else {
            break;
        };
        out.extend_from_slice(&body[end + 2..end + 2 + size]);
        body = &body[(end + 2 + size + 2).min(body.len())..];
    }
    out
}

/// Collects the outcome of every case.
#[derive(Default)]
struct Report {
    passed: usize,
    failures: Vec<String>,
}

impl Report {
    fn check(&mut self, name: &str, ok: bool, detail: String) {
        println!("{} {name}: {detail}", if ok { "ok  " } else { "FAIL" });
        if ok {
            self.passed += 1;
        } else {
            self.failures.push(format!("{name}: {detail}"));
        }
    }

    /// The request must return speech: HTTP 200 with audio in `format` that
    /// decodes to a plausible length. Returns the audio.
    ///
    /// Speech is sampled, and about one clip in a hundred stops at once or
    /// runs on. That is not what this test is about, so a clip of an
    /// implausible length is asked for once more.
    fn speech(&mut self, server: &Server, name: &str, body: Value) -> Option<Vec<u8>> {
        let format = body["response_format"].as_str().unwrap_or("wav").to_owned();
        // Speech takes 0.05 to 0.1 s per character. The bound is loose: it
        // catches silence and runaway audio, not a slow reading.
        let characters = body["input"].as_str().unwrap_or_default().chars().count();
        let speed = body["speed"].as_f64().unwrap_or(1.0) as f32;
        let longest = (10.0 + 0.25 * characters as f32) / speed.min(1.0);
        let content_type = match format.as_str() {
            "pcm" => "audio/pcm",
            "mp3" => "audio/mpeg",
            "flac" => "audio/flac",
            "ogg" | "opus" => "audio/ogg",
            _ => "audio/wav",
        };
        for attempt in 1..=2 {
            let response = server.speech(&body);
            if response.status != 200 {
                let detail = format!("HTTP {} {}", response.status, response.message());
                self.check(name, false, detail);
                return None;
            }
            let seconds = match format.as_str() {
                "pcm" if response.body.len().is_multiple_of(2) => {
                    Ok(response.body.len() as f32 / 2.0 / 24_000.0)
                }
                "pcm" => Err("an odd number of bytes".to_owned()),
                _ => decode_audio(&response.body)
                    .map(|(samples, rate)| samples.len() as f32 / rate as f32)
                    .map_err(|e| e.to_string()),
            };
            let plausible = seconds.as_ref().is_ok_and(|s| (0.5..longest).contains(s));
            if seconds.is_ok() && !plausible && attempt == 1 {
                println!(
                    "     {name}: {:.2} s, asking again",
                    seconds.unwrap_or_default()
                );
                continue;
            }
            let ok = response.content_type.starts_with(content_type) && plausible;
            let detail = match &seconds {
                Ok(seconds) => format!("{} {seconds:.2} s", response.content_type),
                Err(e) => format!("{} that does not decode: {e}", response.content_type),
            };
            self.check(name, ok, detail);
            return ok.then_some(response.body);
        }
        None
    }

    /// The request must be refused with `status` and a JSON error whose
    /// message contains `part`.
    fn refused(&mut self, server: &Server, name: &str, body: Value, status: u16, part: &str) {
        let response = server.speech(&body);
        let message = response.message();
        let ok = response.status == status && message.contains(part);
        self.check(name, ok, format!("HTTP {} {message}", response.status));
    }
}

fn with(mut body: Value, extra: Value) -> Value {
    for (key, value) in extra.as_object().expect("an object") {
        body[key] = value.clone();
    }
    body
}

/// A WAV file of `seconds` of a 220 Hz tone, at `rate`.
fn tone(seconds: f32, rate: u32) -> Vec<u8> {
    let samples: Vec<f32> = (0..(seconds * rate as f32) as usize)
        .map(|i| 0.3 * (i as f32 * 220.0 * std::f32::consts::TAU / rate as f32).sin())
        .collect();
    write_wav_bytes(&samples, rate).expect("a WAV file")
}

#[test]
#[ignore = "requires model weights; see the top of this file"]
fn openai_requests_and_reference_audio_end_to_end() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let in_repo = |path: String| {
        let path = PathBuf::from(path);
        if path.is_absolute() {
            path
        } else {
            root.join(path)
        }
    };
    let model = in_repo(
        std::env::var("QWEN3_TTS_E2E_MODEL")
            .unwrap_or_else(|_| "models/Qwen3-TTS-12Hz-1.7B-Base".into()),
    );
    assert!(model.is_dir(), "no model at {}", model.display());
    let voices = in_repo(std::env::var("QWEN3_TTS_E2E_VOICES").unwrap_or_else(|_| "voices".into()));
    let kind = Qwen3TTSConfig::from_file(&model.join("config.json"))
        .expect("the model's config.json")
        .get_tts_model_type();
    // A Base model has a speaker encoder, so it can clone from the recording
    // alone. A CustomVoice model needs the transcript.
    let base = kind == TTSModelType::Base;
    println!("Model: {} ({kind:?})", model.display());

    let server = Server::start(&model, Some(&voices));
    let mut report = Report::default();
    let plain = json!({"model": "tts-1", "input": TEXT, "voice": "alloy"});

    // ---- The server's own endpoints ----
    let health = server.get("/health");
    report.check(
        "GET /health",
        health.status == 200,
        format!("HTTP {}", health.status),
    );
    let models = server.get("/v1/models");
    let listed = serde_json::from_slice::<Value>(&models.body).unwrap_or_default();
    report.check(
        "GET /v1/models",
        models.status == 200 && listed["data"].as_array().is_some_and(|d| !d.is_empty()),
        format!("HTTP {}", models.status),
    );
    let voice_list = server.get("/v1/voices");
    let listed = serde_json::from_slice::<Value>(&voice_list.body).unwrap_or_default();
    // Each voice with the language it speaks, where the server names one.
    let names: Vec<(String, String)> = listed["data"]
        .as_array()
        .map(|voices| {
            voices
                .iter()
                .filter_map(|v| {
                    let language = v["language"].as_str().unwrap_or_default();
                    Some((v["id"].as_str()?.to_owned(), language.to_owned()))
                })
                .collect()
        })
        .unwrap_or_default();
    report.check(
        "GET /v1/voices",
        voice_list.status == 200 && !names.is_empty(),
        format!(
            "HTTP {} {}",
            voice_list.status,
            names
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        ),
    );

    // ---- Plain OpenAI requests: no reference audio ----
    report.speech(&server, "openai: model, input, voice", plain.clone());
    report.speech(&server, "openai: input only", json!({"input": TEXT}));
    report.speech(
        &server,
        "openai: every field of the speech API",
        json!({
            "model": "gpt-4o-mini-tts", "input": TEXT, "voice": "coral",
            "instructions": "Speak in a cheerful and positive tone.",
            "response_format": "mp3", "speed": 1.0, "stream_format": "audio"
        }),
    );
    report.speech(
        &server,
        "openai: voice as an object",
        with(plain.clone(), json!({"voice": {"id": "alloy"}})),
    );
    for voice in OPENAI_VOICES {
        report.speech(
            &server,
            &format!("openai: voice {voice}"),
            json!({"model": "tts-1", "input": SHORT, "voice": voice}),
        );
    }
    for format in ["mp3", "opus", "flac", "wav", "pcm", "ogg"] {
        report.speech(
            &server,
            &format!("openai: response_format {format}"),
            with(plain.clone(), json!({"response_format": format})),
        );
    }
    for speed in [0.5, 2.0] {
        report.speech(
            &server,
            &format!("openai: speed {speed}"),
            with(plain.clone(), json!({"speed": speed})),
        );
    }
    for (name, language) in &names {
        // A voice with a language of its own is asked for that language.
        let input = match language.as_str() {
            "yue" => "大家早晨，歡迎光臨。",
            "zh-TW" => "大家早安，歡迎光臨。",
            _ => SHORT,
        };
        report.speech(
            &server,
            &format!("voice of this server: {name}"),
            json!({"input": input, "voice": name}),
        );
    }
    report.speech(
        &server,
        "language given",
        json!({"input": "会议改到星期四下午三点。", "voice": "alloy", "language": "zh"}),
    );
    report.speech(
        &server,
        "long input in several chunks",
        with(
            plain.clone(),
            json!({"input": format!("{TEXT} ").repeat(12)}),
        ),
    );
    let stream = server.speech(&with(
        plain.clone(),
        json!({"stream": true, "response_format": "pcm"}),
    ));
    let events = String::from_utf8_lossy(&stream.body);
    report.check(
        "stream: server-sent events",
        stream.status == 200
            && stream.content_type.starts_with("text/event-stream")
            && events.contains("speech.audio.delta")
            && events.contains("speech.audio.done"),
        format!(
            "HTTP {} {} bytes of events",
            stream.status,
            stream.body.len()
        ),
    );

    for (name, extra, part) in [
        ("unknown voice", json!({"voice": "nobody"}), "Unknown voice"),
        (
            "unknown language",
            json!({"language": "klingon"}),
            "language",
        ),
        ("empty input", json!({"input": ""}), "empty"),
        ("input too long", json!({"input": "a".repeat(4097)}), "4096"),
        (
            "unknown response_format",
            json!({"response_format": "aiff"}),
            "response_format",
        ),
        ("speed out of range", json!({"speed": 9}), "Speed"),
        ("stream without pcm", json!({"stream": true}), "pcm"),
    ] {
        report.refused(
            &server,
            &format!("refused: {name}"),
            with(plain.clone(), extra),
            400,
            part,
        );
    }
    let malformed = server
        .try_request("POST", "/v1/audio/speech", Some(b"{\"input\": "))
        .expect("a response");
    report.check(
        "refused: malformed JSON",
        (400..500).contains(&malformed.status),
        format!("HTTP {}", malformed.status),
    );

    // ---- Reference audio in the request ----
    // The recordings: speech this server makes, in four formats, and two
    // files of the repository in formats the server does not produce.
    let said = json!({"input": REFERENCE_TEXT, "voice": "alloy"});
    let mut recordings: Vec<(&str, String, String)> = Vec::new();
    for format in ["wav", "mp3", "flac", "opus"] {
        let body = with(said.clone(), json!({"response_format": format}));
        if let Some(audio) = report.speech(&server, &format!("recording: {format}"), body) {
            recordings.push((format, BASE64.encode(audio), REFERENCE_TEXT.to_owned()));
        }
    }
    let serena = std::fs::read_to_string(root.join("voices/serena.en.txt"))
        .expect("voices/serena.en.txt")
        .trim()
        .to_owned();
    for format in ["m4a", "webm"] {
        let file = root.join(format!("tests/data/reference.{format}"));
        let audio = std::fs::read(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        recordings.push((format, BASE64.encode(audio), serena.clone()));
    }
    let say = json!({"input": TEXT});
    for (format, audio, text) in &recordings {
        report.speech(
            &server,
            &format!("reference: ref_audio as {format}, ref_text"),
            with(say.clone(), json!({"ref_audio": audio, "ref_text": text})),
        );
    }
    let Some((_, wav, _)) = recordings.iter().find(|(format, ..)| *format == "wav") else {
        panic!("no WAV recording to continue with: {:?}", report.failures);
    };
    let (_, mp3, _) = recordings
        .iter()
        .find(|(format, ..)| *format == "mp3")
        .unwrap_or(&recordings[0]);
    let reference = json!({"ref_audio": wav, "ref_text": REFERENCE_TEXT});
    let cloned = with(say.clone(), reference.clone());

    report.speech(
        &server,
        "reference: with the OpenAI fields",
        with(plain.clone(), reference.clone()),
    );
    report.speech(
        &server,
        "reference: the same recording again",
        cloned.clone(),
    );
    report.speech(
        &server,
        "reference: data URL",
        with(
            say.clone(),
            json!({"ref_audio": format!("data:audio/mpeg;base64,{mp3}"), "ref_text": REFERENCE_TEXT}),
        ),
    );
    let wrapped: Vec<&str> = wav
        .trim_end_matches('=')
        .as_bytes()
        .chunks(76)
        .map(|line| std::str::from_utf8(line).expect("base64"))
        .collect();
    report.speech(
        &server,
        "reference: base64 in lines, without padding",
        with(
            say.clone(),
            json!({"ref_audio": wrapped.join("\n"), "ref_text": REFERENCE_TEXT}),
        ),
    );
    report.speech(
        &server,
        "reference: reference_audio, reference_text",
        with(
            say.clone(),
            json!({"reference_audio": wav, "reference_text": REFERENCE_TEXT}),
        ),
    );
    report.speech(
        &server,
        "reference: audio_sample, audio_sample_text",
        with(
            say.clone(),
            json!({"audio_sample": wav, "audio_sample_text": REFERENCE_TEXT}),
        ),
    );
    report.speech(
        &server,
        "reference: references list",
        with(
            say.clone(),
            json!({"references": [{"audio": wav, "text": REFERENCE_TEXT}]}),
        ),
    );
    report.speech(
        &server,
        "reference: mp3 output",
        with(cloned.clone(), json!({"response_format": "mp3"})),
    );
    report.speech(
        &server,
        "reference: text in another language",
        with(cloned.clone(), json!({"input": "会议改到星期四下午三点。"})),
    );
    report.speech(
        &server,
        "reference: language given",
        with(cloned.clone(), json!({"language": "english"})),
    );
    report.speech(
        &server,
        "reference: long input in several chunks",
        with(
            cloned.clone(),
            json!({"input": format!("{TEXT} ").repeat(12)}),
        ),
    );
    // A recording as phones and browsers make them: 48 kHz stereo. As
    // base64 it is over 2 MB, the body limit of a server left at defaults.
    let (samples, rate) = decode_audio(&BASE64.decode(wav).expect("base64")).expect("a WAV file");
    let wide: Vec<f32> = samples.iter().flat_map(|s| [*s; 4]).collect();
    let large = BASE64.encode(write_wav_bytes(&wide, rate * 4).expect("a WAV file"));
    report.speech(
        &server,
        &format!("reference: a {:.1} MB request", large.len() as f32 / 1e6),
        with(
            say.clone(),
            json!({"ref_audio": large, "ref_text": REFERENCE_TEXT}),
        ),
    );
    let stream = server.speech(&with(
        cloned.clone(),
        json!({"stream": true, "response_format": "pcm"}),
    ));
    report.check(
        "reference: stream",
        stream.status == 200 && String::from_utf8_lossy(&stream.body).contains("speech.audio.done"),
        format!(
            "HTTP {} {} bytes of events",
            stream.status,
            stream.body.len()
        ),
    );

    // Without a transcript: the speaker embedding alone, which needs a
    // Base model.
    for (name, extra) in [
        ("no transcript", json!({"ref_audio": wav})),
        (
            "blank transcript",
            json!({"ref_audio": wav, "ref_text": " "}),
        ),
        (
            "x_vector_only_mode",
            json!({"ref_audio": wav, "ref_text": REFERENCE_TEXT, "x_vector_only_mode": true}),
        ),
        (
            "references without text",
            json!({"references": [{"audio": wav}]}),
        ),
    ] {
        let body = with(say.clone(), extra);
        let name = format!("reference: {name}");
        if base {
            report.speech(&server, &name, body);
        } else {
            report.refused(&server, &name, body, 400, "ref_text");
        }
    }

    let not_audio = BASE64.encode("This is text. It is not a recording of anyone's voice.");
    for (name, extra, part) in [
        (
            "a URL",
            json!({"ref_audio": "https://example.com/voice.wav"}),
            "does not fetch URLs",
        ),
        (
            "not audio",
            json!({"ref_audio": not_audio}),
            "Unrecognized audio format",
        ),
        ("not base64", json!({"ref_audio": "!!!"}), "Invalid base64"),
        ("empty", json!({"ref_audio": ""}), "no audio"),
        (
            "half a second",
            json!({"ref_audio": BASE64.encode(tone(0.5, 16_000))}),
            "0.5 s long",
        ),
        (
            "61 seconds",
            json!({"ref_audio": BASE64.encode(tone(61.0, 8_000))}),
            "61.0 s long",
        ),
        (
            "two fields",
            json!({"ref_audio": wav, "audio_sample": wav}),
            "once",
        ),
        (
            "two recordings",
            json!({"references": [{"audio": wav}, {"audio": wav}]}),
            "One reference recording",
        ),
        (
            "with instructions",
            with(reference.clone(), json!({"instructions": "Whisper."})),
            "instructions",
        ),
        (
            "with stream_frames",
            with(
                reference.clone(),
                json!({"stream": true, "response_format": "pcm", "stream_frames": 4}),
            ),
            "stream_frames",
        ),
    ] {
        let body = with(
            with(say.clone(), json!({"ref_text": REFERENCE_TEXT})),
            extra,
        );
        report.refused(
            &server,
            &format!("reference refused: {name}"),
            body,
            400,
            part,
        );
    }
    report.refused(
        &server,
        "reference refused: transcript without a recording",
        with(say.clone(), json!({"ref_text": REFERENCE_TEXT})),
        400,
        "ref_audio",
    );
    // Larger than the server takes (32 MB by default).
    let huge = server
        .try_request("POST", "/v1/audio/speech", Some(&vec![b' '; 33 << 20]))
        .expect("a response");
    report.check(
        "refused: a 33 MB request",
        huge.status == 413,
        format!("HTTP {}", huge.status),
    );

    // ---- The server still answers after all of that ----
    report.speech(&server, "openai: after the errors", plain);
    let health = server.get("/health");
    report.check(
        "GET /health at the end",
        health.status == 200,
        format!("HTTP {}", health.status),
    );

    println!("{} passed, {} failed", report.passed, report.failures.len());
    assert!(
        report.failures.is_empty(),
        "{} of {} cases failed:\n{}",
        report.failures.len(),
        report.passed + report.failures.len(),
        report.failures.join("\n")
    );
}

//! The NPU card's stub worker and the site of the card tests (specs/0094 to specs/0097). The stub
//! is the test binary itself, run again as `stub_card_chat_worker` with `ANET_CARD_CHAT_STUB` set,
//! speaking the card protocol: it loads any model (a bundle named `vision-model` as a
//! vision-language model, one named `speech-model` as a speech-to-text model), records each
//! request it is asked in a file, and answers with fixed pieces.

use super::{Connection, Running};
use anet_npu_card::testing::{
    SPEECH_CONFIGURATION, TEXT_CONFIGURATION, VISION_CONFIGURATION, compiled_model_bytes,
};
use anet_serve::NpuCardConfig;
use anet_serve::worker::protocol::Packet;
pub use anet_test_support::SignedModelSite as Site;
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole};
use anet_worker_channel::transport::inherited_channel;
use anet_worker_protocol::{
    Frame, FromWorker, GeneratedCall, GenerationEnd, LanguageKind, RefusalCode, SpeechSegment,
    ToWorker, WORKER_PACKET_LIMITS, WORKER_PROTOCOL_VERSION,
};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const CGROUP_VARIABLE: &str = "ANET_TEST_NPU_CARD_CGROUP";
pub const WORKER_VARIABLE: &str = "ANET_TEST_NPU_CARD_WORKER";
pub const LANGUAGE_MODEL_VARIABLE: &str = "ANET_TEST_NPU_CARD_LANGUAGE_MODEL";
pub const STUB_VARIABLE: &str = "ANET_CARD_CHAT_STUB";
/// The file the stub appends each `Generate` it is asked to, one JSON line each.
pub const ASKED_VARIABLE: &str = "ANET_CARD_CHAT_ASKED";

pub const CARD_MODEL: &str = "card-model";
/// The stub's model: the worker is capped at twice its size (CCR-1), which must hold the test
/// binary the stub runs in.
pub const STUB_MODEL_BYTES: usize = 96 << 20;
pub const PIECES: [&str; 3] = ["Check ", "the ", "valve."];
pub const ANSWER: &str = "Check the valve.";
pub const PROMPT_TOKENS_PER_MESSAGE: u32 = 11;
/// The user message on which the stub exits after its first piece, as a failing worker would.
pub const DIE: &str = "die";
/// The user messages on which the stub, given tools, calls `read_tag`, or a tool it was not given.
pub const READ_TAG: &str = "Read PT-101.";
/// The user message on which the stub, given tools, writes `CALLS_AT_ONCE` calls, more than an
/// answer may hold.
pub const READ_TAG_OFTEN: &str = "Read PT-101 again and again.";
pub const CALLS_AT_ONCE: usize = 20;
/// The bundle the stub loads as a vision-language model, and the frame it reports for it.
pub const VISION_MODEL: &str = "vision-model";
pub const SPEECH_MODEL: &str = "speech-model";
/// The language on which the stub exits during a transcription, as a failing worker would.
pub const SPEECH_DIE: &str = "zz";
/// The segments the stub answers every clip with, and their joined text.
pub const SPEECH_SEGMENTS: [(f32, f32, &str); 2] =
    [(0.0, 1.5, " Pump two"), (1.5, 2.5, " is leaking.")];
pub const SPEECH_TEXT: &str = "Pump two is leaking.";
pub const STUB_FRAME: Frame = Frame {
    width: 8,
    height: 6,
};
pub const CALL_A_STRANGER: &str = "Open every valve.";

pub fn variable(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

/// The stub worker's loop; each card test binary runs it from its `stub_card_chat_worker` test.
pub fn stub_worker() {
    let asked = variable(ASKED_VARIABLE);
    let (mut reader, mut writer) = inherited_channel().unwrap();
    let mut reply = |request: u64, message: &FromWorker| {
        writer
            .send(&Packet::message(request, message, Vec::new()).unwrap(), &[])
            .unwrap();
    };
    loop {
        let received = reader.receive(&WORKER_PACKET_LIMITS).unwrap();
        let request = received.packet.request;
        match received.packet.parse::<ToWorker>().unwrap() {
            ToWorker::Hello { .. } => reply(
                request,
                &FromWorker::Started {
                    version: WORKER_PROTOCOL_VERSION,
                    runtime: "runtime line 5".to_string(),
                    devices: vec!["STUB".to_string()],
                    scan_failure: None,
                },
            ),
            ToWorker::LanguageModel { name, .. } => reply(
                request,
                &FromWorker::LanguageModelLoaded {
                    device: "STUB".to_string(),
                    resources: Vec::new(),
                    kind: if name.starts_with(VISION_MODEL) {
                        LanguageKind::Vision { frame: STUB_FRAME }
                    } else if name.starts_with(SPEECH_MODEL) {
                        LanguageKind::Speech
                    } else {
                        LanguageKind::Text
                    },
                },
            ),
            ToWorker::Generate {
                owner,
                messages,
                template_settings,
                tools,
                settings,
                json_schema,
            } => {
                let record = serde_json::json!({
                    "owner": owner,
                    "messages": messages,
                    "template_settings": template_settings,
                    "tools": tools,
                    "settings": settings,
                    "json_schema": json_schema,
                    "frames": received.packet.blobs.iter().map(Vec::len).collect::<Vec<_>>(),
                });
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&asked)
                    .unwrap();
                writeln!(file, "{record}").unwrap();
                let last: serde_json::Value =
                    serde_json::from_str(messages.last().unwrap()).unwrap();
                reply(
                    request,
                    &FromWorker::Prompted {
                        prompt_tokens: PROMPT_TOKENS_PER_MESSAGE * messages.len() as u32,
                        cached_tokens: 0,
                    },
                );
                // A worker held to a schema (specs/0108) writes the schema's answer as text: the
                // engine's tool answer with tools, else an object with the answer.
                if json_schema.is_some() {
                    let text = match last["content"].as_str() {
                        Some(READ_TAG) if !tools.is_empty() => serde_json::json!({
                            "tool_calls": [{ "name": "read_tag", "arguments": { "tag": "PT-101" } }]
                        }),
                        Some(_) if !tools.is_empty() => serde_json::json!({ "response": ANSWER }),
                        _ => serde_json::json!({ "answer": ANSWER }),
                    }
                    .to_string();
                    reply(request, &FromWorker::Piece { text });
                    reply(
                        request,
                        &FromWorker::Generated {
                            end: GenerationEnd::Finished,
                            pieces: 1,
                            tool_calls: Vec::new(),
                        },
                    );
                    continue;
                }
                // A model that calls a tool writes no content the chat library lets through.
                let calls = |name: &str, count: usize| {
                    let call = GeneratedCall {
                        name: name.to_string(),
                        arguments: r#"{"tag":"PT-101"}"#.to_string(),
                    };
                    vec![call; count]
                };
                let tool_calls = match last["content"].as_str() {
                    Some(READ_TAG) if !tools.is_empty() => calls("read_tag", 1),
                    Some(READ_TAG_OFTEN) if !tools.is_empty() => calls("read_tag", CALLS_AT_ONCE),
                    Some(CALL_A_STRANGER) if !tools.is_empty() => calls("open_every_valve", 1),
                    _ => Vec::new(),
                };
                if !tool_calls.is_empty() {
                    reply(
                        request,
                        &FromWorker::Generated {
                            end: GenerationEnd::Finished,
                            pieces: 9,
                            tool_calls,
                        },
                    );
                    continue;
                }
                for (index, piece) in PIECES.iter().enumerate() {
                    if index == 1 && last["content"] == DIE {
                        std::process::exit(3);
                    }
                    reply(
                        request,
                        &FromWorker::Piece {
                            text: piece.to_string(),
                        },
                    );
                }
                reply(
                    request,
                    &FromWorker::Generated {
                        end: GenerationEnd::Finished,
                        pieces: PIECES.len() as u32,
                        tool_calls: Vec::new(),
                    },
                );
            }
            ToWorker::Transcribe { task, language } => {
                let record = serde_json::json!({
                    "transcribe": task,
                    "language": language,
                    "samples": received.packet.blobs.iter().map(|clip| clip.len() / 4).collect::<Vec<_>>(),
                });
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&asked)
                    .unwrap();
                writeln!(file, "{record}").unwrap();
                if language.as_deref() == Some(SPEECH_DIE) {
                    std::process::exit(3);
                }
                reply(
                    request,
                    &FromWorker::Transcribed {
                        segments: SPEECH_SEGMENTS
                            .iter()
                            .map(|(start_seconds, end_seconds, text)| SpeechSegment {
                                start_seconds: *start_seconds,
                                end_seconds: *end_seconds,
                                text: text.to_string(),
                            })
                            .collect(),
                    },
                );
            }
            ToWorker::Count {
                messages,
                template_settings,
                tools,
            } => {
                let record = serde_json::json!({
                    "count": messages,
                    "template_settings": template_settings,
                    "tools": tools,
                });
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&asked)
                    .unwrap();
                writeln!(file, "{record}").unwrap();
                reply(
                    request,
                    &FromWorker::Counted {
                        prompt_tokens: PROMPT_TOKENS_PER_MESSAGE * messages.len() as u32,
                    },
                );
            }
            // A language worker's load (specs/0100, specs/0107): the stub lists the CPU and an
            // NPU, as a machine without an Intel GPU does.
            ToWorker::LanguageModelFiles {
                entry,
                device,
                threads,
                context_tokens,
                files,
            } => {
                let record = serde_json::json!({
                    "entry": entry,
                    "device": device,
                    "threads": threads,
                    "context_tokens": context_tokens,
                    "files": files.iter().map(|file| file.name.clone()).collect::<Vec<_>>(),
                    "descriptors": received.descriptors.len(),
                });
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&asked)
                    .unwrap();
                writeln!(file, "{record}").unwrap();
                let answer = if device == "CPU" || device == "NPU" {
                    FromWorker::LanguageModelLoaded {
                        device,
                        resources: Vec::new(),
                        kind: LanguageKind::Text,
                    }
                } else {
                    FromWorker::Refused {
                        code: RefusalCode::NoDevice,
                        message: format!(
                            "no device {device} is present; the runtime lists CPU, NPU"
                        ),
                    }
                };
                reply(request, &answer);
            }
            ToWorker::Model { .. } | ToWorker::Infer { .. } => {
                panic!("the stub runs language models only")
            }
            ToWorker::Shutdown => std::process::exit(0),
        }
    }
}

/// The worker's environment is cleared, so the script names the file of what it was asked.
pub fn stub_executable(directory: &Path, asked: &Path) -> PathBuf {
    let executable = directory.join("anet-npu-card");
    std::fs::write(
        &executable,
        format!(
            "#!/bin/sh\n{STUB_VARIABLE}=1 {ASKED_VARIABLE}={} exec {} --exact stub_card_chat_worker --nocapture --test-threads 1\n",
            asked.display(),
            std::env::current_exe().unwrap().display()
        ),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o755)).unwrap();
    executable
}

pub fn asked(path: &Path) -> Vec<serde_json::Value> {
    match std::fs::read_to_string(path) {
        Ok(text) => text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => panic!("{}: {error}", path.display()),
    }
}

// ---------------------------------------------------------------- the site

/// Imports `bytes` as a signed language-model bundle whose entry is `entry`.
pub fn import_language_model(site: &Site, entry: &str, version: u64, bytes: &[u8]) {
    let source = super::site_directory(site, &format!("source-{version}"));
    std::fs::write(source.join(entry), bytes).unwrap();
    import_source(site, &source, entry, version);
}

pub fn import_source(site: &Site, source: &Path, entry: &str, version: u64) {
    super::import_bundle(
        site,
        source,
        &BundleSpec {
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version,
            base_bundle: None,
            entry: entry.to_string(),
        },
    );
}

pub fn card_site() -> Site {
    let site = Site::prepare(|_| {});
    import_language_model(
        &site,
        &format!("{CARD_MODEL}.hef"),
        2,
        &compiled_model_bytes(TEXT_CONFIGURATION, STUB_MODEL_BYTES, 0x5a),
    );
    site
}

pub async fn start(site: &Site, executable: Option<PathBuf>) -> Running {
    let mut config = super::config(site, 16 << 30);
    config.npu_card = executable.map(|executable| NpuCardConfig {
        executable,
        cgroup_directory: variable(CGROUP_VARIABLE),
    });
    Running::start(config).await
}

/// The service with the Intel worker `executable` (specs/0100) on the site's device.
pub async fn start_intel(site: &Site, executable: Option<PathBuf>) -> Running {
    let mut config = super::config(site, 16 << 30);
    config.lm_worker = executable.map(|executable| anet_serve::LmWorkerConfig {
        executable,
        cgroup_directory: variable(CGROUP_VARIABLE),
    });
    Running::start(config).await
}

/// The service with the AMD NPU worker `executable` (specs/0107).
pub async fn start_npu_lm(site: &Site, executable: Option<PathBuf>) -> Running {
    let mut config = super::config(site, 16 << 30);
    config.npu_lm_worker = executable.map(|executable| anet_serve::LmWorkerConfig {
        executable,
        cgroup_directory: variable(CGROUP_VARIABLE),
    });
    Running::start(config).await
}

/// The name of the AMD NPU test model: weights the size of the IR test model's, the same
/// configuration, its tokenizer, catalog entry and a kernel.
pub const NPU_LM_MODEL: &str = "npu-lm-model";

/// A site with a language model in the AMD NPU format signed as an explanation model.
pub fn npu_lm_site() -> Site {
    let site = Site::prepare(|_| {});
    let source = super::site_directory(&site, "source-npu-lm");
    for (name, bytes) in [
        (
            format!("{NPU_LM_MODEL}.q4nx"),
            vec![0x22; INTEL_WEIGHTS_BYTES],
        ),
        (
            "config.json".to_string(),
            INTEL_CONFIGURATION.as_bytes().to_vec(),
        ),
        ("tokenizer.json".to_string(), b"{}".to_vec()),
        (
            "model_info.json".to_string(),
            br#"{"details":{"family":"qwen3"}}"#.to_vec(),
        ),
        ("layer.xclbin".to_string(), vec![3; 16]),
    ] {
        std::fs::write(source.join(name), bytes).unwrap();
    }
    import_source(&site, &source, &format!("{NPU_LM_MODEL}.q4nx"), 2);
    site
}

/// The name of the IR test model, and its weights' size: the worker's cgroup is capped at twice
/// the weights plus the cache, which the stub (this test binary) must fit in.
pub const INTEL_MODEL: &str = "intel-model";
pub const INTEL_WEIGHTS_BYTES: usize = 64 << 20;
pub const INTEL_CONFIGURATION: &str = r#"{"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}"#;

/// The files of a language model in OpenVINO IR as `anet-convert-lm` writes them.
pub fn intel_files() -> Vec<(String, Vec<u8>)> {
    vec![
        (
            format!("{INTEL_MODEL}.xml"),
            b"<net name=\"stub\"/>".to_vec(),
        ),
        (
            format!("{INTEL_MODEL}.bin"),
            vec![0x11; INTEL_WEIGHTS_BYTES],
        ),
        ("openvino_tokenizer.xml".to_string(), b"<net/>".to_vec()),
        ("openvino_tokenizer.bin".to_string(), vec![1; 16]),
        ("openvino_detokenizer.xml".to_string(), b"<net/>".to_vec()),
        ("openvino_detokenizer.bin".to_string(), vec![2; 16]),
        (
            "config.json".to_string(),
            INTEL_CONFIGURATION.as_bytes().to_vec(),
        ),
        (
            "generation_config.json".to_string(),
            br#"{"eos_token_id": [7, 8]}"#.to_vec(),
        ),
    ]
}

/// A site with an IR language model signed as an explanation model, on `device`.
pub fn intel_site(device: anet_trust::ServeDevice) -> Site {
    let site = Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.device = device;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let source = super::site_directory(&site, "source-intel");
    for (name, bytes) in intel_files() {
        std::fs::write(source.join(name), bytes).unwrap();
    }
    import_source(&site, &source, &format!("{INTEL_MODEL}.xml"), 2);
    site
}

pub fn error_message(body: &serde_json::Value) -> String {
    body["error"]["message"]
        .as_str()
        .unwrap_or_else(|| panic!("an error was expected: {body}"))
        .to_string()
}

pub fn chat_body(content: &str) -> serde_json::Value {
    serde_json::json!({
        "model": CARD_MODEL,
        "messages": [{ "role": "user", "content": content }],
        "max_tokens": 16,
        "temperature": 0,
    })
}

pub fn messages_body(content: &str) -> serde_json::Value {
    serde_json::json!({
        "model": CARD_MODEL,
        "messages": [{ "role": "user", "content": content }],
        "max_tokens": 16,
        "temperature": 0,
    })
}

pub fn responses_body(content: &str) -> serde_json::Value {
    serde_json::json!({
        "model": CARD_MODEL,
        "input": content,
        "max_output_tokens": 16,
        "temperature": 0,
    })
}

pub async fn streamed(
    connection: &mut Connection,
    path: &str,
    mut body: serde_json::Value,
) -> String {
    body["stream"] = serde_json::Value::Bool(true);
    let (status, content_type, bytes) = connection.raw("POST", path, Some(body)).await;
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(status, 200, "{text}");
    assert!(
        content_type.starts_with("text/event-stream"),
        "{content_type}"
    );
    text
}

pub fn read_tag_tool() -> serde_json::Value {
    serde_json::json!([{
        "type": "function",
        "function": {
            "name": "read_tag",
            "description": "The current value of a plant tag",
            "parameters": {
                "type": "object",
                "properties": { "tag": { "type": "string" } },
                "required": ["tag"]
            }
        }
    }])
}

pub fn png_data_url(side: u32) -> String {
    use base64::Engine as _;
    let rgb: Vec<u8> = (0..side * side)
        .flat_map(|index| [(index % 256) as u8, 40, 200])
        .collect();
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, side, side);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&rgb).unwrap();
    }
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

/// A tenth of a second of 16 kHz mono 16-bit silence as a WAV file, in base64.
pub fn silent_wav_base64() -> String {
    use base64::Engine as _;
    let samples: u32 = 1600;
    let data_bytes = samples * 2;
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16_000u32.to_le_bytes());
    wav.extend_from_slice(&32_000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    wav.resize(wav.len() + data_bytes as usize, 0);
    base64::engine::general_purpose::STANDARD.encode(wav)
}

pub fn vision_site() -> Site {
    let site = card_site();
    import_language_model(
        &site,
        &format!("{VISION_MODEL}.hef"),
        3,
        &compiled_model_bytes(VISION_CONFIGURATION, STUB_MODEL_BYTES, 0x3c),
    );
    site
}

/// A site with the card text model and a speech-to-text model signed with the role
/// `transcription` (specs/0097).
pub fn speech_site() -> Site {
    let site = card_site();
    let source = super::site_directory(&site, "source-speech");
    let entry = format!("{SPEECH_MODEL}.hef");
    std::fs::write(
        source.join(&entry),
        compiled_model_bytes(SPEECH_CONFIGURATION, STUB_MODEL_BYTES, 0x2a),
    )
    .unwrap();
    super::import_bundle(
        &site,
        &source,
        &BundleSpec {
            role: ModelRole::transcription(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry,
        },
    );
    site
}

/// A WAV clip of `seconds` of a 440 Hz tone, mono 16-bit at `rate` Hz.
pub fn tone_wav(seconds: f32, rate: u32) -> Vec<u8> {
    let samples = (seconds * rate as f32) as u32;
    let data_bytes = samples * 2;
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for index in 0..samples {
        let phase = index as f32 * 440.0 * std::f32::consts::TAU / rate as f32;
        wav.extend_from_slice(&((phase.sin() * 8000.0) as i16).to_le_bytes());
    }
    wav
}

/// A `multipart/form-data` body of text fields and one WAV file, with its content type.
pub fn audio_form(fields: &[(&str, &str)], wav: Option<&[u8]>) -> (String, Vec<u8>) {
    let boundary = "anet-card-test";
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    if let Some(wav) = wav {
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(wav);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

/// specs/0202, SMP-23 and SMP-24: a model whose site states a penalty and a
/// smallest probability answers on a worker that applies neither, its
/// details and the record of its load name both as not applied, and a
/// request that names one itself is refused with its name.
pub async fn answers_without_the_values_it_cannot_apply(
    site: &Site,
    running: &Running,
    model: &str,
) {
    let mut connection = running.connect().await;
    connection.login("configure-admin").await;
    let (_, mut settings) = connection.request("GET", "/v1/settings", None).await;
    settings["serve"]["sampling_values"] = serde_json::json!({
        model: { "temperature": 0.25, "min_p": 0.1, "repeat_penalty": 1.1 }
    });
    let (status, answer) = connection
        .request("PUT", "/v1/settings", Some(settings))
        .await;
    assert_eq!(status, 200, "{answer}");

    connection.login("engineer").await;
    let body = serde_json::json!({
        "model": model, "max_tokens": 16,
        "messages": [{ "role": "user", "content": "Which valve?" }]
    });
    let (status, answer) = connection
        .request("POST", "/v1/chat/completions", Some(body.clone()))
        .await;
    assert_eq!(status, 200, "{answer}");
    for (name, value) in [
        ("min_p", 0.2),
        ("repeat_penalty", 1.2),
        ("presence_penalty", 0.5),
    ] {
        let mut named = body.clone();
        named[name] = serde_json::json!(value);
        let (status, refused) = connection
            .request("POST", "/v1/chat/completions", Some(named))
            .await;
        assert_eq!(status, 400, "{refused}");
        assert!(error_message(&refused).contains(name), "{refused}");
    }

    let (_, list) = connection.request("GET", "/v1/models", None).await;
    let listed = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|listed| listed["id"] == model)
        .unwrap();
    assert_eq!(
        listed["sampling"]["not_applied_by_its_runtime"],
        serde_json::json!(["min_p", "repeat_penalty"]),
        "{listed}"
    );
    let loads = super::events_named(site, &running.log, "model_loaded");
    let fields = &loads.last().expect("a load")["fields"];
    assert_eq!(fields["sampling_temperature"], "0.25 (site)", "{fields}");
    assert_eq!(
        fields["sampling_not_applied_by_runtime"],
        "min_p, repeat_penalty"
    );
}

//! Language models on the NPU card behind the chat routes (specs/0094). Every test needs
//! `TEST_MODEL` (the signed site's GGUF model, listed beside the card's) and a cgroup directory
//! delegated to the test's account, named by `ANET_TEST_NPU_CARD_CGROUP`, because each card worker
//! is capped in a group of its own. The answers come from this test binary run again as
//! `stub_card_chat_worker`, speaking protocol version 3; the test of the real worker also needs
//! `ANET_TEST_NPU_CARD_WORKER` (the line-5 `anet-npu-card`) and
//! `ANET_TEST_NPU_CARD_LANGUAGE_MODEL`, and the machine has no card.
#![cfg(target_os = "linux")]

mod common;

use anet_npu_card::protocol::{
    CARD_PACKET_LIMITS, CARD_PROTOCOL_VERSION, Frame, FromWorker, GeneratedCall, GenerationEnd,
    ToWorker,
};
use anet_serve::NpuCardConfig;
use anet_serve::worker::protocol::Packet;
use anet_test_support::SignedModelSite as Site;
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole};
use anet_worker_channel::transport::inherited_channel;
use common::{Connection, Running};
use std::io::Write;
use std::path::{Path, PathBuf};

const CGROUP_VARIABLE: &str = "ANET_TEST_NPU_CARD_CGROUP";
const WORKER_VARIABLE: &str = "ANET_TEST_NPU_CARD_WORKER";
const LANGUAGE_MODEL_VARIABLE: &str = "ANET_TEST_NPU_CARD_LANGUAGE_MODEL";
const STUB_VARIABLE: &str = "ANET_CARD_CHAT_STUB";
/// The file the stub appends each `Generate` it is asked to, one JSON line each.
const ASKED_VARIABLE: &str = "ANET_CARD_CHAT_ASKED";

const CARD_MODEL: &str = "card-model";
/// The stub's model: the worker is capped at twice its size (CCR-1), which must hold the test
/// binary the stub runs in.
const STUB_MODEL_BYTES: usize = 96 << 20;
const PIECES: [&str; 3] = ["Check ", "the ", "valve."];
const ANSWER: &str = "Check the valve.";
const PROMPT_TOKENS_PER_MESSAGE: u32 = 11;
/// The user message on which the stub exits after its first piece, as a failing worker would.
const DIE: &str = "die";
/// The user messages on which the stub, given tools, calls `read_tag`, or a tool it was not given.
const READ_TAG: &str = "Read PT-101.";
/// The bundle the stub loads as a vision-language model, and the frame it reports for it.
const VISION_MODEL: &str = "vision-model";
const STUB_FRAME: Frame = Frame {
    width: 8,
    height: 6,
};
const CALL_A_STRANGER: &str = "Open every valve.";

fn variable(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

// ---------------------------------------------------------------- the stub worker

/// The worker side of protocol 3, run when the script of `stub_executable` starts this binary
/// with `ANET_CARD_CHAT_STUB` set; otherwise a test that does nothing.
#[test]
fn stub_card_chat_worker() {
    if std::env::var_os(STUB_VARIABLE).is_none() {
        return;
    }
    let asked = variable(ASKED_VARIABLE);
    let (mut reader, mut writer) = inherited_channel().unwrap();
    let mut reply = |request: u64, message: &FromWorker| {
        writer
            .send(&Packet::message(request, message, Vec::new()).unwrap(), &[])
            .unwrap();
    };
    loop {
        let received = reader.receive(&CARD_PACKET_LIMITS).unwrap();
        let request = received.packet.request;
        match received.packet.parse::<ToWorker>().unwrap() {
            ToWorker::Hello { .. } => reply(
                request,
                &FromWorker::Started {
                    version: CARD_PROTOCOL_VERSION,
                    line: 5,
                    cards: vec!["STUB".to_string()],
                    scan_failure: None,
                },
            ),
            ToWorker::LanguageModel { name, .. } => reply(
                request,
                &FromWorker::LanguageModelLoaded {
                    card: "STUB".to_string(),
                    resources: Vec::new(),
                    frame: name.starts_with(VISION_MODEL).then_some(STUB_FRAME),
                },
            ),
            ToWorker::Generate {
                owner,
                messages,
                template_settings,
                tools,
                settings,
            } => {
                let record = serde_json::json!({
                    "owner": owner,
                    "messages": messages,
                    "template_settings": template_settings,
                    "tools": tools,
                    "settings": settings,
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
                // A model that calls a tool writes no content the chat library lets through.
                let call = |name: &str| {
                    vec![GeneratedCall {
                        name: name.to_string(),
                        arguments: r#"{"tag":"PT-101"}"#.to_string(),
                    }]
                };
                let tool_calls = match last["content"].as_str() {
                    Some(READ_TAG) if !tools.is_empty() => call("read_tag"),
                    Some(CALL_A_STRANGER) if !tools.is_empty() => call("open_every_valve"),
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
            ToWorker::Model { .. } | ToWorker::Infer { .. } => {
                panic!("the stub runs language models only")
            }
            ToWorker::Shutdown => std::process::exit(0),
        }
    }
}

/// The worker's environment is cleared, so the script names the file of what it was asked.
fn stub_executable(directory: &Path, asked: &Path) -> PathBuf {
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

fn asked(path: &Path) -> Vec<serde_json::Value> {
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
fn import_language_model(site: &Site, entry: &str, version: u64, bytes: &[u8]) {
    let source = common::site_directory(site, &format!("source-{version}"));
    std::fs::write(source.join(entry), bytes).unwrap();
    import_source(site, &source, entry, version);
}

fn import_source(site: &Site, source: &Path, entry: &str, version: u64) {
    common::import_bundle(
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

fn card_site() -> Site {
    let site = Site::prepare(|_| {});
    import_language_model(
        &site,
        &format!("{CARD_MODEL}.hef"),
        2,
        &vec![0x5a; STUB_MODEL_BYTES],
    );
    site
}

async fn start(site: &Site, executable: Option<PathBuf>) -> Running {
    let mut config = common::config(site, 16 << 30);
    config.npu_card = executable.map(|executable| NpuCardConfig {
        executable,
        cgroup_directory: variable(CGROUP_VARIABLE),
    });
    Running::start(config).await
}

fn error_message(body: &serde_json::Value) -> String {
    body["error"]["message"]
        .as_str()
        .unwrap_or_else(|| panic!("an error was expected: {body}"))
        .to_string()
}

fn chat_body(content: &str) -> serde_json::Value {
    serde_json::json!({
        "model": CARD_MODEL,
        "messages": [{ "role": "user", "content": content }],
        "max_tokens": 16,
        "temperature": 0,
    })
}

fn messages_body(content: &str) -> serde_json::Value {
    serde_json::json!({
        "model": CARD_MODEL,
        "messages": [{ "role": "user", "content": content }],
        "max_tokens": 16,
        "temperature": 0,
    })
}

fn responses_body(content: &str) -> serde_json::Value {
    serde_json::json!({
        "model": CARD_MODEL,
        "input": content,
        "max_output_tokens": 16,
        "temperature": 0,
    })
}

async fn streamed(connection: &mut Connection, path: &str, mut body: serde_json::Value) -> String {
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

// ---------------------------------------------------------------- the tests

/// CCR-1 and CCR-2: a card model is listed beside the GGUF model with twice its size and no
/// media; a bundle whose GGUF cannot be read leaves the others listed; without
/// `--npu-card-worker` the card model is refused naming it.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn card_models_are_listed_and_refused_without_the_worker() {
    let site = card_site();
    import_language_model(&site, "broken-model.gguf", 3, b"not a GGUF file");
    let running = start(&site, None).await;
    let mut connection = running.connect().await;
    let (status, list) = connection.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{list}");
    let names: Vec<&str> = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| model["id"].as_str().unwrap())
        .collect();
    assert_eq!(names, [CARD_MODEL, anet_test_support::SIGNED_MODEL_NAME]);
    let card = &list["data"][0];
    assert_eq!(card["role"], "explanation");
    assert_eq!(card["version"], 2);
    assert_eq!(card["bytes"], STUB_MODEL_BYTES as u64);
    assert_eq!(card["estimated_bytes"], 2 * STUB_MODEL_BYTES as u64);
    assert_eq!(card["media"], serde_json::json!([]));

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat_body("Which valve?")),
        )
        .await;
    assert_ne!(status, 200, "{body}");
    assert!(error_message(&body).contains("--npu-card-worker"), "{body}");
    running.stop().await;
}

/// CCR-3: whole and streamed answers on the three routes carry the worker's pieces and counts,
/// and the worker is sent the conversation, the owner and the sampling settings.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn the_card_answers_on_every_chat_route() {
    let site = card_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], PROMPT_TOKENS_PER_MESSAGE);
    assert_eq!(body["usage"]["completion_tokens"], PIECES.len());

    let first = &asked(&asked_path)[0];
    assert!(!first["owner"].as_str().unwrap().is_empty(), "{first}");
    let sent: Vec<serde_json::Value> = first["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| serde_json::from_str(message.as_str().unwrap()).unwrap())
        .collect();
    assert_eq!(
        sent,
        [serde_json::json!({ "role": "user", "content": "Which valve?" })]
    );
    assert_eq!(first["settings"]["max_tokens"], 16);
    assert_eq!(first["settings"]["temperature"], 0.0);
    assert_eq!(first["settings"]["seed"], serde_json::Value::Null);

    let text = streamed(
        &mut connection,
        "/v1/chat/completions",
        chat_body("Which valve?"),
    )
    .await;
    let deltas: String = common::sse_chunks(&text)
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(deltas, ANSWER);

    let (status, body) = connection
        .request("POST", "/v1/messages", Some(messages_body("Which valve?")))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["content"][0]["text"], ANSWER);
    assert_eq!(body["usage"]["input_tokens"], PROMPT_TOKENS_PER_MESSAGE);
    assert_eq!(body["usage"]["output_tokens"], PIECES.len());

    let text = streamed(
        &mut connection,
        "/v1/messages",
        messages_body("Which valve?"),
    )
    .await;
    let deltas: String = common::sse_events(&text)
        .iter()
        .filter(|(name, _)| name == "content_block_delta")
        .map(|(_, data)| data["delta"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(deltas, ANSWER);

    let (status, body) = connection
        .request(
            "POST",
            "/v1/responses",
            Some(responses_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["output"][0]["content"][0]["text"], ANSWER);
    assert_eq!(body["usage"]["input_tokens"], PROMPT_TOKENS_PER_MESSAGE);

    let text = streamed(
        &mut connection,
        "/v1/responses",
        responses_body("Which valve?"),
    )
    .await;
    let deltas: String = common::sse_events(&text)
        .iter()
        .filter(|(name, _)| name == "response.output_text.delta")
        .map(|(_, data)| data["delta"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(deltas, ANSWER);

    // One caller: the worker may continue its conversation on the card (CCR-4).
    let all = asked(&asked_path);
    assert_eq!(all.len(), 6);
    assert!(all.iter().all(|record| record["owner"] == first["owner"]));
    running.stop().await;
}

/// CCR-5: a response format and a count are refused naming the card before the worker is asked
/// to generate.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn what_the_card_cannot_do_is_refused_before_the_worker_is_asked() {
    let site = card_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let mut with_format = chat_body("Name the valve.");
    with_format["response_format"] = serde_json::json!({ "type": "json_object" });
    let (status, answer) = connection
        .request("POST", "/v1/chat/completions", Some(with_format))
        .await;
    assert_eq!(status, 400, "{answer}");
    assert!(error_message(&answer).contains("NPU card"), "{answer}");
    let (status, answer) = connection
        .request(
            "POST",
            "/v1/messages/count_tokens",
            Some(serde_json::json!({
                "model": CARD_MODEL,
                "messages": [{ "role": "user", "content": "Which valve?" }],
            })),
        )
        .await;
    assert_eq!(status, 400, "{answer}");
    assert!(error_message(&answer).contains("NPU card"), "{answer}");
    assert!(asked(&asked_path).is_empty());
    running.stop().await;
}

/// CCR-6: a worker that exits during an answer ends it naming the worker, and the next request
/// loads the model again.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn a_worker_that_dies_mid_answer_is_started_again() {
    let site = card_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(chat_body(DIE)))
        .await;
    assert_ne!(status, 200, "{body}");
    assert!(error_message(&body).contains("NPU card worker"), "{body}");

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    assert_eq!(asked(&asked_path).len(), 2);
    running.stop().await;
}

/// CCR-2 with the real line-5 worker: the machine has no card, so the chat route answers 503
/// naming the card's refusal.
#[tokio::test]
#[ignore = "needs TEST_MODEL, ANET_TEST_NPU_CARD_CGROUP, ANET_TEST_NPU_CARD_WORKER and ANET_TEST_NPU_CARD_LANGUAGE_MODEL"]
async fn the_real_worker_without_a_card_is_answered_503() {
    let site = Site::prepare(|_| {});
    let source = common::site_directory(&site, "source-real");
    let entry = format!("{CARD_MODEL}.hef");
    std::fs::hard_link(variable(LANGUAGE_MODEL_VARIABLE), source.join(&entry))
        .expect("the language model is hard-linked; keep it on the same file system as TEST_MODEL");
    import_source(&site, &source, &entry, 2);
    let running = start(&site, Some(variable(WORKER_VARIABLE))).await;
    let mut connection = running.connect().await;
    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "card_refused", "{body}");
    running.stop().await;
}

fn read_tag_tool() -> serde_json::Value {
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

/// specs/0095 CTC-2 and CTC-3: the card's call comes back in each route's shape; the next request
/// carries the call and its result to the worker in the template's shape, with the tools.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn the_card_calls_tools_on_every_route() {
    let site = card_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let mut ask = chat_body(READ_TAG);
    ask["tools"] = read_tag_tool();
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(ask))
        .await;
    assert_eq!(status, 200, "{body}");
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{body}");
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "read_tag");
    let arguments: serde_json::Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments, serde_json::json!({ "tag": "PT-101" }));
    assert_eq!(body["usage"]["completion_tokens"], 9);
    let asked_first = asked(&asked_path).pop().unwrap();
    assert_eq!(
        asked_first["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| serde_json::from_str::<serde_json::Value>(tool.as_str().unwrap()).unwrap())
            .collect::<Vec<_>>(),
        read_tag_tool().as_array().unwrap().clone()
    );

    let mut follow_up = chat_body(READ_TAG);
    follow_up["tools"] = read_tag_tool();
    follow_up["messages"] = serde_json::json!([
        { "role": "user", "content": READ_TAG },
        { "role": "assistant", "content": null, "tool_calls": [call] },
        { "role": "tool", "tool_call_id": call["id"], "content": "4.2 bar" }
    ]);
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(follow_up))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    let sent: Vec<serde_json::Value> = asked(&asked_path).pop().unwrap()["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| serde_json::from_str(message.as_str().unwrap()).unwrap())
        .collect();
    assert_eq!(sent.len(), 3, "{sent:?}");
    assert_eq!(sent[1]["tool_calls"][0]["function"]["name"], "read_tag");
    assert_eq!(
        sent[1]["tool_calls"][0]["function"]["arguments"],
        serde_json::json!({ "tag": "PT-101" })
    );
    assert_eq!(sent[2]["role"], "tool");
    assert_eq!(sent[2]["tool_call_id"], call["id"]);
    assert_eq!(sent[2]["content"], "4.2 bar");

    let mut messages = messages_body(READ_TAG);
    messages["tools"] = serde_json::json!([{
        "name": "read_tag",
        "description": "The current value of a plant tag",
        "input_schema": read_tag_tool()[0]["function"]["parameters"]
    }]);
    let (status, body) = connection
        .request("POST", "/v1/messages", Some(messages))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["stop_reason"], "tool_use", "{body}");
    let block = &body["content"][0];
    assert_eq!(block["type"], "tool_use");
    assert_eq!(block["name"], "read_tag");
    assert_eq!(block["input"], serde_json::json!({ "tag": "PT-101" }));

    let mut responses = responses_body(READ_TAG);
    responses["tools"] = serde_json::json!([{
        "type": "function",
        "name": "read_tag",
        "description": "The current value of a plant tag",
        "parameters": read_tag_tool()[0]["function"]["parameters"]
    }]);
    let (status, body) = connection
        .request("POST", "/v1/responses", Some(responses))
        .await;
    assert_eq!(status, 200, "{body}");
    let item = &body["output"][0];
    assert_eq!(item["type"], "function_call", "{body}");
    assert_eq!(item["name"], "read_tag");

    // A call to a tool the request did not give is refused, never passed on (CTC-3).
    let mut stranger = chat_body(CALL_A_STRANGER);
    stranger["tools"] = read_tag_tool();
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(stranger))
        .await;
    assert_ne!(status, 200, "{body}");
    assert!(
        error_message(&body).contains("does not match its schema"),
        "{body}"
    );
    running.stop().await;
}

fn png_data_url(side: u32) -> String {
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
fn silent_wav_base64() -> String {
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

fn vision_site() -> Site {
    let site = card_site();
    import_language_model(
        &site,
        &format!("{VISION_MODEL}.hef"),
        3,
        &vec![0x3c; STUB_MODEL_BYTES],
    );
    site
}

/// specs/0096 CVL-3 and CVL-4: images reach a card vision-language model as frames of the size it
/// reported, each as an image part where it stood, on the three routes; audio and tools to it, and
/// images to a text model, are refused before the worker is asked.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn the_card_vision_model_reads_images_as_frames() {
    let site = vision_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;
    let image = png_data_url(40);
    let frame_bytes = (STUB_FRAME.width * STUB_FRAME.height * 3) as u64;

    let chat = serde_json::json!({
        "model": VISION_MODEL,
        "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "Which gauge reads high?" },
            { "type": "image_url", "image_url": { "url": image } },
            { "type": "image_url", "image_url": { "url": image } }
        ]}],
        "max_tokens": 16,
        "temperature": 0,
    });
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(chat.clone()))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    let asked_first = asked(&asked_path).pop().unwrap();
    assert_eq!(
        asked_first["frames"],
        serde_json::json!([frame_bytes, frame_bytes])
    );
    let sent: serde_json::Value =
        serde_json::from_str(asked_first["messages"][0].as_str().unwrap()).unwrap();
    assert_eq!(
        sent["content"],
        serde_json::json!([
            { "type": "text", "text": "Which gauge reads high?" },
            { "type": "image" },
            { "type": "image" }
        ])
    );

    let text = streamed(&mut connection, "/v1/chat/completions", chat).await;
    let deltas: String = common::sse_chunks(&text)
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(deltas, ANSWER);

    let (status, body) = connection
        .request(
            "POST",
            "/v1/messages",
            Some(serde_json::json!({
                "model": VISION_MODEL,
                "max_tokens": 16,
                "temperature": 0,
                "messages": [{ "role": "user", "content": [
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png",
                      "data": image.trim_start_matches("data:image/png;base64,") } },
                    { "type": "text", "text": "Which gauge reads high?" }
                ]}]
            })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["content"][0]["text"], ANSWER);

    let (status, body) = connection
        .request(
            "POST",
            "/v1/responses",
            Some(serde_json::json!({
                "model": VISION_MODEL,
                "max_output_tokens": 16,
                "temperature": 0,
                "input": [{ "role": "user", "content": [
                    { "type": "input_image", "image_url": image, "detail": "auto" },
                    { "type": "input_text", "text": "Which gauge reads high?" }
                ]}]
            })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["output"][0]["content"][0]["text"], ANSWER);
    assert_eq!(asked(&asked_path).len(), 4);

    let mut with_tools = chat_body("Which gauge reads high?");
    with_tools["model"] = serde_json::json!(VISION_MODEL);
    with_tools["tools"] = read_tag_tool();
    let mut audio = chat_body("What does this pump sound like?");
    audio["model"] = serde_json::json!(VISION_MODEL);
    audio["messages"] = serde_json::json!([{ "role": "user", "content": [
        { "type": "input_audio", "input_audio": { "format": "wav", "data": silent_wav_base64() } }
    ]}]);
    let mut image_to_text = chat_body("Which gauge reads high?");
    image_to_text["messages"] = serde_json::json!([{ "role": "user", "content": [
        { "type": "image_url", "image_url": { "url": image } }
    ]}]);
    for body in [with_tools, audio, image_to_text] {
        let (status, answer) = connection
            .request("POST", "/v1/chat/completions", Some(body))
            .await;
        assert_eq!(status, 400, "{answer}");
        assert!(error_message(&answer).contains("NPU card"), "{answer}");
    }
    assert_eq!(asked(&asked_path).len(), 4);
    running.stop().await;
}

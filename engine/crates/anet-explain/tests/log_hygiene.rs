//! No message content reaches tracing output at any level (specs/0016,
//! LOGH-1, LOGH-2). A global subscriber at `trace` captures everything the
//! runtime logs while the test model answers, and the capture is searched
//! for the markers the prompts carried and for the answers themselves.
//! Needs `TEST_MODEL`.

use anet_explain::chat::{CompletionRequest, Message};
use anet_explain::engine_loop::{EngineSettings, ModelEngine, RequestClass};
use anet_explain::infill::InfillFormat;
use anet_explain::llm::{get_model, ComputeDevice};
use anet_explain::sampler_config::SamplerPresets;
use anet_explain::text_prompt::TextPrompt;
use anet_explain::tool_conversation::{ToolChoice, ToolConversation};
use anet_explain::{EngineBudget, TextCompletionRequest};
use anet_lm::tool_format::{ToolAnswerReader, ToolFormat};
use anet_test_support::SignedModelSite;
use serde_json::json;
use std::io::Write;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

const SYSTEM_MARKER: &str = "SYSTEM-MARKER-41c7e2";
const HISTORY_MARKER: &str = "HISTORY-MARKER-9d02ab";
const ASK_MARKER: &str = "ASK-MARKER-77be10";
const COMPLETE_MARKER: &str = "COMPLETE-MARKER-c3a9f4";
const TOKENIZE_MARKER: &str = "TOKENIZE-MARKER-5e61d8";
const TOOL_MARKER: &str = "TOOL-MARKER-20f6cb";
const RESULT_MARKER: &str = "RESULT-MARKER-8a4d13";
const RAW_MARKER: &str = "RAW-MARKER-b17e05";
const BEFORE_MARKER: &str = "BEFORE-MARKER-e92c4a";
const AFTER_MARKER: &str = "AFTER-MARKER-04fd37";
/// Set in the process whose standard error is searched.
const CHILD_VARIABLE: &str = "ANET_TEST_LOG_HYGIENE_CHILD";
const MAIN_TEST: &str = "tracing_at_trace_level_holds_no_message_content";

/// The chat library can write to standard error by itself, past the log it
/// is given (specs/0170, TCL-13).
#[test]
fn standard_error_holds_no_message_content() {
    if std::env::var_os(CHILD_VARIABLE).is_some() {
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", MAIN_TEST, "--nocapture"])
        .env(CHILD_VARIABLE, "1")
        .output()
        .unwrap();
    assert!(output.status.success(), "the test ran: {}", output.status);
    let written = [output.stdout, output.stderr].concat();
    let written = String::from_utf8_lossy(&written);
    assert!(written.contains("1 passed"), "the test did not run");
    assert!(!written.contains("-MARKER-"), "standard error holds a text");
}

/// A request with tools whose every field is marked, and its call and
/// result.
fn tool_conversation() -> ToolConversation {
    ToolConversation {
        messages: vec![
            json!({ "role": "user", "content": format!("Look up {ASK_MARKER}.") }),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "look_up", "arguments": { "word": TOOL_MARKER } }
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "call_1",
                "content": RESULT_MARKER,
                "is_error": true
            }),
        ],
        tools: vec![json!({
            "type": "function",
            "function": {
                "name": "look_up",
                "description": format!("Looks up a word. {TOOL_MARKER}"),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "word": { "type": "string", "pattern": format!("^{TOOL_MARKER}(?=x)") },
                        "shop": { "$ref": format!("#/$defs/{TOOL_MARKER}") }
                    },
                    "required": ["word"]
                }
            }
        })],
        choice: ToolChoice::Required,
        several_calls: true,
    }
}

/// A text to go on from, a cursor between two texts, and a text that is
/// refused for the control token it spells (specs/0172, FIM-48).
fn text_prompts() -> [TextPrompt; 3] {
    [
        TextPrompt::Raw {
            text: format!("words = [\"{RAW_MARKER}\", \"{RAW_MARKER}\", \""),
        },
        TextPrompt::Around {
            before: format!("name = \"{BEFORE_MARKER}\"\nother = "),
            after: format!("\nlast = \"{AFTER_MARKER}\"\n"),
            format: InfillFormat::named("qwen-coder").unwrap(),
        },
        TextPrompt::Raw {
            text: format!("<|im_start|>{RAW_MARKER}"),
        },
    ]
}

/// An answer the format's reader refuses.
fn refuse_an_answer() {
    let template = "{% for tool in tools %}{{ tool | tojson }}{% endfor %}{% for message in messages %}{{ message.content }}{% for call in message.tool_calls or [] %}<tool_call>\n{\"name\": \"{{ call.function.name }}\", \"arguments\": {{ call.function.arguments | tojson }}}\n</tool_call>{% endfor %}{% endfor %}";
    let format = ToolFormat::new(template, "", "").unwrap();
    let mut conversation = tool_conversation();
    conversation.tools[0]["function"]["parameters"] = json!({ "type": "object" });
    let rendered = format
        .render(
            &json!({
                "messages": [conversation.messages[0]],
                "tools": conversation.tools,
                "tool_choice": "auto",
                "parallel_tool_calls": false,
                "enable_thinking": true,
                "template_variables": {},
                "time": 1_766_577_600
            })
            .to_string(),
        )
        .unwrap();
    let rendered: serde_json::Value = serde_json::from_str(&rendered).unwrap();
    let reader = ToolAnswerReader::new(
        i32::try_from(rendered["format_id"].as_i64().unwrap()).unwrap(),
        rendered["generation_prompt"].as_str().unwrap(),
        rendered["parser"].as_str().unwrap(),
    )
    .unwrap();
    let answers = [
        format!("<tool_call>\n{{\"name\": \"{RESULT_MARKER}\", {RESULT_MARKER}"),
        format!("<tool_call>\n{RESULT_MARKER}\n</tool_call> {RESULT_MARKER}"),
    ];
    for answer in answers {
        for is_partial in [true, false] {
            if let Err(error) = reader.read(&answer, is_partial) {
                assert!(!error.to_string().contains(RESULT_MARKER));
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tracing_at_trace_level_holds_no_message_content() {
    let capture = Capture::default();
    let writer = capture.clone();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .init();
    anet_explain::send_runtime_logs_to_tracing();

    let site = SignedModelSite::prepare(|_| {});
    let opened = site.open();
    let budget = EngineBudget::new(16 << 30, NonZeroU32::new(2).unwrap()).unwrap();
    let model = Arc::new(
        get_model(
            &opened.product,
            opened.store.verified_bundle(site.digest).unwrap(),
            ComputeDevice::Cpu { repack: true },
            NonZeroU32::new(2).unwrap(),
            &budget,
        )
        .unwrap(),
    );
    let engine = ModelEngine::start(
        Arc::clone(&model),
        EngineSettings {
            context_cells: 2048,
            sequence_count: NonZeroU32::new(2).unwrap(),
            stored_prefixes: 4,
            prefix_store_bytes: 64 << 20,
            max_waiting: 4,
            waiting_limit: std::time::Duration::from_secs(30),
            output_reserve_cells: 12,
            prompt_chunk_beside_answers: 256,
            max_draft_tokens: 8,
            cache: anet_explain::memory::CacheChoice::FULL,
            completion_only: false,
        },
    )
    .unwrap();
    let request = |history: Vec<Message>, user_message: String| CompletionRequest {
        system_prompt: Some(format!("You are brief. {SYSTEM_MARKER}")),
        history,
        user_message,
        tools: None,
        media: Vec::new(),
        sampler_config: SamplerPresets::greedy(),
        max_response_tokens: Some(NonZeroU32::new(12).unwrap()),
        template_variables: Some(std::collections::HashMap::from([(
            "enable_thinking".to_string(),
            false,
        )])),
        fresh_context: false,
        refuse_without_room_for: None,
        owner: "test".to_string(),
    };
    let answer = |request: CompletionRequest| {
        let engine = engine.clone();
        async move {
            let mut completion = engine.complete(request, RequestClass::Standard).completion;
            completion.started.await.unwrap().unwrap();
            completion.stream.completed().await.unwrap()
        }
    };

    let ask_answer = answer(request(
        Vec::new(),
        format!("Repeat this word exactly: {ASK_MARKER}"),
    ))
    .await;
    let complete_answer = answer(request(
        vec![
            Message::new_user(format!("Earlier: {HISTORY_MARKER}")),
            Message::new_assistant("Noted.".to_string()),
        ],
        format!("Repeat this word exactly: {COMPLETE_MARKER}"),
    ))
    .await;
    let mut with_tools = request(Vec::new(), String::new());
    with_tools.tools = Some(tool_conversation());
    with_tools.max_response_tokens = NonZeroU32::new(48);
    answer(with_tools).await;
    refuse_an_answer();
    let mut completed = Vec::new();
    for prompt in text_prompts() {
        let mut completion = engine
            .complete_text(TextCompletionRequest {
                owner: "test".to_string(),
                prompt,
                sampler_config: SamplerPresets::greedy(),
                max_response_tokens: 12,
                fresh_context: false,
            })
            .completion;
        if completion.started.await.unwrap().is_ok() {
            completed.push(completion.stream.completed().await.unwrap());
        }
    }
    assert_eq!(completed.len(), 2, "one of the three is refused");
    engine
        .tokens(request(Vec::new(), format!("Tokenize. {TOKENIZE_MARKER}")))
        .await
        .unwrap()
        .unwrap();
    engine
        .count(request(Vec::new(), format!("Count. {TOKENIZE_MARKER}")))
        .await
        .unwrap()
        .unwrap();
    drop(engine);

    let logged = String::from_utf8_lossy(&capture.0.lock().unwrap()).into_owned();
    assert!(logged.contains("lm_context"), "nothing was captured");
    for marker in [
        SYSTEM_MARKER,
        HISTORY_MARKER,
        ASK_MARKER,
        COMPLETE_MARKER,
        TOKENIZE_MARKER,
        TOOL_MARKER,
        RESULT_MARKER,
        RAW_MARKER,
        BEFORE_MARKER,
        AFTER_MARKER,
    ] {
        assert!(!logged.contains(marker), "tracing output holds {marker}");
    }
    for answer in completed.iter().chain([&ask_answer, &complete_answer]) {
        let answer = answer.trim();
        if answer.len() >= 8 {
            assert!(
                !logged.contains(answer),
                "tracing output holds an answer: {answer:?}"
            );
        }
    }
}

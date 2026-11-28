//! No message content reaches tracing output at any level (specs/0016,
//! LOGH-1, LOGH-2). A global subscriber at `trace` captures everything the
//! runtime logs while the test model answers, and the capture is searched
//! for the markers the prompts carried and for the answers themselves.
//! Needs `TEST_MODEL`.

use anet_explain::chat::{CompletionRequest, Message};
use anet_explain::engine_loop::{EngineSettings, ModelEngine, RequestClass};
use anet_explain::llm::{get_model, ComputeDevice};
use anet_explain::sampler_config::SamplerPresets;
use anet_explain::EngineBudget;
use anet_test_support::SignedModelSite;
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tracing_at_trace_level_holds_no_message_content() {
    let capture = Capture::default();
    let writer = capture.clone();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .init();
    anet_explain::send_llamacpp_logs_to_tracing();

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
        },
    )
    .unwrap();
    let request = |history: Vec<Message>, user_message: String| CompletionRequest {
        system_prompt: Some(format!("You are brief. {SYSTEM_MARKER}")),
        history,
        user_message,
        media: Vec::new(),
        sampler_config: SamplerPresets::greedy(),
        max_response_tokens: Some(NonZeroU32::new(12).unwrap()),
        template_variables: Some(std::collections::HashMap::from([(
            "enable_thinking".to_string(),
            false,
        )])),
        fresh_context: false,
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
    assert!(logged.contains("llama_context"), "nothing was captured");
    for marker in [
        SYSTEM_MARKER,
        HISTORY_MARKER,
        ASK_MARKER,
        COMPLETE_MARKER,
        TOKENIZE_MARKER,
    ] {
        assert!(!logged.contains(marker), "tracing output holds {marker}");
    }
    for answer in [ask_answer.trim(), complete_answer.trim()] {
        if answer.len() >= 8 {
            assert!(
                !logged.contains(answer),
                "tracing output holds an answer: {answer:?}"
            );
        }
    }
}

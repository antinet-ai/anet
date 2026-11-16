//! No message content reaches tracing output at any level (specs/0016,
//! LOGH-1, LOGH-2). A global subscriber at `trace` captures everything the
//! runtime logs while the test model answers, and the capture is searched
//! for the markers the prompts carried and for the answers themselves.
//! Needs `TEST_MODEL`.

use anet_explain::chat::{ChatBuilder, CompletionRequest, Message};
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
    let chat = ChatBuilder::new(Arc::clone(&model))
        .with_context_size(2048)
        .with_system_prompt(Some(format!("You are brief. {SYSTEM_MARKER}")))
        .with_template_variable("enable_thinking".to_string(), false)
        .with_sampler(SamplerPresets::greedy())
        .with_max_response_tokens(NonZeroU32::new(12).unwrap())
        .try_build_async()
        .unwrap();

    let mut asked = chat.ask(format!("Repeat this word exactly: {ASK_MARKER}"));
    let ask_answer = asked.completed().await.unwrap();

    let mut completion = chat.complete(CompletionRequest {
        system_prompt: Some(format!("You are brief. {SYSTEM_MARKER}")),
        history: vec![
            Message::new_user(format!("Earlier: {HISTORY_MARKER}")),
            Message::new_assistant("Noted.".to_string()),
        ],
        user_message: format!("Repeat this word exactly: {COMPLETE_MARKER}"),
        media: Vec::new(),
        sampler_config: SamplerPresets::greedy(),
        max_response_tokens: Some(NonZeroU32::new(12).unwrap()),
        template_variables: None,
        fresh_context: false,
        owner: "test".to_string(),
    });
    completion.started.await.unwrap().unwrap();
    let complete_answer = completion.stream.completed().await.unwrap();

    chat.set_system_prompt(Some(format!("Changed. {SYSTEM_MARKER}")))
        .await
        .unwrap();
    chat.reset_chat(Some(format!("Reset. {SYSTEM_MARKER}")))
        .await
        .unwrap();
    chat.set_chat_history(vec![Message::new_user(format!(
        "History. {HISTORY_MARKER}"
    ))])
    .await
    .unwrap();
    chat.tokenize(format!("Tokenize. {TOKENIZE_MARKER}"))
        .await
        .unwrap();
    drop(chat);

    let logged = String::from_utf8_lossy(&capture.0.lock().unwrap()).into_owned();
    assert!(logged.contains("Worker processing"), "nothing was captured");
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

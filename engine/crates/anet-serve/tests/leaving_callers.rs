//! Callers that close their connection, and answers that end at a stop
//! string, on the signed test model, in process and through the worker
//! (specs/0063, SCH-11; specs/0172, FIM-25, FIM-27 and FIM-28). One
//! sequence serves every request, so a request that went on after its
//! caller left would hold the next one up. Needs `TEST_MODEL`.

mod common;

use anet_serve::{ServeConfig, WorkerConfig};
use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use common::Running;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const MEMORY_BYTES: u64 = 16 << 30;
const CHAT: &str = "/v1/chat/completions";
const RESPONSES: &str = "/v1/responses";
const MESSAGES: &str = "/v1/messages";
const LONG_ANSWER: &str = "Write a very long story about a lighthouse keeper and the sea.";
const LONG_ANSWER_TOKENS: u32 = 3000;
/// Ends a test whose request is never answered; no test proves anything by
/// it, since a loaded machine can take minutes for one request.
const HANG_LIMIT: Duration = Duration::from_secs(600);

#[derive(Clone, Copy, Debug)]
enum RunsIn {
    TheService,
    AWorker,
}

const EVERY_ENGINE: [RunsIn; 2] = [RunsIn::TheService, RunsIn::AWorker];

fn site_with_one_sequence() -> Site {
    Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.sequences_per_model = 1;
        settings.serve.max_response_tokens = LONG_ANSWER_TOKENS;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    })
}

fn config(site: &Site, runs_in: RunsIn) -> ServeConfig {
    let mut config = common::config(site, MEMORY_BYTES);
    config.worker = match runs_in {
        RunsIn::TheService => None,
        RunsIn::AWorker => Some(WorkerConfig {
            executable: PathBuf::from(env!("CARGO_BIN_EXE_anet-worker")),
            cgroup_directory: None,
        }),
    };
    config
}

/// The same question in the shape of each route.
fn asking(path: &str, content: &str, max_tokens: u32, stream: bool) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": MODEL_NAME,
        "temperature": 0,
        "stream": stream,
        "chat_template_kwargs": { "enable_thinking": false }
    });
    if path == RESPONSES {
        body["input"] = content.into();
        body["max_output_tokens"] = max_tokens.into();
    } else {
        body["messages"] = serde_json::json!([{ "role": "user", "content": content }]);
        body["max_tokens"] = max_tokens.into();
    }
    if path == MESSAGES {
        body.as_object_mut().unwrap().remove("chat_template_kwargs");
        body["thinking"] = serde_json::json!({ "type": "disabled" });
    }
    body
}

/// Several steps of prompt, which start with `first_words`.
fn long_prompt(first_words: &str) -> String {
    format!(
        "{first_words} {} Which tray holds the letters? Answer in one word.",
        "Tray one holds the letters, tray two holds the parcels and tray three is empty. "
            .repeat(100)
    )
}

/// A caller that sends one request and can close its connection at any
/// moment, which a client library's connection does not promise.
struct LeavingCaller<Stream> {
    stream: Stream,
}

async fn caller_of(
    running: &Running,
    path: &str,
    body: &serde_json::Value,
) -> LeavingCaller<impl tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + use<>> {
    let mut stream = anet_test_support::connect_local(&running.socket_path)
        .await
        .unwrap();
    let body = serde_json::to_vec(body).unwrap();
    let head = format!(
        "POST {path} HTTP/1.1\r\nhost: anet\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(&body).await.unwrap();
    stream.flush().await.unwrap();
    LeavingCaller { stream }
}

impl<Stream: tokio::io::AsyncRead + Unpin> LeavingCaller<Stream> {
    async fn reads_the_start_of_its_answer(&mut self) {
        let mut received = Vec::new();
        while !String::from_utf8_lossy(&received).contains("data:") {
            let count = self.stream.read_buf(&mut received).await.unwrap();
            if count == 0 || !received.starts_with(b"HTTP/1.1 200") {
                let rest = self.stream.read_buf(&mut received);
                // The connection stays open after a refusal.
                let _ = tokio::time::timeout(Duration::from_secs(1), rest).await;
                panic!("{}", String::from_utf8_lossy(&received));
            }
        }
    }

    fn leaves(self) {}
}

/// What a request read: its prompt tokens and how many of them were kept
/// from an earlier one.
struct PromptUse {
    prompt_tokens: u64,
    cached_tokens: u64,
}

async fn asks_and_reads(running: &Running, content: &str) -> PromptUse {
    asks_and_reads_within(HANG_LIMIT, running, content).await
}

async fn asks_and_reads_within(limit: Duration, running: &Running, content: &str) -> PromptUse {
    let body = asking(CHAT, content, 4, false);
    let mut client = running.connect().await;
    let (status, answer) = tokio::time::timeout(limit, client.request("POST", CHAT, Some(body)))
        .await
        .expect("the request before this one goes on although its caller left");
    assert_eq!(status, 200, "{answer}");
    let usage = &answer["usage"];
    PromptUse {
        prompt_tokens: usage["prompt_tokens"].as_u64().unwrap(),
        cached_tokens: usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap(),
    }
}

/// A quarter of the time this machine needs now for an answer of
/// [`LONG_ANSWER_TOKENS`], taken from the rate of a short one.
async fn quarter_of_a_long_answer(running: &Running) -> Duration {
    asks_and_reads(running, "Say yes.").await;
    let body = asking(CHAT, "Write a story about a mill.", 48, false);
    let started = Instant::now();
    let (status, answer) = running
        .connect()
        .await
        .request("POST", CHAT, Some(body))
        .await;
    assert_eq!(status, 200, "{answer}");
    let tokens = answer["usage"]["completion_tokens"].as_u64().unwrap();
    started.elapsed() / u32::try_from(tokens).unwrap() * (LONG_ANSWER_TOKENS / 4)
}

/// How many callers may leave before one does so inside its prompt.
const LEAVING_ATTEMPTS: usize = 8;

/// FIM-25 and FIM-28: the engine stops inside the prompt, and the same
/// prompt starts from what was read. How long a step takes depends on the
/// machine's load, so callers leave sooner or later until one leaves after
/// the first step and before the last. An engine that reads an abandoned
/// prompt to its end never gives such a caller.
#[tokio::test]
async fn a_caller_that_leaves_while_its_prompt_is_read_stops_the_reading() {
    for runs_in in EVERY_ENGINE {
        let site = site_with_one_sequence();
        let running = Running::start(config(&site, runs_in)).await;
        asks_and_reads(&running, "Say yes.").await;
        for stream in [false, true] {
            let mut leaves_after = Duration::from_secs(1);
            let mut kept = Vec::new();
            loop {
                let attempt = kept.len();
                let prompt = long_prompt(&format!("List {attempt}, streamed {stream}."));
                let caller = caller_of(&running, CHAT, &asking(CHAT, &prompt, 4, stream)).await;
                tokio::time::sleep(leaves_after).await;
                caller.leaves();

                let again = asks_and_reads(&running, &prompt).await;

                kept.push((leaves_after, again.cached_tokens));
                if again.cached_tokens <= 64 {
                    leaves_after *= 2;
                } else if again.cached_tokens >= again.prompt_tokens - 1 {
                    leaves_after = leaves_after * 2 / 3;
                } else {
                    break;
                }
                assert!(
                    kept.len() < LEAVING_ATTEMPTS,
                    "{runs_in:?}, streamed {stream}: no caller left inside its prompt of {} \
                     tokens; after each delay these were kept: {kept:?}",
                    again.prompt_tokens
                );
            }
        }
        running.stop().await;
    }
}

/// FIM-25 and FIM-28: on every route, streamed or not, the answer stops
/// and its prompt is kept.
#[tokio::test]
async fn a_caller_that_leaves_while_it_is_answered_stops_the_answer() {
    for runs_in in EVERY_ENGINE {
        let site = site_with_one_sequence();
        let running = Running::start(config(&site, runs_in)).await;
        let limit = quarter_of_a_long_answer(&running).await;
        for (path, stream) in [
            (CHAT, true),
            (CHAT, false),
            (RESPONSES, true),
            (RESPONSES, false),
            (MESSAGES, true),
            (MESSAGES, false),
        ] {
            let prompt = format!("Story for {path}, streamed {stream}. {LONG_ANSWER}");
            let body = asking(path, &prompt, LONG_ANSWER_TOKENS, stream);
            let mut caller = caller_of(&running, path, &body).await;
            if stream {
                caller.reads_the_start_of_its_answer().await;
            } else {
                tokio::time::sleep(Duration::from_millis(1500)).await;
            }
            caller.leaves();

            let again = asks_and_reads_within(limit, &running, &prompt).await;

            // The routes may write the prompt's last few tokens, where the
            // thinking block is closed, in their own way.
            assert!(
                again.cached_tokens + 8 >= again.prompt_tokens,
                "{runs_in:?}, {path}, streamed {stream}: {} of {} prompt tokens were kept",
                again.cached_tokens,
                again.prompt_tokens
            );
        }
        running.stop().await;
    }
}

/// FIM-25: a request that waits is never read once its caller has left.
#[tokio::test]
async fn a_caller_that_leaves_while_it_waits_is_never_read() {
    for runs_in in EVERY_ENGINE {
        let site = site_with_one_sequence();
        let running = Running::start(config(&site, runs_in)).await;
        let running_request = asking(CHAT, LONG_ANSWER, LONG_ANSWER_TOKENS, true);
        let mut answered = caller_of(&running, CHAT, &running_request).await;
        answered.reads_the_start_of_its_answer().await;
        let prompt = long_prompt("The waiting list.");
        let waiting = caller_of(&running, CHAT, &asking(CHAT, &prompt, 4, false)).await;
        tokio::time::sleep(Duration::from_millis(400)).await;

        waiting.leaves();
        tokio::time::sleep(Duration::from_millis(400)).await;
        answered.leaves();

        let again = asks_and_reads(&running, &prompt).await;
        assert!(
            again.cached_tokens < 64,
            "{runs_in:?}: {} prompt tokens of a request that only waited were kept",
            again.cached_tokens
        );
        running.stop().await;
    }
}

/// FIM-27: an answer that ends at a stop string leaves its prompt and
/// answer for the next request, as one the model ended does.
#[tokio::test]
async fn an_answer_that_ends_at_a_stop_string_is_kept() {
    for runs_in in EVERY_ENGINE {
        let site = site_with_one_sequence();
        let running = Running::start(config(&site, runs_in)).await;
        let mut body = asking(CHAT, LONG_ANSWER, 200, false);
        body["stop"] = serde_json::json!(["the"]);
        let (status, answer) = running
            .connect()
            .await
            .request("POST", CHAT, Some(body))
            .await;
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["choices"][0]["finish_reason"], "stop", "{answer}");
        assert!(
            answer["usage"]["completion_tokens"].as_u64().unwrap() < 200,
            "{answer}"
        );

        let again = asks_and_reads(&running, LONG_ANSWER).await;

        assert_eq!(again.cached_tokens, again.prompt_tokens - 1, "{runs_in:?}");
        running.stop().await;
    }
}

/// FIM-28 and PCH-8: a principal that is dropped in the middle of its
/// answer leaves nothing, although the answer ends later.
#[tokio::test]
async fn a_principal_dropped_in_the_middle_of_its_answer_leaves_nothing() {
    for runs_in in EVERY_ENGINE {
        let site = site_with_one_sequence();
        let running = Running::start(config(&site, runs_in)).await;
        let body = asking(CHAT, LONG_ANSWER, LONG_ANSWER_TOKENS, true);
        let mut caller = caller_of(&running, CHAT, &body).await;
        caller.reads_the_start_of_its_answer().await;

        running.engine.forget_owners(&|_| true).unwrap();
        caller.leaves();

        let again = asks_and_reads(&running, LONG_ANSWER).await;
        assert_eq!(again.cached_tokens, 0, "{runs_in:?}");
        running.stop().await;
    }
}

/// The engine parks what it stored once the last request lets go of it,
/// which must come before the model is loaded again.
const PARKING_TIME: Duration = Duration::from_secs(2);

async fn unloads_the_model(running: &Running) {
    let (status, answer) = running
        .connect()
        .await
        .request(
            "POST",
            "/v1/models/unload",
            Some(serde_json::json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 200, "{answer}");
}

/// FIM-28 and PCH-8: a caller that leaves while its model is being
/// unloaded leaves nothing for the model's next load.
#[tokio::test]
async fn a_caller_that_leaves_an_unloading_model_leaves_nothing() {
    for runs_in in EVERY_ENGINE {
        let site = site_with_one_sequence();
        let running = Running::start(config(&site, runs_in)).await;
        let body = asking(CHAT, LONG_ANSWER, LONG_ANSWER_TOKENS, true);
        let mut caller = caller_of(&running, CHAT, &body).await;
        caller.reads_the_start_of_its_answer().await;

        unloads_the_model(&running).await;
        caller.leaves();
        tokio::time::sleep(PARKING_TIME).await;

        let again = asks_and_reads(&running, LONG_ANSWER).await;
        assert_eq!(again.cached_tokens, 0, "{runs_in:?}");
        running.stop().await;
    }
}

/// PCH-8: a principal that is dropped while another request still holds the
/// unloaded model leaves nothing for the model's next load, where one that
/// stays finds its prompt again (specs/0143, PRK-2; a worker parks nothing).
#[tokio::test]
async fn a_principal_dropped_after_the_unload_leaves_nothing() {
    const EARLIER_QUESTION: &str = "Which day comes after Monday? Answer in one word.";
    for (runs_in, is_dropped) in [
        (RunsIn::TheService, false),
        (RunsIn::TheService, true),
        (RunsIn::AWorker, true),
    ] {
        let site = site_with_one_sequence();
        let running = Running::start(config(&site, runs_in)).await;
        asks_and_reads(&running, EARLIER_QUESTION).await;
        let body = asking(CHAT, LONG_ANSWER, LONG_ANSWER_TOKENS, true);
        let mut holder = caller_of(&running, CHAT, &body).await;
        holder.reads_the_start_of_its_answer().await;
        unloads_the_model(&running).await;

        running.engine.forget_owners(&|_| is_dropped).unwrap();
        holder.leaves();
        tokio::time::sleep(PARKING_TIME).await;

        let again = asks_and_reads(&running, EARLIER_QUESTION).await;
        assert_eq!(
            again.cached_tokens > 0,
            !is_dropped,
            "{runs_in:?}, dropped {is_dropped}: {} tokens were kept",
            again.cached_tokens
        );
        running.stop().await;
    }
}

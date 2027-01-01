//! The service over a real Unix socket or named pipe with a stub engine
//! behind the trust layer (specs/0015): peers, logins, bounds, rules,
//! queues and the shape of the answers. The model tests live in `model.rs`.

use anet_explain::chat::{Completion, CompletionStart, TokenStreamAsync};
use anet_explain::llm::WriteOutput;
use anet_explain::sampler_config::SamplerConfig;
use anet_serve::engine::{
    CompletionHandle, CompletionOptions, Conversation, EmbeddingBatch, Engine, LoadedSummary,
    ModelInfo, UnloadReason,
};
use anet_serve::{ServeConfig, ServeError, Service};
use anet_test_support::{AccessFixture, PERSON_PASSWORD, private_directory};
use anet_trust::{
    Binding, BundleKind, ModelRole, SecurityLog, SecurityLogConfig, Session, Sha256Digest,
    SignerKeyPair, SiteKey, TrustAnchor, security_log,
};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MODEL: &str = "assistant";

fn site_key() -> SiteKey {
    SiteKey::from_bytes([7u8; 32])
}

/// The directories of one site, prepared with the test principals, the
/// current account bound to the product program, and whatever `configure`
/// adds, then released so the service can open them.
struct Site {
    store_root: PathBuf,
    access_directory: PathBuf,
    log_directory: PathBuf,
    socket_path: PathBuf,
    vendor_keys: SignerKeyPair,
    /// Last, so it is deleted after what holds its files open: Windows
    /// cannot delete a directory while a file in it is pinned.
    _workspace: anet_test_support::TempWorkspace,
}

impl Site {
    fn prepare(bind_current_account: bool, configure: impl FnOnce(&AccessFixture)) -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let store_root = workspace.path().join("store");
        let access_directory = workspace.path().join("access");
        let log_directory = workspace.path().join("log");
        let socket_directory = workspace.path().join("run");
        for directory in [
            &store_root,
            &access_directory,
            &log_directory,
            &socket_directory,
        ] {
            private_directory(directory);
        }
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let fixture = AccessFixture::create(&access_directory, log, site_key());
        if bind_current_account {
            fixture
                .control
                .set_binding(
                    &fixture.security_admin,
                    Binding {
                        principal: "vendor-product".to_string(),
                        account: anet_test_support::current_peer_account(),
                        executable_sha256: None,
                    },
                )
                .unwrap();
        }
        configure(&fixture);
        drop(fixture);
        let socket_path = anet_test_support::listener_path(&socket_directory, workspace.path());
        Self {
            _workspace: workspace.into(),
            store_root,
            access_directory,
            log_directory,
            socket_path,
            vendor_keys: SignerKeyPair::generate().unwrap(),
        }
    }

    fn config(&self) -> ServeConfig {
        ServeConfig {
            listener_path: self.socket_path.clone(),
            store_root: self.store_root.clone(),
            access_directory: self.access_directory.clone(),
            security_log_directory: self.log_directory.clone(),
            site_key: site_key(),
            vendor_anchors: vec![
                TrustAnchor::new(
                    "vendor",
                    self.vendor_keys.public_keys().unwrap(),
                    [BundleKind::Base, BundleKind::Adapter],
                    anet_trust::RolePatterns::every_role(),
                )
                .unwrap(),
            ],
            records_directory: None,
            worker: None,
            measuring: None,
            network: None,
            local_api: None,
            console: None,
            typed_runner: None,
            npu_card: None,
            lm_worker: None,
            npu_lm_worker: None,
            socket_group: None,
            board_port: None,
            release: None,
            memory_bytes: 1 << 30,
            threads: NonZeroU32::new(1).unwrap(),
            tasks: Vec::new(),
        }
    }

    /// Every record of the log so far.
    fn records(&self, log: &SecurityLog) -> Vec<serde_json::Value> {
        let head = log.head().unwrap();
        let mut exported = Vec::new();
        security_log::export_records(&self.log_directory, 1, head.seq, &mut exported).unwrap();
        exported
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice(line).unwrap())
            .collect()
    }

    fn events_named(&self, log: &SecurityLog, name: &str) -> Vec<serde_json::Value> {
        self.records(log)
            .into_iter()
            .filter(|record| record["event"] == name)
            .collect()
    }
}

/// A running service and the log it writes to.
struct Running {
    log: Arc<SecurityLog>,
    /// The running service's own access control, for a test that changes a
    /// principal or a session underneath it.
    access: Arc<anet_trust::AccessControl>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<Result<(), ServeError>>>,
    socket_path: PathBuf,
}

impl Running {
    async fn start(site: &Site, engine: Arc<dyn Engine>) -> Self {
        let service = Service::open_with(site.config(), move |_| Ok(engine)).unwrap();
        let log = Arc::clone(&service.state().log);
        let access = Arc::clone(&service.state().access);
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(service.run(async move {
            let _ = shutdown_rx.await;
        }));
        for _ in 0..200 {
            if anet_test_support::listener_ready(&site.socket_path) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            anet_test_support::listener_ready(&site.socket_path),
            "the service did not bind its socket"
        );
        Self {
            log,
            access,
            shutdown: Some(shutdown_tx),
            task: Some(task),
            socket_path: site.socket_path.clone(),
        }
    }

    async fn connect(&self) -> Client {
        Client::connect(&self.socket_path).await
    }

    async fn stop(mut self) {
        let _ = self.shutdown.take().unwrap().send(());
        self.task.take().unwrap().await.unwrap().unwrap();
    }
}

/// One HTTP/1.1 connection to the socket, kept open across requests so a
/// test can hold a session on it.
struct Client {
    sender: http1::SendRequest<Full<Bytes>>,
    _connection: tokio::task::JoinHandle<()>,
}

impl Client {
    async fn connect(socket_path: &Path) -> Self {
        Self::over(anet_test_support::connect_local(socket_path).await.unwrap()).await
    }

    async fn over<S>(stream: S) -> Self
    where
        S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Send + Unpin + 'static,
    {
        let (sender, connection) = http1::handshake(TokioIo::new(stream)).await.unwrap();
        let connection = tokio::spawn(async move {
            let _ = connection.await;
        });
        Self {
            sender,
            _connection: connection,
        }
    }

    async fn send(
        &mut self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<serde_json::Value>,
    ) -> (u16, String, Bytes) {
        let bearer = token.map(|token| format!("Bearer {token}"));
        let headers: Vec<(&str, &str)> = bearer
            .iter()
            .map(|value| ("authorization", value.as_str()))
            .collect();
        self.send_with_headers(method, path, &headers, body).await
    }

    async fn send_with_headers(
        &mut self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<serde_json::Value>,
    ) -> (u16, String, Bytes) {
        let response = self.open(method, path, headers, body).await;
        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get("content-type")
            .map(|value| value.to_str().unwrap().to_string())
            .unwrap_or_default();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        (status, content_type, body)
    }

    /// Sends a request and answers with its head, leaving the body to the
    /// caller: a streamed answer is still open then.
    async fn open(
        &mut self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<serde_json::Value>,
    ) -> hyper::Response<hyper::body::Incoming> {
        let mut request = hyper::Request::builder()
            .method(method)
            .uri(path)
            .header("host", "anet");
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        let bytes = match body {
            Some(value) => {
                request = request.header("content-type", "application/json");
                Bytes::from(serde_json::to_vec(&value).unwrap())
            }
            None => Bytes::new(),
        };
        self.sender.ready().await.unwrap();
        self.sender
            .send_request(request.body(Full::new(bytes)).unwrap())
            .await
            .unwrap()
    }

    async fn json(
        &mut self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<serde_json::Value>,
    ) -> (u16, serde_json::Value) {
        let (status, _, bytes) = self.send(method, path, token, body).await;
        let value = if bytes.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::from_slice(&bytes)
                .unwrap_or_else(|_| panic!("not JSON: {}", String::from_utf8_lossy(&bytes)))
        };
        (status, value)
    }

    async fn login(&mut self, name: &str, password: &str) -> String {
        let (status, body) = self
            .json(
                "POST",
                "/v1/login",
                None,
                Some(serde_json::json!({ "name": name, "password": password })),
            )
            .await;
        assert_eq!(status, 200, "{body}");
        body["token"].as_str().unwrap().to_string()
    }
}

fn chat_body(user: &str) -> serde_json::Value {
    serde_json::json!({
        "model": MODEL,
        "messages": [
            { "role": "system", "content": "be brief" },
            { "role": "user", "content": user }
        ],
        "max_tokens": 16
    })
}

/// The engine the tests run against: answers with fixed tokens, records
/// what it was asked, and never touches a model.
struct StubEngine {
    tokens: Vec<&'static str>,
    calls: Mutex<Vec<(Conversation, CompletionOptions)>>,
    loaded: Mutex<bool>,
    loads: Mutex<()>,
    /// Whether the model's engine refuses every request because as many
    /// as may wait already do (specs/0063, SCH-8).
    queue_is_full: bool,
    /// Whether the model has a tool format of its own (specs/0170), whose
    /// calls stand among the tokens as `call:<name>:<arguments>`.
    /// Reasoning stands there as `reasoning:<text>`, and as `late:<text>`
    /// where its tokens were sent before.
    writes_calls: bool,
    ending: StubEnding,
    metrics: Arc<anet_serve::metrics::Metrics>,
    /// A second model that is loaded whenever the first is, by its name and
    /// what the budget holds for it.
    also_loaded: Option<(&'static str, u64)>,
}

fn stub_output(token: &str) -> WriteOutput {
    if let Some(reasoning) = token.strip_prefix("reasoning:") {
        WriteOutput::Reasoning(reasoning.to_string())
    } else if let Some(reasoning) = token.strip_prefix("late:") {
        WriteOutput::HeldReasoning(reasoning.to_string())
    } else {
        WriteOutput::Token(token.to_string())
    }
}

/// How the stub's answers end after their tokens.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StubEnding {
    Done,
    /// A failure with its cause, as the engine sends for an error after
    /// the prompt was read (specs/0077, EFM-1).
    Interrupted,
    /// The channel closes with no end on it (specs/0077, EFM-2).
    ClosedUnfinished,
    /// The answer goes on, a token at a time, until it is stopped or
    /// nobody reads it, as a long answer does.
    Endless,
}

const STUB_FAILURE_CAUSE: &str = "the runtime failed computing the step";
/// What the budget holds for the stub's model once it is loaded.
const STUB_RESERVED_BYTES: u64 = 300 << 20;

impl StubEngine {
    fn new(tokens: Vec<&'static str>) -> Arc<Self> {
        Arc::new(Self {
            tokens,
            calls: Mutex::new(Vec::new()),
            loaded: Mutex::new(false),
            loads: Mutex::new(()),
            queue_is_full: false,
            writes_calls: false,
            ending: StubEnding::Done,
            metrics: Arc::default(),
            also_loaded: None,
        })
    }

    fn with_another_loaded(name: &'static str, reserved_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            tokens: vec!["x"],
            calls: Mutex::new(Vec::new()),
            loaded: Mutex::new(false),
            loads: Mutex::new(()),
            queue_is_full: false,
            writes_calls: false,
            ending: StubEnding::Done,
            metrics: Arc::default(),
            also_loaded: Some((name, reserved_bytes)),
        })
    }

    fn ending_with(tokens: Vec<&'static str>, ending: StubEnding) -> Arc<Self> {
        Arc::new(Self {
            tokens,
            calls: Mutex::new(Vec::new()),
            loaded: Mutex::new(false),
            loads: Mutex::new(()),
            queue_is_full: false,
            writes_calls: false,
            ending,
            metrics: Arc::default(),
            also_loaded: None,
        })
    }

    fn writing_calls(tokens: Vec<&'static str>, ending: StubEnding) -> Arc<Self> {
        Arc::new(Self {
            tokens,
            calls: Mutex::new(Vec::new()),
            loaded: Mutex::new(false),
            loads: Mutex::new(()),
            queue_is_full: false,
            writes_calls: true,
            ending,
            metrics: Arc::default(),
            also_loaded: None,
        })
    }

    fn with_a_full_queue() -> Arc<Self> {
        Arc::new(Self {
            tokens: Vec::new(),
            calls: Mutex::new(Vec::new()),
            loaded: Mutex::new(false),
            loads: Mutex::new(()),
            queue_is_full: true,
            writes_calls: false,
            ending: StubEnding::Done,
            metrics: Arc::default(),
            also_loaded: None,
        })
    }

    fn info(&self) -> ModelInfo {
        ModelInfo {
            name: MODEL.to_string(),
            role: ModelRole::explanation(),
            digest: Sha256Digest::of_bytes(b"stub"),
            file_digests: Vec::new(),
            version: 1,
            signer: "vendor".to_string(),
            bytes: 1234,
            estimated_bytes: Some(5678),
            loaded: *self.loaded.lock().unwrap(),
            media: Vec::new(),
            prefix_store_megabytes: 0,
            host: anet_serve::engine::ModelHost::Engine,
            description: None,
            has_own_tool_format: None,
            text_completion: None,
            sampling: None,
            limits: None,
            limits_when_loaded_again: None,
            context_follows_the_machine: false,
            cache: None,
            drafter: None,
        }
    }
}

/// What the stub reports for every prompt: its length, and how much of it
/// came from the cache.
const STUB_PROMPT_TOKENS: u32 = 7;
const STUB_CACHED_TOKENS: u32 = 3;

impl Engine for StubEngine {
    fn hold_loads(&self) -> std::sync::MutexGuard<'_, ()> {
        self.loads.lock().unwrap()
    }

    fn metrics(&self) -> Arc<anet_serve::metrics::Metrics> {
        Arc::clone(&self.metrics)
    }

    fn models(&self, _session: &Session) -> Result<Vec<ModelInfo>, ServeError> {
        Ok(vec![self.info()])
    }

    fn load(&self, _session: &Session, name: &str) -> Result<ModelInfo, ServeError> {
        if name != MODEL {
            return Err(ServeError::UnknownModel(name.to_string()));
        }
        *self.loaded.lock().unwrap() = true;
        Ok(self.info())
    }

    fn with_context(
        &self,
        _session: &Session,
        _name: &str,
        _context_tokens: u32,
    ) -> Result<ModelInfo, ServeError> {
        Ok(self.info())
    }

    fn unload(
        &self,
        _session: Option<&Session>,
        name: &str,
        _reason: UnloadReason,
    ) -> Result<bool, ServeError> {
        let mut loaded = self.loaded.lock().unwrap();
        let was_loaded = *loaded && name == MODEL;
        *loaded = false;
        Ok(was_loaded)
    }

    fn unload_idle(&self, _default_keep_alive_seconds: i64) -> Result<Vec<String>, ServeError> {
        Ok(Vec::new())
    }

    fn forget_owners(&self, _is_gone: &dyn Fn(&str) -> bool) -> Result<Vec<String>, ServeError> {
        Ok(Vec::new())
    }

    fn complete(
        &self,
        _session: &Session,
        _name: &str,
        conversation: Conversation,
        options: CompletionOptions,
    ) -> Result<CompletionHandle, ServeError> {
        self.calls.lock().unwrap().push((conversation, options));
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (output_tx, output_rx) = tokio::sync::mpsc::unbounded_channel();
        let stopped = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stopped);
        let tokens: Vec<&'static str> = self.tokens.clone();
        let queue_is_full = self.queue_is_full;
        let writes_calls = self.writes_calls;
        let ending = self.ending;
        std::thread::spawn(move || {
            if queue_is_full {
                let _ = started_tx.send(Err(anet_explain::errors::RequestError::QueueFull {
                    waiting: 1,
                }));
                return;
            }
            let _ = started_tx.send(Ok(CompletionStart {
                prompt_tokens: STUB_PROMPT_TOKENS,
                cached_tokens: STUB_CACHED_TOKENS,
                reads_tool_calls: writes_calls,
            }));
            let mut answer = String::new();
            for token in tokens {
                if stop_flag.load(Ordering::SeqCst) {
                    break;
                }
                if let Some((name, arguments)) = token
                    .strip_prefix("call:")
                    .and_then(|call| call.split_once(':'))
                {
                    let call = anet_explain::tool_conversation::ToolCall {
                        name: name.to_string(),
                        arguments: serde_json::from_str(arguments).expect("a call's arguments"),
                    };
                    let _ = output_tx.send(WriteOutput::ToolCall(call));
                    continue;
                }
                answer.push_str(token);
                if output_tx.send(stub_output(token)).is_err() {
                    return;
                }
            }
            match ending {
                StubEnding::Done => {
                    let _ = output_tx.send(WriteOutput::Done(answer));
                }
                StubEnding::Interrupted => {
                    let _ = output_tx.send(WriteOutput::Failed(
                        anet_explain::errors::GenerationFailure::Interrupted(
                            STUB_FAILURE_CAUSE.to_string(),
                        ),
                    ));
                }
                StubEnding::ClosedUnfinished => drop(output_tx),
                StubEnding::Endless => {
                    while !stop_flag.load(Ordering::SeqCst)
                        && output_tx.send(WriteOutput::Token("a".to_string())).is_ok()
                    {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        });
        Ok(CompletionHandle::new(
            Completion {
                started: started_rx,
                stream: TokenStreamAsync::new(output_rx),
            },
            Box::new(move |_| stopped.store(true, Ordering::SeqCst)),
            Box::new(|| {}),
        ))
    }

    fn count(
        &self,
        _session: &Session,
        _name: &str,
        conversation: Conversation,
        options: CompletionOptions,
    ) -> Result<u32, ServeError> {
        self.calls.lock().unwrap().push((conversation, options));
        Ok(STUB_PROMPT_TOKENS)
    }

    fn complete_text(
        &self,
        _session: &Session,
        name: &str,
        _completion: anet_serve::text_completion::TextCompletion,
    ) -> Result<CompletionHandle, ServeError> {
        Err(ServeError::NoTextCompletion(name.to_string()))
    }

    fn note_use(&self, _name: &str, _keep_alive_seconds: Option<i64>) -> Result<(), ServeError> {
        Ok(())
    }

    fn embed(
        &self,
        _session: &Session,
        name: &str,
        _part: anet_serve::engine::EmbeddingPart<'_>,
    ) -> Result<EmbeddingBatch, ServeError> {
        Err(ServeError::ModelRole {
            model: name.to_string(),
            role: ModelRole::EXPLANATION.to_string(),
            wanted: ModelRole::EMBEDDING,
        })
    }

    fn rerank(
        &self,
        _session: &Session,
        name: &str,
        _request: anet_explain::rank::RankRequest,
    ) -> Result<Vec<anet_explain::rank::RankedDocument>, ServeError> {
        Err(ServeError::ModelRole {
            model: name.to_string(),
            role: ModelRole::EXPLANATION.to_string(),
            wanted: ModelRole::RERANKING,
        })
    }

    fn pin(&self, _name: &str) -> Result<(), ServeError> {
        Ok(())
    }

    fn unpin(&self, _name: &str) -> Result<(), ServeError> {
        Ok(())
    }

    fn loaded(&self) -> Vec<LoadedSummary> {
        if *self.loaded.lock().unwrap() {
            let summary = |name: &str, reserved_bytes: u64| LoadedSummary {
                name: name.to_string(),
                digest: Sha256Digest::of_bytes(name.as_bytes()),
                in_flight: 0,
                idle: Duration::ZERO,
                reserved_bytes,
                pinned: false,
                keep_alive_seconds: None,
                limits: None,
                media: Vec::new(),
            };
            std::iter::once((MODEL, STUB_RESERVED_BYTES))
                .chain(self.also_loaded)
                .map(|(name, reserved_bytes)| summary(name, reserved_bytes))
                .collect()
        } else {
            Vec::new()
        }
    }
}

#[tokio::test]
async fn health_needs_no_login_and_unknown_routes_are_404() {
    let site = Site::prepare(true, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["hi"])).await;
    let mut client = running.connect().await;
    let (status, body) = client.json("GET", "/health", None, None).await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], "ok");
    let (status, _) = client.json("GET", "/v1/nothing", None, None).await;
    assert_eq!(status, 404);
    let (status, _) = client.json("GET", "/completion", None, None).await;
    assert_eq!(status, 404);
    running.stop().await;
}

/// specs/0141, AIM-1: an answer with model-written text carries the
/// machine-readable mark, whole and streamed; a listing does not.
#[tokio::test]
async fn model_written_answers_are_marked_as_generated() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["Hello"]);
    let running = Running::start(&site, engine).await;
    let mut client = running.connect().await;

    let listing = client.open("GET", "/v1/models", &[], None).await;
    assert!(listing.headers().get("anet-content-origin").is_none());

    let mut streamed = chat_body("again");
    streamed["stream"] = serde_json::Value::Bool(true);
    for body in [chat_body("hi"), streamed] {
        let response = client
            .open("POST", "/v1/chat/completions", &[], Some(body))
            .await;
        assert_eq!(response.status().as_u16(), 200);
        assert_eq!(
            response.headers().get("anet-content-origin").unwrap(),
            "ai-generated"
        );
        response.into_body().collect().await.unwrap();
    }
}

#[tokio::test]
async fn bound_peer_gets_a_program_session_and_chats() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["Hello", ",", " world"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;

    let (status, body) = client.json("GET", "/v1/models", None, None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["data"][0]["id"], MODEL);
    assert_eq!(body["data"][0]["loaded"], false);

    let (status, body) = client
        .json("POST", "/v1/chat/completions", None, Some(chat_body("hi")))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["content"], "Hello, world");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], 7);
    assert_eq!(body["usage"]["completion_tokens"], 3);
    assert_eq!(body["usage"]["total_tokens"], 10);
    {
        let calls = engine.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0.system_prompt.as_deref(), Some("be brief"));
        assert_eq!(calls[0].0.user_message, "hi");
        assert_eq!(calls[0].1.max_tokens.get(), 16);
    }

    let mut streamed = chat_body("again");
    streamed["stream"] = serde_json::Value::Bool(true);
    let (status, content_type, bytes) = client
        .send("POST", "/v1/chat/completions", None, Some(streamed))
        .await;
    assert_eq!(status, 200);
    assert!(
        content_type.starts_with("text/event-stream"),
        "{content_type}"
    );
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let frames: Vec<&str> = text
        .split("\n\n")
        .filter(|frame| frame.starts_with("data:"))
        .collect();
    assert_eq!(
        frames.last().map(|frame| frame.trim()),
        Some("data: [DONE]")
    );
    let chunks: Vec<serde_json::Value> = frames[..frames.len() - 1]
        .iter()
        .map(|frame| serde_json::from_str(frame.trim_start_matches("data:").trim()).unwrap())
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let content: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "Hello, world");
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(last["usage"]["completion_tokens"], 3);

    let logins = site.events_named(&running.log, "login_succeeded");
    assert!(
        logins
            .iter()
            .any(|event| event["fields"]["reason"] == "bound"),
        "{logins:?}"
    );
    running.stop().await;
}

/// EFM-1 and EFM-2 (specs/0077): an answer that fails after it started is
/// an error on every route, streamed or not, never a finished answer, and
/// a channel that closes with no end is such a failure.
#[tokio::test]
async fn an_answer_that_fails_midway_is_an_error_on_every_route() {
    for (ending, cause) in [
        (StubEnding::Interrupted, STUB_FAILURE_CAUSE),
        (
            StubEnding::ClosedUnfinished,
            "the engine ended the answer without finishing it",
        ),
    ] {
        let site = Site::prepare(true, |_| {});
        let engine = StubEngine::ending_with(vec!["Hello", ","], ending);
        let running = Running::start(&site, engine.clone()).await;
        let mut client = running.connect().await;

        let (status, body) = client
            .json("POST", "/v1/chat/completions", None, Some(chat_body("hi")))
            .await;
        assert!(status >= 500, "{status} {body}");
        assert!(body.to_string().contains(cause), "{body}");

        let (status, body) = client
            .json(
                "POST",
                "/v1/responses",
                None,
                Some(serde_json::json!({"model": MODEL, "input": "hi", "max_output_tokens": 16})),
            )
            .await;
        assert!(status >= 500, "{status} {body}");
        assert!(body.to_string().contains(cause), "{body}");

        let (status, body) = client
            .json(
                "POST",
                "/v1/messages",
                None,
                Some(serde_json::json!({
                    "model": MODEL,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                })),
            )
            .await;
        assert!(status >= 500, "{status} {body}");
        assert!(body.to_string().contains(cause), "{body}");

        let mut streamed = chat_body("again");
        streamed["stream"] = serde_json::Value::Bool(true);
        let (status, _, bytes) = client
            .send("POST", "/v1/chat/completions", None, Some(streamed))
            .await;
        assert_eq!(status, 200);
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(!text.contains("[DONE]"), "{text}");
        assert!(!text.contains("\"finish_reason\":\"stop\""), "{text}");
        running.stop().await;
    }
}

/// SRV-5: a binding may pin the executable of the connecting process; the
/// service hashes it at every connection, so the test binary's own hash is
/// accepted and any other is refused and recorded.
#[tokio::test]
async fn a_pinned_executable_is_checked_at_every_connection() {
    let own = anet_trust::Sha256Digest::of_bytes(
        &std::fs::read(std::env::current_exe().unwrap()).unwrap(),
    );
    let other = anet_trust::Sha256Digest::of_bytes(b"another program");
    for (pinned, admitted) in [(own, true), (other, false)] {
        let site = Site::prepare(true, |fixture| {
            fixture
                .control
                .set_binding(
                    &fixture.security_admin,
                    Binding {
                        principal: "vendor-product".to_string(),
                        account: anet_test_support::current_peer_account(),
                        executable_sha256: Some(pinned),
                    },
                )
                .unwrap();
        });
        let running = Running::start(&site, StubEngine::new(vec!["ok"])).await;
        let mut client = running.connect().await;
        let (status, body) = client.json("GET", "/v1/models", None, None).await;
        if admitted {
            assert_eq!(status, 200, "{body}");
        } else {
            assert_eq!(status, 401, "{body}");
            let refusals = site.events_named(&running.log, "login_refused");
            assert!(
                refusals
                    .iter()
                    .any(|event| event["fields"]["reason"]
                        == "executable does not match the binding"),
                "{refusals:?}"
            );
        }
        running.stop().await;
    }
}

/// SRV-1 on Windows: the pipe's DACL is protected and grants the engine's
/// account and authenticated users, and nobody else.
#[cfg(windows)]
#[tokio::test]
async fn the_pipe_admits_the_engine_account_and_authenticated_users_only() {
    let site = Site::prepare(true, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["ok"])).await;
    let sddl = anet_trust::windows_security::dacl_sddl(&site.socket_path).unwrap();
    let engine = anet_trust::windows_security::current_account_sid().unwrap();
    assert_eq!(sddl, format!("D:P(A;;FA;;;{engine})(A;;FA;;;AU)"));
    running.stop().await;
}

#[tokio::test]
async fn unbound_peer_is_401_and_recorded() {
    let site = Site::prepare(false, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["hi"])).await;
    let mut client = running.connect().await;
    let (status, body) = client.json("GET", "/v1/models", None, None).await;
    assert_eq!(status, 401, "{body}");
    assert_eq!(body["error"]["type"], "unbound_peer");
    let refusals = site.events_named(&running.log, "login_refused");
    assert!(
        refusals
            .iter()
            .any(|event| event["fields"]["reason"] == "unbound peer"),
        "{refusals:?}"
    );
    running.stop().await;
}

#[tokio::test]
async fn person_login_binds_token_to_connection() {
    let site = Site::prepare(false, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["ok"])).await;
    let mut first = running.connect().await;
    let token = first.login("operator", PERSON_PASSWORD).await;
    let (status, body) = first
        .json(
            "POST",
            "/v1/chat/completions",
            Some(&token),
            Some(chat_body("hi")),
        )
        .await;
    assert_eq!(status, 200, "{body}");

    let mut second = running.connect().await;
    let (status, body) = second.json("GET", "/v1/models", Some(&token), None).await;
    assert_eq!(status, 401, "{body}");
    let refusals = site.events_named(&running.log, "login_refused");
    assert!(
        refusals
            .iter()
            .any(|event| event["fields"]["reason"] == "token moved"),
        "{refusals:?}"
    );

    let (status, _) = first.json("POST", "/v1/logout", Some(&token), None).await;
    assert_eq!(status, 204);
    let (status, _) = first.json("GET", "/v1/models", Some(&token), None).await;
    assert_eq!(status, 401);
    running.stop().await;
}

#[tokio::test]
async fn observer_cannot_chat_and_is_403() {
    let site = Site::prepare(false, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["no"])).await;
    let mut client = running.connect().await;
    let token = client.login("observer", PERSON_PASSWORD).await;
    let (status, body) = client.json("GET", "/v1/models", Some(&token), None).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = client
        .json(
            "POST",
            "/v1/chat/completions",
            Some(&token),
            Some(chat_body("hi")),
        )
        .await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(body["error"]["type"], "refused");
    assert!(!site.events_named(&running.log, "access_refused").is_empty());
    running.stop().await;
}

fn messages_body(user: &str) -> serde_json::Value {
    serde_json::json!({
        "model": MODEL,
        "system": "be brief",
        "messages": [{ "role": "user", "content": [{ "type": "text", "text": user }] }],
        "max_tokens": 16
    })
}

fn json_of(bytes: &Bytes) -> serde_json::Value {
    serde_json::from_slice(bytes)
        .unwrap_or_else(|_| panic!("not JSON: {}", String::from_utf8_lossy(bytes)))
}

/// specs/0020 MSG-1, MSG-3, MSG-4: the Messages route reaches the engine
/// with the conversation and options of the equivalent chat completion and
/// answers in the Messages shape, whole or as named events.
#[tokio::test]
async fn messages_answer_in_the_anthropic_format() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["Hello", ",", " wor", "ld END and more"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;

    let (status, _, bytes) = client
        .send("POST", "/v1/messages", None, Some(messages_body("hi")))
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
    assert_eq!(body["model"], MODEL);
    let id = body["id"].as_str().unwrap();
    assert!(id.starts_with("msg_") && id.len() == 28, "{id}");
    assert_eq!(body["content"][0]["type"], "text");
    assert_eq!(body["content"][0]["text"], "Hello, world END and more");
    assert_eq!(body["stop_reason"], "end_turn");
    assert_eq!(body["stop_sequence"], serde_json::Value::Null);
    // specs/0077 EFM-7: the stub keeps 3 of its 7 prompt tokens from the
    // cache, which Anthropic counts outside `input_tokens`.
    assert_eq!(body["usage"]["input_tokens"], 4);
    assert_eq!(body["usage"]["cache_read_input_tokens"], 3);
    assert_eq!(body["usage"]["output_tokens"], 4);
    {
        let calls = engine.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0.system_prompt.as_deref(), Some("be brief"));
        assert_eq!(calls[0].0.user_message, "hi");
        assert_eq!(calls[0].1.max_tokens.get(), 16);
    }

    let mut stopped = messages_body("again");
    stopped["stop_sequences"] = serde_json::json!(["END"]);
    let (status, _, bytes) = client
        .send("POST", "/v1/messages", None, Some(stopped.clone()))
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["content"][0]["text"], "Hello, world ");
    assert_eq!(body["stop_reason"], "stop_sequence");
    assert_eq!(body["stop_sequence"], "END");

    stopped["stream"] = serde_json::Value::Bool(true);
    let (status, content_type, bytes) = client
        .send("POST", "/v1/messages", None, Some(stopped))
        .await;
    assert_eq!(status, 200);
    assert!(
        content_type.starts_with("text/event-stream"),
        "{content_type}"
    );
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let mut names = Vec::new();
    let mut deltas = String::new();
    let mut last_delta = serde_json::Value::Null;
    for frame in text.split("\n\n").filter(|frame| frame.contains("data:")) {
        let name = frame
            .lines()
            .find_map(|line| line.strip_prefix("event: "))
            .unwrap_or_else(|| panic!("no event name in {frame:?}"));
        let data: serde_json::Value = serde_json::from_str(
            frame
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(data["type"], name, "{frame}");
        if name == "content_block_delta" {
            assert_eq!(data["delta"]["type"], "text_delta");
            deltas.push_str(data["delta"]["text"].as_str().unwrap());
        }
        if name == "message_delta" {
            last_delta = data.clone();
        }
        if names.last() != Some(&name.to_string()) {
            names.push(name.to_string());
        }
    }
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    assert_eq!(deltas, "Hello, world ");
    assert_eq!(last_delta["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(last_delta["delta"]["stop_sequence"], "END");
    assert_eq!(last_delta["usage"]["output_tokens"], 4);
    running.stop().await;
}

/// The events of a server-sent stream as (name, data) pairs, checking that
/// each names its own type.
fn stream_events(bytes: &Bytes) -> Vec<(String, serde_json::Value)> {
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(!text.contains("[DONE]"), "{text}");
    text.split("\n\n")
        .filter(|frame| frame.contains("data:"))
        .map(|frame| {
            let name = frame
                .lines()
                .find_map(|line| line.strip_prefix("event: "))
                .unwrap_or_else(|| panic!("no event name in {frame:?}"))
                .to_string();
            let data: serde_json::Value = serde_json::from_str(
                frame
                    .lines()
                    .find_map(|line| line.strip_prefix("data: "))
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(data["type"], name.as_str(), "{frame}");
            (name, data)
        })
        .collect()
}

/// Every field OpenAI's `Response` schema requires, present even when null.
fn assert_response_fields(response: &serde_json::Value) {
    for field in [
        "id",
        "object",
        "created_at",
        "error",
        "incomplete_details",
        "instructions",
        "model",
        "tools",
        "output",
        "parallel_tool_calls",
        "metadata",
        "tool_choice",
        "temperature",
        "top_p",
        "access_programs",
    ] {
        assert!(
            response.get(field).is_some(),
            "{field} is missing from {response}"
        );
    }
    assert_eq!(response["object"], "response");
    assert_eq!(response["store"], false);
}

/// specs/0050 RSP-1, RSP-2, RSP-4, RSP-5, RSP-6: the Responses route
/// reaches the engine with the conversation of the equivalent chat request
/// and answers in OpenAI's shape, whole or as numbered events.
#[tokio::test]
async fn responses_answer_in_the_openai_shape() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["Hello", ",", " wor", "ld"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;
    let request = serde_json::json!({
        "model": MODEL,
        "instructions": "be brief",
        "input": [
            { "role": "developer", "content": "answer in English" },
            { "role": "user", "content": [{ "type": "input_text", "text": "hi" }] }
        ],
        "max_output_tokens": 16,
        "temperature": 0.5,
        "metadata": { "ticket": "A-1" }
    });

    let (status, _, bytes) = client
        .send("POST", "/v1/responses", None, Some(request.clone()))
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 200, "{body}");
    assert_response_fields(&body);
    let id = body["id"].as_str().unwrap();
    assert!(id.starts_with("resp_") && id.len() == 29, "{id}");
    assert_eq!(body["status"], "completed");
    assert!(body["completed_at"].as_i64().unwrap() >= body["created_at"].as_i64().unwrap());
    assert_eq!(body["model"], MODEL);
    assert_eq!(body["instructions"], "be brief");
    assert_eq!(body["max_output_tokens"], 16);
    assert_eq!(body["temperature"], 0.5);
    assert_eq!(body["top_p"], 0.95, "the engine's own (specs/0202, SMP-22)");
    assert_eq!(body["metadata"]["ticket"], "A-1");
    assert_eq!(body["tools"], serde_json::json!([]));
    assert_eq!(body["tool_choice"], "auto");
    assert_eq!(body["text"]["format"]["type"], "text");
    let item = &body["output"][0];
    assert_eq!(item["type"], "message");
    assert!(item["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(item["status"], "completed");
    assert_eq!(item["role"], "assistant");
    assert_eq!(item["content"][0]["type"], "output_text");
    assert_eq!(item["content"][0]["text"], "Hello, world");
    assert_eq!(item["content"][0]["annotations"], serde_json::json!([]));
    assert_eq!(item["content"][0]["logprobs"], serde_json::json!([]));
    let usage = &body["usage"];
    assert_eq!(usage["input_tokens"], STUB_PROMPT_TOKENS);
    assert_eq!(
        usage["input_tokens_details"]["cached_tokens"],
        STUB_CACHED_TOKENS
    );
    assert_eq!(
        usage["input_tokens_details"]["cache_write_tokens"],
        STUB_PROMPT_TOKENS - STUB_CACHED_TOKENS
    );
    assert_eq!(usage["output_tokens"], 4);
    assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], 0);
    assert_eq!(usage["total_tokens"], STUB_PROMPT_TOKENS + 4);
    {
        let calls = engine.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].0.system_prompt.as_deref(),
            Some("be brief\n\nanswer in English")
        );
        assert_eq!(calls[0].0.user_message, "hi");
        assert_eq!(calls[0].1.max_tokens.get(), 16);
    }

    let mut capped = request.clone();
    capped["max_output_tokens"] = serde_json::json!(2);
    let (status, _, bytes) = client
        .send("POST", "/v1/responses", None, Some(capped))
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "incomplete");
    assert_eq!(body["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(body["completed_at"], serde_json::Value::Null);
    assert_eq!(body["output"][0]["status"], "incomplete");

    let mut streamed = request;
    streamed["stream"] = serde_json::Value::Bool(true);
    let (status, content_type, bytes) = client
        .send("POST", "/v1/responses", None, Some(streamed))
        .await;
    assert_eq!(status, 200);
    assert!(
        content_type.starts_with("text/event-stream"),
        "{content_type}"
    );
    let events = stream_events(&bytes);
    for (index, (_, data)) in events.iter().enumerate() {
        assert_eq!(data["sequence_number"], index as u64, "{data}");
    }
    let mut names: Vec<&str> = Vec::new();
    let mut deltas = String::new();
    for (name, data) in &events {
        if name == "response.output_text.delta" {
            assert_eq!(data["logprobs"], serde_json::json!([]));
            deltas.push_str(data["delta"].as_str().unwrap());
        }
        if names.last() != Some(&name.as_str()) {
            names.push(name);
        }
    }
    assert_eq!(
        names,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    assert_eq!(deltas, "Hello, world");
    let created = &events[0].1["response"];
    assert_response_fields(created);
    assert_eq!(created["status"], "in_progress");
    assert_eq!(created["usage"], serde_json::Value::Null);
    let completed = &events.last().unwrap().1["response"];
    assert_response_fields(completed);
    assert_eq!(completed["id"], created["id"]);
    assert_eq!(completed["output"][0]["content"][0]["text"], "Hello, world");
    assert_eq!(completed["usage"]["input_tokens"], STUB_PROMPT_TOKENS);
    running.stop().await;
}

/// specs/0050 RSP-8: both count routes answer the engine's count of the
/// translated request, without generating.
#[tokio::test]
async fn token_counts_answer_on_both_routes() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["never"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;

    let (status, _, bytes) = client
        .send(
            "POST",
            "/v1/responses/input_tokens",
            None,
            Some(serde_json::json!({ "model": MODEL, "instructions": "be brief", "input": "hi" })),
        )
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body,
        serde_json::json!({ "object": "response.input_tokens", "input_tokens": STUB_PROMPT_TOKENS })
    );

    let mut counted = messages_body("hello");
    counted.as_object_mut().unwrap().remove("max_tokens");
    let (status, _, bytes) = client
        .send("POST", "/v1/messages/count_tokens", None, Some(counted))
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body,
        serde_json::json!({ "input_tokens": STUB_PROMPT_TOKENS })
    );

    {
        let calls = engine.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0.system_prompt.as_deref(), Some("be brief"));
        assert_eq!(calls[0].0.user_message, "hi");
        assert_eq!(calls[1].0.system_prompt.as_deref(), Some("be brief"));
        assert_eq!(calls[1].0.user_message, "hello");
    }

    let (status, _, bytes) = client
        .send(
            "POST",
            "/v1/messages/count_tokens",
            None,
            Some(serde_json::json!({ "model": MODEL, "messages": [{ "role": "robot", "content": "x" }] })),
        )
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    running.stop().await;
}

/// specs/0050 RSP-3, RSP-7: refusals on the Responses routes take OpenAI's
/// error shape, name the request's own field, and nothing reaches the
/// engine.
#[tokio::test]
async fn responses_errors_use_the_openai_shape() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["never"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;

    for (request, param) in [
        (
            serde_json::json!({ "model": MODEL, "input": "hi", "previous_response_id": "resp_1" }),
            "previous_response_id",
        ),
        (
            serde_json::json!({ "model": MODEL, "input": "hi", "store": true }),
            "store",
        ),
        (
            serde_json::json!({ "model": MODEL, "input": "hi", "max_output_tokens": 0 }),
            "max_output_tokens",
        ),
        (
            serde_json::json!({ "model": MODEL, "input": [{ "role": "user", "content": [{ "type": "input_audio", "input_audio": { "data": "", "format": "wav" } }] }] }),
            "input",
        ),
    ] {
        for route in ["/v1/responses", "/v1/responses/input_tokens"] {
            let (status, _, bytes) = client
                .send("POST", route, None, Some(request.clone()))
                .await;
            let body = json_of(&bytes);
            assert_eq!(status, 400, "{route} {body}");
            let error = &body["error"];
            assert_eq!(error["type"], "invalid_request_error", "{body}");
            assert_eq!(error["param"], param, "{body}");
            assert!(
                error["message"]
                    .as_str()
                    .is_some_and(|message| !message.is_empty())
            );
            assert!(error["code"].is_string(), "{body}");
        }
    }
    assert!(engine.calls.lock().unwrap().is_empty());

    let mut stranger = running.connect().await;
    let (status, _, bytes) = stranger
        .send(
            "POST",
            "/v1/responses",
            Some(&"0".repeat(64)),
            Some(serde_json::json!({ "model": MODEL, "input": "hi" })),
        )
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 401, "{body}");
    assert_eq!(body["error"]["type"], "authentication_error");
    assert_eq!(body["error"]["param"], serde_json::Value::Null);
    running.stop().await;
}

/// specs/0020 MSG-2, MSG-5: refusals on the Messages route take the
/// Messages error shape with the service's own codes, and a refused bound
/// is recorded as on the chat route.
#[tokio::test]
async fn messages_errors_use_the_anthropic_shape() {
    let site = Site::prepare(false, |_| {});
    let engine = StubEngine::new(vec!["no"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;

    let (status, _, bytes) = client
        .send("POST", "/v1/messages", None, Some(messages_body("hi")))
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 401, "{body}");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "authentication_error");

    let observer = client.login("observer", PERSON_PASSWORD).await;
    let (status, _, bytes) = client
        .send(
            "POST",
            "/v1/messages",
            Some(&observer),
            Some(messages_body("hi")),
        )
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 403, "{body}");
    assert_eq!(body["error"]["type"], "permission_error");
    assert_eq!(body["error"]["code"], "refused");

    let mut client = running.connect().await;
    let operator = client.login("operator", PERSON_PASSWORD).await;
    let refused_before = site.events_named(&running.log, "request_refused").len();
    let mut audio = messages_body("hi");
    audio["messages"][0]["content"] =
        serde_json::json!([{ "type": "audio", "source": { "type": "base64" } }]);
    let mut no_cap = messages_body("hi");
    no_cap.as_object_mut().unwrap().remove("max_tokens");
    // A tool without a name is refused naming the field; tools themselves
    // are read since specs/0023.
    let mut tools = messages_body("hi");
    tools["tools"] = serde_json::json!([{ "description": "no name", "input_schema": {} }]);
    for (request, field) in [
        (audio, "messages"),
        (no_cap, "max_tokens"),
        (tools, "tools"),
    ] {
        let (status, _, bytes) = client
            .send("POST", "/v1/messages", Some(&operator), Some(request))
            .await;
        let body = json_of(&bytes);
        assert_eq!(status, 400, "{body}");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "bound");
        assert!(
            body["error"]["message"].as_str().unwrap().contains(field),
            "{body}"
        );
    }
    let mut unknown = messages_body("hi");
    unknown["model"] = serde_json::json!("no-such-model");
    let (status, _, bytes) = client
        .send("POST", "/v1/messages", Some(&operator), Some(unknown))
        .await;
    let body = json_of(&bytes);
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["type"], "not_found_error");
    assert_eq!(
        site.events_named(&running.log, "request_refused").len(),
        refused_before + 3
    );
    assert!(engine.calls.lock().unwrap().is_empty());
    running.stop().await;
}

/// specs/0020 MSG-6: `x-api-key` carries the session token on any route,
/// differing tokens are refused, and an empty key presents nothing.
#[tokio::test]
async fn x_api_key_carries_the_session_token() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["ok"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;

    let (status, _, bytes) = client
        .send_with_headers(
            "POST",
            "/v1/messages",
            &[("x-api-key", "")],
            Some(messages_body("hi")),
        )
        .await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));

    let token = client.login("operator", PERSON_PASSWORD).await;
    let (status, _, bytes) = client
        .send_with_headers(
            "POST",
            "/v1/messages",
            &[("x-api-key", &token), ("anthropic-version", "2023-06-01")],
            Some(messages_body("hi")),
        )
        .await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
    let (status, _, bytes) = client
        .send_with_headers("GET", "/v1/models", &[("x-api-key", &token)], None)
        .await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));

    let bearer = format!("Bearer {token}");
    let another = "0".repeat(token.len());
    let (status, _, bytes) = client
        .send_with_headers(
            "POST",
            "/v1/chat/completions",
            &[("authorization", &bearer), ("x-api-key", &another)],
            Some(chat_body("hi")),
        )
        .await;
    assert_eq!(status, 401, "{}", String::from_utf8_lossy(&bytes));
    assert_eq!(engine.calls.lock().unwrap().len(), 2);
    running.stop().await;
}

/// specs/0180 CAR-1, CAR-2, CAR-4.
#[tokio::test]
async fn a_placeholder_key_is_served_as_none_and_an_ended_token_is_not() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["ok"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;
    for headers in [
        &[("authorization", "Bearer local")][..],
        &[("authorization", "Bearer")],
        &[("x-api-key", "sk-placeholder")],
        &[("authorization", "Bearer one"), ("x-api-key", "two")],
    ] {
        let (status, _, bytes) = client
            .send_with_headers(
                "POST",
                "/v1/chat/completions",
                headers,
                Some(chat_body("hi")),
            )
            .await;
        assert_eq!(
            status,
            200,
            "{headers:?}: {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    assert_eq!(engine.calls.lock().unwrap().len(), 4);

    let (status, body) = client.json("POST", "/v1/logout", Some("local"), None).await;
    assert_eq!(status, 401, "{body}");

    let ended = client.login("operator", PERSON_PASSWORD).await;
    let (status, _) = client.json("POST", "/v1/logout", Some(&ended), None).await;
    assert_eq!(status, 204);
    let made_up = "ab".repeat(32);
    for token in [&ended, &ended.to_uppercase(), &made_up] {
        let (status, body) = client
            .json(
                "POST",
                "/v1/chat/completions",
                Some(token),
                Some(chat_body("hi")),
            )
            .await;
        assert_eq!(status, 401, "{body}");
    }
    assert_eq!(
        engine.calls.lock().unwrap().len(),
        4,
        "an ended session's request never runs as the program's"
    );
    running.stop().await;
}

/// specs/0180 CAR-1: the account still needs a binding.
#[tokio::test]
async fn a_placeholder_key_gives_an_unbound_account_nothing() {
    let site = Site::prepare(false, |_| {});
    let engine = StubEngine::new(vec!["never"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;
    let (status, body) = client
        .json(
            "POST",
            "/v1/chat/completions",
            Some("local"),
            Some(chat_body("hi")),
        )
        .await;
    assert_eq!(status, 401, "{body}");
    assert_eq!(body["error"]["type"], "unbound_peer");
    assert!(engine.calls.lock().unwrap().is_empty());
    running.stop().await;
}

#[tokio::test]
async fn bounds_are_refused_with_the_field_named_and_recorded() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["never"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;
    let mut none = chat_body("hi");
    none["max_tokens"] = serde_json::json!(0);
    let (status, body) = client
        .json("POST", "/v1/chat/completions", None, Some(none))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "bound");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("max_tokens")
    );
    let refused = site.events_named(&running.log, "request_refused");
    assert_eq!(refused.last().unwrap()["fields"]["field"], "max_tokens");

    let (status, body) = client
        .json(
            "POST",
            "/v1/chat/completions",
            None,
            Some(serde_json::json!({ "model": MODEL, "messages": [] })),
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert!(engine.calls.lock().unwrap().is_empty());

    let (status, body) = client
        .json(
            "POST",
            "/v1/chat/completions",
            None,
            Some(serde_json::json!({ "model": "ghost", "messages": [{"role": "user", "content": "x"}] })),
        )
        .await;
    assert_eq!(status, 404, "{body}");
    running.stop().await;
}

#[tokio::test]
async fn unknown_fields_are_ignored_banned_fields_never_reach_the_engine_and_stops_apply() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["Hello", " END", " never"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;
    let mut body = chat_body("hi");
    body["grammar"] = serde_json::json!("root ::= \"x\"");
    body["n_probs"] = serde_json::json!(5);
    body["logit_bias"] = serde_json::json!({ "1": 100 });
    body["stop"] = serde_json::json!(["END"]);
    body["temperature"] = serde_json::json!(0);
    let (status, answer) = client
        .json("POST", "/v1/chat/completions", None, Some(body))
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["message"]["content"], "Hello ");
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");
    let sampler = engine.calls.lock().unwrap()[0].1.sampler.clone();
    assert_eq!(sampler, SamplerConfig::greedy().keeping_room_to_answer());
    running.stop().await;
}

/// JSON that hides its depth inside a name the JSON library keeps for itself
/// is refused like any other that is nested too deeply, and the service goes
/// on. Read without a bound, it overflowed the stack and ended the process.
#[tokio::test]
async fn json_that_hides_its_depth_does_not_end_the_service() {
    const KEPT_NAME: &str = "$serde_json::private::RawValue";
    const HIDDEN_LAYERS: usize = 150;
    const DEPTH_OF_LAYER: usize = 120;
    let site = Site::prepare(true, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["Hello"])).await;
    let mut hidden = "1".to_string();
    for _ in 0..HIDDEN_LAYERS {
        // Written as numbers, the escapes of an inner layer do not double in
        // each layer around it.
        let escaped = hidden.replace('\\', "\\u005c").replace('"', "\\u0022");
        hidden = format!(
            "{}{{\"{KEPT_NAME}\":\"{escaped}\"}}{}",
            "[".repeat(DEPTH_OF_LAYER),
            "]".repeat(DEPTH_OF_LAYER)
        );
    }
    let mut body = chat_body("hi");
    body["tools"] = serde_json::json!([{
        "type": "function",
        "function": { "name": "a", "parameters": { KEPT_NAME: hidden } }
    }]);
    let mut client = running.connect().await;
    let (status, answer) = client
        .json("POST", "/v1/chat/completions", None, Some(body))
        .await;
    assert_eq!(status, 400, "{answer}");
    assert_ne!(answer["error"]["type"], "bound", "{answer}");
    let (status, answer) = running
        .connect()
        .await
        .json("POST", "/v1/chat/completions", None, Some(chat_body("hi")))
        .await;
    assert_eq!(status, 200, "{answer}");
    running.stop().await;
}

/// A language model's engine orders its requests and refuses one more
/// than may wait (specs/0063, SCH-8); the service answers that refusal as
/// 429 `queue_full`. The queue itself is tested on the engine.
#[tokio::test]
async fn a_full_queue_of_the_models_engine_is_429() {
    let site = Site::prepare(true, |_| {});
    let running = Running::start(&site, StubEngine::with_a_full_queue()).await;
    let mut client = running.connect().await;

    let (status, body) = client
        .json("POST", "/v1/chat/completions", None, Some(chat_body("go")))
        .await;

    assert_eq!(status, 429, "{body}");
    assert_eq!(body["error"]["type"], "queue_full", "{body}");
    running.stop().await;
}

#[tokio::test]
async fn sessions_end_with_the_connection() {
    let site = Site::prepare(false, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["x"])).await;
    let client = {
        let mut client = running.connect().await;
        client.login("operator", PERSON_PASSWORD).await;
        client
    };
    assert!(site.events_named(&running.log, "session_ended").is_empty());
    drop(client);
    let mut ended = Vec::new();
    for _ in 0..1000 {
        ended = site.events_named(&running.log, "session_ended");
        if !ended.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(ended.len(), 1, "{ended:?}");
    assert_eq!(ended[0]["fields"]["reason"], "logged_out");
    running.stop().await;
}

/// specs/0120 LCS-32: a program whose session the access layer ended is
/// logged in again by its next request, on the same connection, instead of
/// being refused once for the session the service still had cached.
#[tokio::test]
async fn a_program_whose_session_ended_is_logged_in_again_by_its_next_request() {
    let site = Site::prepare(true, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["x"])).await;
    let mut client = running.connect().await;
    let (status, body) = client.json("GET", "/v1/models", None, None).await;
    assert_eq!(status, 200, "{body}");

    let access = Arc::clone(&running.access);
    tokio::task::spawn_blocking(move || {
        let admin = access
            .login_person(
                anet_test_support::SECURITY_ADMIN,
                &anet_trust::Password::new(anet_test_support::SECURITY_ADMIN_PASSWORD),
            )
            .unwrap();
        access.set_enabled(&admin, "vendor-product", false).unwrap();
        access.set_enabled(&admin, "vendor-product", true).unwrap();
        access.logout(&admin).unwrap();
    })
    .await
    .unwrap();

    let (status, body) = client.json("GET", "/v1/models", None, None).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = client
        .json("POST", "/v1/chat/completions", None, Some(chat_body("go")))
        .await;
    assert_eq!(status, 200, "{body}");
    running.stop().await;
}

/// SRV-7 at shutdown (specs/0017): a connection that closes as the service
/// stops still has its sessions ended, and nothing is written after
/// `serve_stopped`.
#[tokio::test]
async fn sessions_of_the_last_connections_end_before_the_service_stops() {
    let site = Site::prepare(false, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["x"])).await;
    let mut client = running.connect().await;
    client.login("operator", PERSON_PASSWORD).await;
    drop(client);
    let log = Arc::clone(&running.log);
    running.stop().await;

    let records = site.records(&log);
    let events: Vec<&str> = records
        .iter()
        .map(|record| record["event"].as_str().unwrap())
        .collect();
    assert_eq!(events.last(), Some(&"serve_stopped"), "{events:?}");
    let ended = site.events_named(&log, "session_ended");
    assert_eq!(ended.len(), 1, "{events:?}");
    assert_eq!(ended[0]["fields"]["reason"], "logged_out");
}

#[tokio::test]
async fn status_reports_loaded_models_and_the_budget() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::with_another_loaded("embedder", 40 << 20);
    let running = Running::start(&site, engine).await;
    let mut client = running.connect().await;
    let (status, body) = client
        .json(
            "POST",
            "/v1/models/load",
            None,
            Some(serde_json::json!({ "model": MODEL })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["loaded"], true);
    let (status, body) = client.json("GET", "/v1/status", None, None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["loaded"][0]["name"], MODEL);
    // specs/0199, TSC-20: what the budget holds for each loaded model.
    assert_eq!(body["loaded"][0]["reserved_bytes"], STUB_RESERVED_BYTES);
    assert_eq!(body["loaded"][1]["name"], "embedder");
    assert_eq!(body["loaded"][1]["reserved_bytes"], 40u64 << 20);
    assert_eq!(body["loaded"][0]["answer_tokens"], 0);
    assert_eq!(body["budget_bytes"], 1u64 << 30);
    assert_eq!(body["threads"], 1);
    let (status, body) = client
        .json(
            "POST",
            "/v1/models/unload",
            None,
            Some(serde_json::json!({ "model": MODEL })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["unloaded"], true);
    running.stop().await;
}

/// specs/0199, TSC-36, TSC-16: what the caller may do rides on the status
/// and on the listing, names nobody and no rule, and what it leaves out is
/// refused and recorded when it is sent all the same.
#[tokio::test]
async fn the_status_and_the_listing_say_what_the_caller_may_do() {
    let site = Site::prepare(true, |_| {});
    let running =
        Running::start(&site, StubEngine::with_another_loaded("embedder", 40 << 20)).await;

    let mut client = running.connect().await;
    let operator = client.login("operator", PERSON_PASSWORD).await;
    let (status, as_operator) = client
        .json("GET", "/v1/status", Some(&operator), None)
        .await;
    assert_eq!(status, 200, "{as_operator}");
    assert_eq!(as_operator["caller_may"], serde_json::json!([]));
    assert_eq!(
        as_operator["session_idle_seconds"],
        15 * 60,
        "a person's idle limit of the site"
    );
    let (status, listing) = client
        .json("GET", "/v1/models", Some(&operator), None)
        .await;
    assert_eq!(status, 200, "{listing}");
    let models = listing["data"].as_array().unwrap();
    assert!(!models.is_empty());
    for model in models {
        assert_eq!(model["may_chat"], true, "{model}");
    }
    let answers = format!("{as_operator}{listing}");
    for unsaid in [
        "operator",
        "engineer",
        "observer",
        "supervisor",
        "security",
        "-chat",
        "-engine",
        "read-models-everyone",
    ] {
        assert!(!answers.contains(unsaid), "{unsaid} in {answers}");
    }

    let checks_recorded = |site: &Site| -> usize {
        ["access_refused", "access_permitted", "policy_error"]
            .iter()
            .map(|event| site.events_named(&running.log, event).len())
            .sum()
    };
    let refused_before = checks_recorded(&site);
    let (status, body) = client
        .json(
            "POST",
            "/v1/models/unload",
            Some(&operator),
            Some(serde_json::json!({ "model": MODEL })),
        )
        .await;
    assert_eq!(status, 403, "{body}");
    let (status, body) = client
        .json(
            "DELETE",
            &format!("/v1/models/{MODEL}"),
            Some(&operator),
            None,
        )
        .await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(checks_recorded(&site), refused_before + 2);

    let mut client = running.connect().await;
    let engineer = client.login("engineer", PERSON_PASSWORD).await;
    let (status, as_engineer) = client
        .json("GET", "/v1/status", Some(&engineer), None)
        .await;
    assert_eq!(status, 200, "{as_engineer}");
    assert_eq!(
        as_engineer["caller_may"],
        serde_json::json!(["LoadModel", "UnloadModel", "ImportBundle"])
    );
    let (status, _) = client.json("GET", "/v1/models", Some(&engineer), None).await;
    assert_eq!(status, 200);
    assert_eq!(
        checks_recorded(&site),
        refused_before + 2,
        "asking leaves no record of a check"
    );
    running.stop().await;
}

/// specs/0199, TSC-35: an answer's tokens are counted as they are written,
/// so a reading taken while the answer still arrives already holds them.
#[tokio::test]
async fn status_counts_the_tokens_of_an_answer_while_it_is_written() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::ending_with(vec!["a"], StubEnding::Endless);
    let running = Running::start(&site, engine).await;
    let mut watching = running.connect().await;
    let (status, body) = watching
        .json(
            "POST",
            "/v1/models/load",
            None,
            Some(serde_json::json!({ "model": MODEL })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let mut streaming = chat_body("go");
    streaming["stream"] = true.into();
    let mut asking = running.connect().await;
    let answer = asking
        .open("POST", "/v1/chat/completions", &[], Some(streaming))
        .await;
    assert_eq!(answer.status(), 200);

    let mut readings = Vec::new();
    for _ in 0..40 {
        let (status, body) = watching.json("GET", "/v1/status", None, None).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body["loaded"][0]["in_flight"], 0,
            "the stub counts no requests in flight"
        );
        readings.push(body["loaded"][0]["answer_tokens"].as_u64().unwrap());
        if readings.len() > 1 && readings[readings.len() - 1] > readings[0] && readings[0] > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let (first, last) = (readings[0], readings[readings.len() - 1]);
    assert!(
        last > first,
        "the count grew while the answer was still being written: {readings:?}"
    );
    let metrics = watching.open("GET", "/metrics", &[], None).await;
    assert_eq!(metrics.status(), 200);
    let page = http_body_util::BodyExt::collect(metrics.into_body())
        .await
        .unwrap()
        .to_bytes();
    let page = String::from_utf8(page.to_vec()).unwrap();
    let line = page
        .lines()
        .find(|line| line.starts_with("anet_completion_tokens_total{model=\"assistant\"}"))
        .unwrap_or_else(|| panic!("the answer tokens are on the metrics page: {page}"));
    let counted: u64 = line.rsplit(' ').next().unwrap().parse().unwrap();
    assert!(counted >= last, "{line} after {last}");
    drop(answer);
    running.stop().await;
}

#[tokio::test]
async fn log_and_stores_hold_no_content() {
    let site = Site::prepare(true, |_| {});
    let marker_in = "MARKER-PROMPT-6f1c2a";
    let running = Running::start(&site, StubEngine::new(vec!["MARKER-ANSWER-9b3e"])).await;
    let mut client = running.connect().await;
    let (status, body) = client
        .json(
            "POST",
            "/v1/chat/completions",
            None,
            Some(chat_body(marker_in)),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let log = Arc::clone(&running.log);
    running.stop().await;
    drop(log);
    let mut files = Vec::new();
    collect_files(site._workspace.path(), &mut files);
    for file in files {
        let bytes = std::fs::read(&file).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            !text.contains(marker_in),
            "{} holds the prompt",
            file.display()
        );
        assert!(
            !text.contains("MARKER-ANSWER-9b3e"),
            "{} holds the answer",
            file.display()
        );
    }
}

fn collect_files(directory: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(directory).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        let file_type = entry.file_type().unwrap();
        if file_type.is_dir() {
            collect_files(&path, files);
        } else if file_type.is_file() {
            files.push(path);
        }
    }
}

/// SRV-3: nothing that could open an outbound connection is linked.
#[test]
fn no_http_client_in_dependency_tree() {
    let output = std::process::Command::new(env!("CARGO"))
        .args([
            "tree",
            "-p",
            "anet-serve",
            "-e",
            "normal,features",
            "--prefix",
            "none",
            "-f",
            "{p} {f}",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let tree = String::from_utf8(output.stdout).unwrap();
    for banned in [
        "reqwest",
        "ureq",
        "curl",
        "isahc",
        "attohttpc",
        "hf-hub",
        "h2 ",
    ] {
        assert!(
            !tree.lines().any(|line| line.starts_with(banned)),
            "{banned} is in the dependency tree"
        );
    }
    for line in tree.lines() {
        if line.starts_with("hyper ") || line.starts_with("hyper-util ") {
            assert!(!line.contains("client"), "{line}");
        }
    }
}

/// The tools a request offers in these tests (specs/0023).
fn weather_tools() -> serde_json::Value {
    serde_json::json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "The weather in a city",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"],
                "additionalProperties": false
            }
        }
    }])
}

/// specs/0120 LCS-37: with tools in effect a stop string applies to the
/// reply, not to the JSON the reply arrives in, which it used to cut.
#[tokio::test]
async fn a_stop_string_with_tools_cuts_the_reply_and_not_its_json() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec!["{\"response\":\"It is 18 C in", " Lyon} today.\"}"]);
    let running = Running::start(&site, engine).await;
    let mut client = running.connect().await;

    let mut body = chat_body("Weather in Lyon?");
    body["tools"] = weather_tools();
    body["stop"] = serde_json::json!(["}"]);
    let (status, answer) = client
        .json("POST", "/v1/chat/completions", None, Some(body))
        .await;

    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["finish_reason"], "stop", "{answer}");
    assert_eq!(
        answer["choices"][0]["message"]["content"],
        "It is 18 C in Lyon"
    );
    running.stop().await;
}

/// The body of a request that offers the weather tool, for one route.
fn tool_body(route: &str, stream: bool) -> serde_json::Value {
    let parameters = weather_tools()[0]["function"]["parameters"].clone();
    let messages = serde_json::json!([{ "role": "user", "content": "Weather in Paris?" }]);
    let mut body = match route {
        "/v1/messages" => serde_json::json!({
            "max_tokens": 64,
            "messages": messages,
            "stop_sequences": ["}"],
            "tools": [{ "name": "get_weather", "input_schema": parameters }],
        }),
        "/v1/responses" => serde_json::json!({
            "input": "Weather in Paris?",
            "tools": [{ "type": "function", "name": "get_weather", "parameters": parameters }],
        }),
        "/api/chat" => serde_json::json!({
            "messages": messages,
            "options": { "stop": ["}"] },
            "tools": weather_tools(),
        }),
        _ => serde_json::json!({ "messages": messages, "stop": ["}"], "tools": weather_tools() }),
    };
    body["model"] = serde_json::json!(MODEL);
    body["stream"] = serde_json::json!(stream);
    body
}

/// Every string in `value` whose key is one of `keys`, joined.
fn texts_under(value: &serde_json::Value, keys: &[&str]) -> String {
    match value {
        serde_json::Value::Object(fields) => fields
            .iter()
            .map(|(key, field)| match field.as_str() {
                Some(text) if keys.contains(&key.as_str()) => text.to_string(),
                _ => texts_under(field, keys),
            })
            .collect(),
        serde_json::Value::Array(items) => {
            items.iter().map(|item| texts_under(item, keys)).collect()
        }
        _ => String::new(),
    }
}

/// The JSON objects of a streamed answer, from events or lines.
fn streamed_objects(bytes: &[u8]) -> Vec<serde_json::Value> {
    std::str::from_utf8(bytes)
        .unwrap()
        .lines()
        .map(|line| line.trim_start_matches("data:").trim())
        .filter(|line| line.starts_with('{'))
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

const TOOL_ROUTES: [&str; 4] = [
    "/v1/chat/completions",
    "/v1/messages",
    "/v1/responses",
    "/api/chat",
];

/// specs/0190, THK-2: reasoning comes apart from the text on every route,
/// also the part read after its tokens were counted, and a stop string ends
/// the text alone.
#[tokio::test]
async fn reasoning_read_late_reaches_every_route_apart_from_the_text() {
    let site = Site::prepare(true, |_| {});
    let answer = vec!["reasoning:two}", "", "late: and two", "It is", " 4."];
    let engine = StubEngine::writing_calls(answer, StubEnding::Done);
    let running = Running::start(&site, engine).await;
    for route in [
        "/v1/chat/completions",
        "/v1/messages",
        "/api/chat",
        "/api/generate",
    ] {
        let mut body = tool_body(route, false);
        let fields = body.as_object_mut().unwrap();
        fields.remove("tools");
        if route == "/api/generate" {
            fields.remove("messages");
            fields.insert("prompt".to_string(), serde_json::json!("Two and two?"));
        }
        let mut client = running.connect().await;
        let (status, whole) = client.json("POST", route, None, Some(body.clone())).await;
        assert_eq!(status, 200, "{route}: {whole}");
        let reasoning = texts_under(&whole, &["reasoning_content", "thinking"]);
        assert_eq!(reasoning, "two} and two", "{route}: {whole}");
        let text = texts_under(&whole, &["content", "text", "response"]);
        assert_eq!(text, "It is 4.", "{route}: {whole}");

        body["stream"] = serde_json::json!(true);
        let (status, _, bytes) = client.send("POST", route, None, Some(body)).await;
        assert_eq!(status, 200, "{route}");
        let objects = serde_json::Value::Array(streamed_objects(&bytes));
        let reasoning = texts_under(&objects, &["reasoning_content", "thinking"]);
        assert_eq!(reasoning, "two} and two", "{route}: {objects}");
        let text = texts_under(&objects, &["content", "text", "response"]);
        assert_eq!(text, "It is 4.", "{route}: {objects}");
    }
}

/// specs/0170 TCL-4 and TCL-5: a model that writes calls in its own format
/// has its text sent as it comes and its call whole, on every route, with a
/// stop string that stands in the call's arguments.
#[tokio::test]
async fn text_and_calls_of_a_models_own_format_reach_every_route() {
    let site = Site::prepare(true, |_| {});
    let answer = vec![
        "Let me",
        " look.",
        "",
        "call:get_weather:{\"city\":\"Paris\"}",
    ];
    let engine = StubEngine::writing_calls(answer, StubEnding::Done);
    let running = Running::start(&site, engine).await;
    for route in TOOL_ROUTES {
        let mut client = running.connect().await;
        let (status, whole) = client
            .json("POST", route, None, Some(tool_body(route, false)))
            .await;
        assert_eq!(status, 200, "{route}: {whole}");
        let text = texts_under(&whole["choices"], &["content"])
            + &texts_under(&whole["content"], &["text"])
            + &texts_under(&whole["output"], &["text"])
            + &texts_under(&whole["message"], &["content"]);
        assert_eq!(text, "Let me look.", "{route}: {whole}");
        assert_eq!(
            texts_under(&whole, &["name"])
                .matches("get_weather")
                .count(),
            if route == "/v1/responses" { 2 } else { 1 },
            "{route}: {whole}"
        );
        assert!(whole.to_string().contains("Paris"), "{route}: {whole}");
        let reason = texts_under(
            &whole,
            &["finish_reason", "stop_reason", "done_reason", "status"],
        );
        let expected = match route {
            "/v1/chat/completions" => "tool_calls",
            "/v1/messages" => "tool_use",
            "/v1/responses" => "completedcompletedcompleted",
            _ => "stop",
        };
        assert_eq!(reason, expected, "{route}: {whole}");

        let (status, _, bytes) = client
            .send("POST", route, None, Some(tool_body(route, true)))
            .await;
        assert_eq!(status, 200, "{route}");
        let objects = streamed_objects(&bytes);
        let deltas: Vec<String> = objects
            .iter()
            .map(|object| match route {
                "/v1/chat/completions" => texts_under(&object["choices"], &["content"]),
                "/v1/messages" => texts_under(&object["delta"], &["text"]),
                "/v1/responses" if object["type"] == "response.output_text.delta" => {
                    texts_under(object, &["delta"])
                }
                "/v1/responses" => String::new(),
                _ => texts_under(&object["message"], &["content"]),
            })
            .filter(|text| !text.is_empty())
            .collect();
        assert_eq!(deltas.concat(), "Let me look.", "{route}: {objects:?}");
        assert!(deltas.len() > 1, "{route}: the text came in one piece");
        let calls = objects
            .iter()
            .filter(|object| match route {
                "/v1/chat/completions" => {
                    object["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
                        == "{\"city\":\"Paris\"}"
                }
                "/v1/messages" => object["delta"]["partial_json"] == "{\"city\":\"Paris\"}",
                "/v1/responses" => {
                    object["type"] == "response.function_call_arguments.done"
                        && object["arguments"] == "{\"city\":\"Paris\"}"
                }
                _ => {
                    object["message"]["tool_calls"][0]["function"]["arguments"]
                        == serde_json::json!({ "city": "Paris" })
                }
            })
            .count();
        assert_eq!(calls, 1, "{route}: {objects:?}");
    }
    running.stop().await;
}

/// specs/0180 CAR-8 and CAR-9: with one call too many, and with the model
/// failing in what it writes after the last allowed one, every route sends
/// the allowed calls as an answer that ended in calls.
#[tokio::test]
async fn an_answer_with_a_call_too_many_ends_well_on_every_route() {
    let site = Site::prepare(true, |_| {});
    let mut answer = vec!["Let me look."];
    let allowed = anet_trust::ServeSettings::default().max_tool_calls as usize;
    let paris = "call:get_weather:{\"city\":\"Paris\"}";
    answer.extend(std::iter::repeat_n(paris, allowed + 2));
    let engine = StubEngine::writing_calls(answer, StubEnding::Interrupted);
    let running = Running::start(&site, engine).await;
    let paris_in = |text: &str| text.matches("Paris").count();
    for route in TOOL_ROUTES {
        let mut client = running.connect().await;
        let (status, whole) = client
            .json("POST", route, None, Some(tool_body(route, false)))
            .await;
        assert_eq!(status, 200, "{route}: {whole}");
        assert_eq!(paris_in(&whole.to_string()), allowed, "{route}: {whole}");
        let (status, _, bytes) = client
            .send("POST", route, None, Some(tool_body(route, true)))
            .await;
        assert_eq!(status, 200, "{route}");
        let streamed = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(!streamed.contains("error\":{"), "{route}: {streamed}");
        let (one_call, ending) = match route {
            "/v1/chat/completions" => ("\"name\":\"get_weather\"", "\"tool_calls\"}"),
            "/v1/messages" => ("\"type\":\"tool_use\"", "\"stop_reason\":\"tool_use\""),
            "/v1/responses" => (
                "\"type\":\"response.function_call_arguments.done\"",
                "\"type\":\"response.completed\"",
            ),
            _ => ("\"name\":\"get_weather\"", "\"done\":true"),
        };
        assert_eq!(
            streamed.matches(one_call).count(),
            allowed,
            "{route}: {streamed}"
        );
        assert!(streamed.contains(ending), "{route}: {streamed}");
    }
    running.stop().await;
}

/// specs/0170 TCL-4: the call that fails its check reaches no route.
#[tokio::test]
async fn a_call_with_arguments_its_schema_refuses_reaches_no_route() {
    let site = Site::prepare(true, |_| {});
    let answer = vec![
        "Let me look.",
        "call:get_weather:{\"town\":\"MARKER-5b1c\"}",
    ];
    let engine = StubEngine::writing_calls(answer, StubEnding::Done);
    let running = Running::start(&site, engine).await;
    for route in TOOL_ROUTES {
        let mut client = running.connect().await;
        let (status, _, whole) = client
            .send("POST", route, None, Some(tool_body(route, false)))
            .await;
        assert_eq!(status, 500, "{route}");
        let (_, _, streamed) = client
            .send("POST", route, None, Some(tool_body(route, true)))
            .await;
        for bytes in [whole, streamed] {
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(!text.contains("MARKER-5b1c"), "{route}: {text}");
            assert!(!text.contains("[DONE]"), "{route}: {text}");
        }
    }
    running.stop().await;
}

/// VEN-12 to VEN-14, VEN-16, VEN-17 on the stub engine: the rendered
/// conversation the engine receives, the answer shapes both ways, and the
/// refusals naming their field.
#[tokio::test]
async fn tool_requests_are_bounded_and_translated() {
    let site = Site::prepare(true, |_| {});
    let engine = StubEngine::new(vec![
        "{\"tool_calls\":[{\"name\":\"get_weather\",",
        "\"arguments\":{\"city\":\"Paris\"}}]}",
    ]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;

    let mut body = chat_body("Weather in Paris?");
    body["tools"] = weather_tools();
    body["messages"].as_array_mut().unwrap().push(serde_json::json!({
        "role": "assistant", "content": null,
        "tool_calls": [{ "id": "call_a", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Lyon\"}" } }]
    }));
    body["messages"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "role": "tool", "tool_call_id": "call_a", "content": "18 C"
        }));
    let (status, answer) = client
        .json("POST", "/v1/chat/completions", None, Some(body.clone()))
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        answer["choices"][0]["message"]["content"],
        serde_json::Value::Null
    );
    let call = &answer["choices"][0]["message"]["tool_calls"][0];
    assert!(call["id"].as_str().unwrap().starts_with("call_"), "{call}");
    assert_eq!(call["id"].as_str().unwrap().len(), 5 + 24);
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_weather");
    assert_eq!(call["function"]["arguments"], "{\"city\":\"Paris\"}");
    {
        let calls = engine.calls.lock().unwrap();
        let (conversation, options) = &calls[0];
        let system = conversation.system_prompt.as_deref().unwrap();
        assert!(
            system.starts_with("be brief\n\nYou can call these tools"),
            "{system}"
        );
        assert!(system.contains("\"get_weather\""), "{system}");
        assert_eq!(conversation.history.len(), 2);
        assert_eq!(conversation.history[0].content(), "Weather in Paris?");
        assert_eq!(
            conversation.history[1].content(),
            "{\"tool_calls\":[{\"id\":\"call_a\",\"name\":\"get_weather\",\"arguments\":{\"city\":\"Lyon\"}}]}"
        );
        assert_eq!(
            conversation.user_message,
            "{\"tool_responses\":[{\"tool_call_id\":\"call_a\",\"content\":\"18 C\"}]}"
        );
        assert!(options.sampler.grammar.is_some());
    }

    // Streamed: the role chunk, one delta per call, the finish chunk.
    let mut streamed = body.clone();
    streamed["stream"] = serde_json::Value::Bool(true);
    let (status, content_type, bytes) = client
        .send("POST", "/v1/chat/completions", None, Some(streamed))
        .await;
    assert_eq!(status, 200);
    assert!(
        content_type.starts_with("text/event-stream"),
        "{content_type}"
    );
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let frames: Vec<&str> = text
        .split("\n\n")
        .filter(|frame| frame.starts_with("data:"))
        .collect();
    assert_eq!(
        frames.last().map(|frame| frame.trim()),
        Some("data: [DONE]")
    );
    let chunks: Vec<serde_json::Value> = frames[..frames.len() - 1]
        .iter()
        .map(|frame| serde_json::from_str(frame.trim_start_matches("data:").trim()).unwrap())
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let delta = &chunks[1]["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(delta["index"], 0);
    assert_eq!(delta["function"]["name"], "get_weather");
    assert_eq!(delta["function"]["arguments"], "{\"city\":\"Paris\"}");
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(last["usage"]["completion_tokens"], 2);

    // With `tool_choice` none the engine sees the plain conversation.
    let mut none = chat_body("hi");
    none["tools"] = weather_tools();
    none["tool_choice"] = serde_json::json!("none");
    let (status, answer) = client
        .json("POST", "/v1/chat/completions", None, Some(none))
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");
    {
        let calls = engine.calls.lock().unwrap();
        let (conversation, options) = calls.last().unwrap();
        assert_eq!(conversation.system_prompt.as_deref(), Some("be brief"));
        assert!(options.sampler.grammar.is_none());
    }

    // The Messages route translates both ways (VEN-18).
    let (status, answer) = client
        .json(
            "POST",
            "/v1/messages",
            None,
            Some(serde_json::json!({
                "model": MODEL,
                "max_tokens": 16,
                "tools": [{ "name": "get_weather", "input_schema": { "type": "object", "properties": { "city": { "type": "string" } } } }],
                "tool_choice": { "type": "any" },
                "messages": [{ "role": "user", "content": "Weather in Paris?" }]
            })),
        )
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["stop_reason"], "tool_use");
    assert_eq!(answer["content"][0]["type"], "tool_use");
    assert!(
        answer["content"][0]["id"]
            .as_str()
            .unwrap()
            .starts_with("toolu_")
    );
    assert_eq!(answer["content"][0]["name"], "get_weather");
    assert_eq!(
        answer["content"][0]["input"],
        serde_json::json!({ "city": "Paris" })
    );

    // Every bound names its field and is recorded (VEN-13).
    let refused = |mut client: Client, body: serde_json::Value| async move {
        let (status, answer) = client
            .json("POST", "/v1/chat/completions", None, Some(body))
            .await;
        assert_eq!(status, 400, "{answer}");
        assert_eq!(answer["error"]["type"], "bound", "{answer}");
        answer["error"]["message"].as_str().unwrap().to_string()
    };
    let site_settings = anet_trust::ServeSettings::default();
    let mut many = Vec::new();
    for index in 0..=site_settings.max_tools {
        many.push(
            serde_json::json!({ "type": "function", "function": { "name": format!("t{index}") } }),
        );
    }
    let with = |tools: serde_json::Value, extra: serde_json::Value| {
        let mut body = chat_body("hi");
        body["tools"] = tools;
        if let Some(object) = extra.as_object() {
            for (key, value) in object {
                body[key] = value.clone();
            }
        }
        body
    };
    let cases = [
        (
            with(serde_json::Value::Array(many), serde_json::json!({})),
            "tools",
        ),
        (
            with(
                serde_json::json!([{ "type": "function", "function": { "name": "bad name" } }]),
                serde_json::json!({}),
            ),
            "tools",
        ),
        (
            with(
                serde_json::json!([weather_tools()[0], weather_tools()[0]]),
                serde_json::json!({}),
            ),
            "tools",
        ),
        (
            with(
                weather_tools(),
                serde_json::json!({ "tool_choice": { "type": "function", "function": { "name": "other" } } }),
            ),
            "tool_choice",
        ),
        (
            with(
                weather_tools(),
                serde_json::json!({ "response_format": { "type": "json_object" } }),
            ),
            "response_format",
        ),
    ];
    for (body, field) in cases {
        let message = refused(running.connect().await, body).await;
        assert!(message.contains(field), "{field}: {message}");
    }
    let mut deep_schema = serde_json::json!({ "type": "string" });
    for _ in 0..=site_settings.max_schema_depth {
        deep_schema = serde_json::json!({ "type": "object", "properties": { "a": deep_schema } });
    }
    let deep = with(
        serde_json::json!([{ "type": "function", "function": { "name": "deep", "parameters": deep_schema } }]),
        serde_json::json!({}),
    );
    assert!(
        refused(running.connect().await, deep)
            .await
            .contains("levels deep")
    );
    let mut orphan = chat_body("hi");
    orphan["messages"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({ "role": "tool", "content": "x" }));
    assert!(
        refused(running.connect().await, orphan)
            .await
            .contains("tool_call_id")
    );
    let mut unnamed_call = chat_body("hi");
    unnamed_call["messages"].as_array_mut().unwrap().insert(
        1,
        serde_json::json!({ "role": "assistant", "tool_calls": [{ "function": { "name": "x", "arguments": "{}" } }] }),
    );
    assert!(
        refused(running.connect().await, unnamed_call)
            .await
            .contains("has no id")
    );
    let refusals = site.events_named(&running.log, "request_refused");
    let fields: Vec<&str> = refusals
        .iter()
        .map(|event| event["fields"]["field"].as_str().unwrap())
        .collect();
    assert_eq!(
        fields,
        [
            "tools",
            "tools",
            "tools",
            "tool_choice",
            "response_format",
            "tools",
            "messages",
            "messages"
        ],
        "{refusals:?}"
    );
    running.stop().await;
}

/// VEN-26, VEN-27: every new route needs a session, and the routes that
/// need the decision loop say so when the service has none.
#[tokio::test]
async fn new_routes_need_a_session_and_name_what_is_missing() {
    let site = Site::prepare(false, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["hi"])).await;
    let mut client = running.connect().await;
    for (method, path) in [
        ("GET", "/v1/tasks"),
        ("POST", "/v1/tasks/sensor-pattern/load"),
        ("POST", "/v1/tasks/sensor-pattern/unload"),
        ("POST", "/v1/tasks/sensor-pattern/decisions"),
        ("GET", "/v1/tasks/sensor-pattern/decisions/abc/explanation"),
        ("POST", "/v1/tasks/sensor-pattern/decisions/abc/actions"),
        ("GET", "/v1/records"),
        ("GET", "/v1/settings"),
        ("PUT", "/v1/settings"),
        ("POST", "/v1/embeddings"),
    ] {
        let (status, body) = client.json(method, path, None, None).await;
        assert_eq!(status, 401, "{method} {path}: {body}");
    }
    running.stop().await;

    let site = Site::prepare(true, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["hi"])).await;
    let mut client = running.connect().await;
    let (status, body) = client.json("GET", "/v1/tasks", None, None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["data"], serde_json::json!([]));
    let (status, body) = client.json("POST", "/v1/tasks/nope/load", None, None).await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["type"], "unknown_task");
    let (status, body) = client.json("GET", "/v1/records", None, None).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "no_records");
    let (status, body) = client
        .json(
            "POST",
            "/v1/embeddings",
            None,
            Some(serde_json::json!({ "model": MODEL, "input": "x" })),
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "model_role");
    running.stop().await;
}

// ---------------------------------------------------------------- the network listener

const TLS_FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tls");

fn tls_fixture(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(TLS_FIXTURES).join(name)).unwrap()
}

fn network_config(key: &str) -> anet_serve::NetworkConfig {
    anet_serve::NetworkConfig {
        address: "127.0.0.1:0".parse().unwrap(),
        certificate_chain: tls_fixture("server.pem"),
        key: zeroize::Zeroizing::new(tls_fixture(key)),
        client_authority: None,
        reload_from: None,
    }
}

/// Starts a service with the network listener and answers its address,
/// read from the event it records (NET-5).
async fn start_networked(site: &Site) -> (Running, std::net::SocketAddr) {
    start_networked_with(site, None).await
}

async fn start_networked_with(
    site: &Site,
    client_authority: Option<Vec<u8>>,
) -> (Running, std::net::SocketAddr) {
    let mut network = network_config("server.key");
    network.client_authority = client_authority;
    start_networked_as(site, network).await
}

async fn start_networked_as(
    site: &Site,
    network: anet_serve::NetworkConfig,
) -> (Running, std::net::SocketAddr) {
    start_networked_on(site, network, StubEngine::new(vec!["ok"])).await
}

async fn start_networked_on(
    site: &Site,
    network: anet_serve::NetworkConfig,
    engine: Arc<StubEngine>,
) -> (Running, std::net::SocketAddr) {
    let mut config = site.config();
    config.network = Some(network);
    let service = Service::open_with(config, move |_| Ok(engine)).unwrap();
    let log = Arc::clone(&service.state().log);
    let access = Arc::clone(&service.state().access);
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(service.run(async move {
        let _ = shutdown_rx.await;
    }));
    let running = Running {
        log,
        access,
        shutdown: Some(shutdown_tx),
        task: Some(task),
        socket_path: site.socket_path.clone(),
    };
    for _ in 0..200 {
        if let Some(event) = site
            .events_named(&running.log, "network_listener_started")
            .first()
        {
            let address = event["fields"]["address"]
                .as_str()
                .unwrap()
                .parse()
                .unwrap();
            return (running, address);
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the network listener did not open");
}

async fn tls_connect(
    address: std::net::SocketAddr,
    versions: &[&'static tokio_rustls::rustls::SupportedProtocolVersion],
) -> std::io::Result<tokio_rustls::client::TlsStream<tokio::net::TcpStream>> {
    tls_connect_as(address, versions, None).await
}

/// A TLS connection that presents the fixture certificate and key named,
/// or none.
async fn tls_connect_as(
    address: std::net::SocketAddr,
    versions: &[&'static tokio_rustls::rustls::SupportedProtocolVersion],
    identity: Option<(&str, &str)>,
) -> std::io::Result<tokio_rustls::client::TlsStream<tokio::net::TcpStream>> {
    use tokio_rustls::rustls::pki_types::pem::PemObject;
    use tokio_rustls::rustls::pki_types::{CertificateDer, ServerName};
    let mut roots = tokio_rustls::rustls::RootCertStore::empty();
    for authority in ["ca.pem", "renewed-ca.pem"] {
        roots
            .add(CertificateDer::from_pem_slice(&tls_fixture(authority)).unwrap())
            .unwrap();
    }
    let provider = Arc::new(tokio_rustls::rustls::crypto::aws_lc_rs::default_provider());
    let config = tokio_rustls::rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(versions)
        .unwrap()
        .with_root_certificates(roots);
    let config = match identity {
        None => config.with_no_client_auth(),
        Some((certificate, key)) => {
            use tokio_rustls::rustls::pki_types::PrivateKeyDer;
            config
                .with_client_auth_cert(
                    vec![CertificateDer::from_pem_slice(&tls_fixture(certificate)).unwrap()],
                    PrivateKeyDer::from_pem_slice(&tls_fixture(key)).unwrap(),
                )
                .unwrap()
        }
    };
    let tcp = tokio::net::TcpStream::connect(address).await?;
    tokio_rustls::TlsConnector::from(Arc::new(config))
        .connect(ServerName::try_from("localhost").unwrap(), tcp)
        .await
}

/// NET-2, NET-3, NET-5: over TLS 1.3 only persons act, with the token
/// bound to its TLS connection; TLS 1.2 is refused and recorded; the
/// listener's opening is recorded with its certificate.
#[tokio::test(flavor = "multi_thread")]
async fn the_network_listener_serves_persons_over_tls_1_3_only() {
    let site = Site::prepare(true, |_| {});
    let (running, address) = start_networked(&site).await;
    let opened = site.events_named(&running.log, "network_listener_started");
    assert_eq!(
        opened[0]["fields"]["certificate"].as_str().unwrap().len(),
        64
    );

    let tls12 = tls_connect(address, &[&tokio_rustls::rustls::version::TLS12]).await;
    assert!(tls12.is_err(), "a TLS 1.2 client was accepted");

    let mut first = Client::over(
        tls_connect(address, &[&tokio_rustls::rustls::version::TLS13])
            .await
            .unwrap(),
    )
    .await;
    let (status, body) = first.json("GET", "/v1/models", None, None).await;
    assert_eq!(
        status, 401,
        "a network peer acted as the bound program: {body}"
    );
    let (status, body) = first.json("GET", "/v1/models", Some("local"), None).await;
    assert_eq!(status, 401, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown token"),
        "a placeholder key counted as none on the network: {body}"
    );
    let token = first.login("operator", PERSON_PASSWORD).await;
    let (status, body) = first.json("GET", "/v1/models", Some(&token), None).await;
    assert_eq!(status, 200, "{body}");
    // A browser session holds across connections from the same address
    // (specs/0042, CON-2), and never on the local socket.
    let mut second = Client::over(
        tls_connect(address, &[&tokio_rustls::rustls::version::TLS13])
            .await
            .unwrap(),
    )
    .await;
    let (status, _) = second.json("GET", "/v1/models", Some(&token), None).await;
    assert_eq!(status, 200);
    let mut local = running.connect().await;
    let (status, _) = local.json("GET", "/v1/models", Some(&token), None).await;
    assert_eq!(status, 401);

    // The local socket still serves the bound program.
    let (status, _) = local.json("GET", "/v1/models", None, None).await;
    assert_eq!(status, 200);

    tokio::time::sleep(Duration::from_millis(200)).await;
    let refused = site.events_named(&running.log, "peer_refused");
    assert!(
        refused.iter().any(|event| event["fields"]["error"]
            .as_str()
            .unwrap()
            .contains("127.0.0.1")),
        "{refused:?}"
    );
    running.stop().await;
}

/// specs/0120 LCS-34: a streamed answer counts among its session's requests
/// in flight until it has ended, and not only until its handler returned. A
/// browser session spans connections, so it can hold several streams open.
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_answer_is_in_flight_until_it_ends() {
    let site = Site::prepare(false, |fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.max_requests_per_session = 2;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let engine = StubEngine::ending_with(vec!["a"], StubEnding::Endless);
    let (running, address) = start_networked_on(&site, network_config("server.key"), engine).await;
    let connect = || async {
        Client::over(
            tls_connect(address, &[&tokio_rustls::rustls::version::TLS13])
                .await
                .unwrap(),
        )
        .await
    };
    let mut streaming = chat_body("go");
    streaming["stream"] = true.into();
    let mut first = connect().await;
    let token = first.login("operator", PERSON_PASSWORD).await;
    let bearer = format!("Bearer {token}");
    let authorization = [("authorization", bearer.as_str())];

    let first_stream = first
        .open(
            "POST",
            "/v1/chat/completions",
            &authorization,
            Some(streaming.clone()),
        )
        .await;
    assert_eq!(first_stream.status(), 200);
    let mut second = connect().await;
    let second_stream = second
        .open(
            "POST",
            "/v1/chat/completions",
            &authorization,
            Some(streaming.clone()),
        )
        .await;
    assert_eq!(second_stream.status(), 200);

    let mut third = connect().await;
    let (status, body) = third
        .json(
            "POST",
            "/v1/chat/completions",
            Some(&token),
            Some(streaming.clone()),
        )
        .await;
    assert_eq!(status, 429, "{body}");
    assert_eq!(body["error"]["type"], "too_many_in_flight", "{body}");

    // A stream whose reader left ends, and gives its place back.
    drop(first_stream);
    drop(first);
    let mut given_back = false;
    for _ in 0..200 {
        let mut probe = connect().await;
        let answer = probe
            .open(
                "POST",
                "/v1/chat/completions",
                &authorization,
                Some(streaming.clone()),
            )
            .await;
        if answer.status() == 200 {
            given_back = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        given_back,
        "the place of an ended stream was not given back"
    );
    drop(second_stream);
    drop(second);
    running.stop().await;
}

/// NET-4: connections over the bound are closed, and a peer that never
/// finishes its handshake is dropped after ten seconds.
#[tokio::test(flavor = "multi_thread")]
async fn the_network_listener_bounds_its_connections() {
    use tokio::io::AsyncReadExt;
    let site = Site::prepare(false, |fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.max_network_connections = 1;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let (running, address) = start_networked(&site).await;
    let mut silent = tokio::net::TcpStream::connect(address).await.unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        tls_connect(address, &[&tokio_rustls::rustls::version::TLS13])
            .await
            .is_err(),
        "a connection over the bound was served"
    );
    let started = std::time::Instant::now();
    let mut byte = [0u8; 1];
    let read = tokio::time::timeout(Duration::from_secs(15), silent.read(&mut byte))
        .await
        .expect("the silent peer was not dropped");
    assert!(matches!(read, Ok(0) | Err(_)));
    assert!(started.elapsed() >= Duration::from_secs(9));
    tls_connect(address, &[&tokio_rustls::rustls::version::TLS13])
        .await
        .expect("the place was not given back");
    running.stop().await;
}

/// NET-2: a key that does not match the certificate stops the start.
#[test]
fn a_mismatched_key_stops_the_start() {
    let site = Site::prepare(false, |_| {});
    let mut config = site.config();
    config.network = Some(network_config("other.key"));
    let Err(error) = Service::open(config) else {
        panic!("the service opened with a mismatched key");
    };
    assert!(error.to_string().contains("network listener"), "{error}");
}

/// specs/0120 LCS-26, LCS-27: a start that fails after `serve_started` stops
/// what it had started, removes its socket and records `serve_stopped`.
#[tokio::test]
async fn a_start_that_fails_after_serve_started_is_torn_down() {
    let site = Site::prepare(false, |_| {});
    let port_in_use = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut network = network_config("server.key");
    network.address = port_in_use.local_addr().unwrap();
    let mut config = site.config();
    config.network = Some(network);
    let engine = StubEngine::new(vec!["ok"]);
    let service = Service::open_with(config, move |_| Ok(engine)).unwrap();
    let log = Arc::clone(&service.state().log);

    let failed = service.run(std::future::pending::<()>()).await;

    assert!(
        matches!(failed, Err(anet_serve::ServeError::Listener(_))),
        "{failed:?}"
    );
    assert!(!site.socket_path.exists());
    assert_eq!(site.events_named(&log, "serve_started").len(), 1);
    assert_eq!(site.events_named(&log, "serve_stopped").len(), 1);
}

// ---------------------------------------------------------------- certificate reload

/// The certificate files of a running listener, replaced by rename as a
/// platform that renews them does (specs/0119).
#[cfg(unix)]
struct ReplaceableCertificate {
    directory: tempfile::TempDir,
}

#[cfg(unix)]
impl ReplaceableCertificate {
    const CHECK_EVERY: Duration = Duration::from_millis(100);

    fn holding(certificate: &str, key: &str) -> Self {
        let files = Self {
            directory: anet_test_support::private_temp_dir(),
        };
        files.replace_key(&tls_fixture(key), 0o600);
        files.replace_certificate(&tls_fixture(certificate));
        files
    }

    fn certificate_path(&self) -> PathBuf {
        self.directory.path().join("server.pem")
    }

    fn key_path(&self) -> PathBuf {
        self.directory.path().join("server.key")
    }

    fn replace_certificate(&self, bytes: &[u8]) {
        Self::replace(&self.certificate_path(), bytes, 0o600);
    }

    fn replace_key(&self, bytes: &[u8], mode: u32) {
        Self::replace(&self.key_path(), bytes, mode);
    }

    fn replace(path: &Path, bytes: &[u8], mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        let incoming = path.with_extension("incoming");
        std::fs::write(&incoming, bytes).unwrap();
        std::fs::set_permissions(&incoming, std::fs::Permissions::from_mode(mode)).unwrap();
        std::fs::rename(&incoming, path).unwrap();
    }

    fn network_config(&self) -> anet_serve::NetworkConfig {
        anet_serve::NetworkConfig {
            address: "127.0.0.1:0".parse().unwrap(),
            certificate_chain: std::fs::read(self.certificate_path()).unwrap(),
            key: zeroize::Zeroizing::new(std::fs::read(self.key_path()).unwrap()),
            client_authority: None,
            reload_from: Some(anet_serve::CertificateFiles {
                certificate_chain: self.certificate_path(),
                key: self.key_path(),
                check_every: Self::CHECK_EVERY,
            }),
        }
    }
}

#[cfg(unix)]
fn fixture_leaf_digest(name: &str) -> String {
    use tokio_rustls::rustls::pki_types::CertificateDer;
    use tokio_rustls::rustls::pki_types::pem::PemObject;
    let leaf = CertificateDer::from_pem_slice(&tls_fixture(name)).unwrap();
    anet_trust::Sha256Digest::of_bytes(&leaf).to_string()
}

/// The SHA-256 of the leaf certificate a new connection is shown.
#[cfg(unix)]
async fn presented_leaf_digest(address: std::net::SocketAddr) -> String {
    let connection = tls_connect(address, &[&tokio_rustls::rustls::version::TLS13])
        .await
        .unwrap();
    let leaf = &connection.get_ref().1.peer_certificates().unwrap()[0];
    anet_trust::Sha256Digest::of_bytes(leaf).to_string()
}

#[cfg(unix)]
async fn wait_for_presented_leaf(address: std::net::SocketAddr, digest: &str) {
    for _ in 0..100 {
        if presented_leaf_digest(address).await == digest {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("no new connection was shown the certificate {digest}");
}

#[cfg(unix)]
async fn wait_for_events(
    site: &Site,
    log: &SecurityLog,
    name: &str,
    count: usize,
) -> Vec<serde_json::Value> {
    for _ in 0..100 {
        let events = site.events_named(log, name);
        if events.len() >= count {
            return events;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("fewer than {count} {name} events were recorded");
}

/// CRL-1, CRL-2: a certificate and key renamed into place serve every new
/// connection, an open connection keeps its session, and the reload is
/// recorded with the new leaf. Unchanged files record nothing.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_replaced_certificate_serves_new_connections_and_keeps_open_ones() {
    let site = Site::prepare(true, |_| {});
    let files = ReplaceableCertificate::holding("server.pem", "server.key");
    let (running, address) = start_networked_as(&site, files.network_config()).await;
    let mut held = Client::over(
        tls_connect(address, &[&tokio_rustls::rustls::version::TLS13])
            .await
            .unwrap(),
    )
    .await;
    let token = held.login("operator", PERSON_PASSWORD).await;

    tokio::time::sleep(ReplaceableCertificate::CHECK_EVERY * 4).await;
    assert_eq!(
        presented_leaf_digest(address).await,
        fixture_leaf_digest("server.pem")
    );
    for event in [
        "network_certificate_reloaded",
        "network_certificate_refused",
    ] {
        let recorded = site.events_named(&running.log, event);
        assert!(recorded.is_empty(), "unchanged files gave {recorded:?}");
    }

    files.replace_key(&tls_fixture("renewed-server.key"), 0o600);
    files.replace_certificate(&tls_fixture("renewed-server.pem"));
    let renewed = fixture_leaf_digest("renewed-server.pem");
    wait_for_presented_leaf(address, &renewed).await;

    let (status, body) = held.json("GET", "/v1/models", Some(&token), None).await;
    assert_eq!(status, 200, "the open connection lost its session: {body}");
    let reloaded = wait_for_events(&site, &running.log, "network_certificate_reloaded", 1).await;
    assert_eq!(reloaded.len(), 1, "{reloaded:?}");
    assert_eq!(reloaded[0]["fields"]["certificate"], renewed);
    running.stop().await;
}

/// CRL-3, CRL-4: a key others can read, a certificate that is not PEM and
/// a certificate caught without its key are each refused and recorded once
/// with the reason, new connections keep the certificate in use, and the
/// matching key arriving is loaded at the next check.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_bad_replacement_is_refused_and_the_listener_keeps_its_certificate() {
    let site = Site::prepare(true, |_| {});
    let files = ReplaceableCertificate::holding("server.pem", "server.key");
    let (running, address) = start_networked_as(&site, files.network_config()).await;
    let in_use = fixture_leaf_digest("server.pem");
    let refusal_reasons = async |count: usize| -> Vec<String> {
        wait_for_events(&site, &running.log, "network_certificate_refused", count)
            .await
            .iter()
            .map(|event| event["fields"]["reason"].as_str().unwrap().to_string())
            .collect()
    };

    files.replace_key(&tls_fixture("server.key"), 0o644);
    let reasons = refusal_reasons(1).await;
    assert!(reasons[0].contains("readable by it alone"), "{reasons:?}");
    assert_eq!(presented_leaf_digest(address).await, in_use);

    files.replace_key(&tls_fixture("server.key"), 0o600);
    files.replace_certificate(b"not a certificate");
    let reasons = refusal_reasons(2).await;
    assert!(reasons[1].contains("no certificate"), "{reasons:?}");
    assert_eq!(presented_leaf_digest(address).await, in_use);

    files.replace_certificate(&tls_fixture("renewed-server.pem"));
    let reasons = refusal_reasons(3).await;
    assert!(
        reasons[2].contains("do not form a server identity"),
        "{reasons:?}"
    );
    // The files stay as they are over several checks and are recorded once.
    tokio::time::sleep(ReplaceableCertificate::CHECK_EVERY * 4).await;
    assert_eq!(refusal_reasons(3).await.len(), 3);
    assert_eq!(presented_leaf_digest(address).await, in_use);
    assert!(
        site.events_named(&running.log, "network_certificate_reloaded")
            .is_empty()
    );

    files.replace_key(&tls_fixture("renewed-server.key"), 0o600);
    let renewed = fixture_leaf_digest("renewed-server.pem");
    wait_for_presented_leaf(address, &renewed).await;
    let reloaded = wait_for_events(&site, &running.log, "network_certificate_reloaded", 1).await;
    assert_eq!(reloaded[0]["fields"]["certificate"], renewed);
    for reason in refusal_reasons(3).await {
        assert!(!reason.contains("BEGIN"), "a refusal carries file content");
    }
    running.stop().await;
}

/// NET-3: no binding may name a network peer.
#[test]
fn no_binding_names_a_network_peer() {
    let workspace = anet_test_support::private_temp_dir();
    let access = workspace.path().join("access");
    let log_directory = workspace.path().join("log");
    for directory in [&access, &log_directory] {
        private_directory(directory);
    }
    let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
    let fixture = AccessFixture::create(&access, log, site_key());
    let refused = fixture.control.set_binding(
        &fixture.security_admin,
        Binding {
            principal: "vendor-product".to_string(),
            account: anet_trust::PeerAccount::Network {
                address: "192.0.2.1:5000".to_string(),
            },
            executable_sha256: None,
        },
    );
    assert!(
        matches!(
            refused,
            Err(anet_trust::errors::AccessError::NetworkBinding)
        ),
        "{refused:?}"
    );
}

// ------------------------------------------------- programs by client certificate

fn client_authority_digest() -> anet_trust::Sha256Digest {
    anet_trust::client_authority_digest(&tls_fixture("client-authority.pem")).unwrap()
}

fn bind_client_authority(fixture: &AccessFixture) {
    fixture
        .control
        .set_binding(
            &fixture.security_admin,
            Binding {
                principal: "vendor-product".to_string(),
                account: anet_trust::PeerAccount::ClientAuthority {
                    authority: client_authority_digest(),
                },
                executable_sha256: None,
            },
        )
        .unwrap();
}

async fn program_client(address: std::net::SocketAddr, certificate: &str, key: &str) -> Client {
    Client::over(
        tls_connect_as(
            address,
            &[&tokio_rustls::rustls::version::TLS13],
            Some((certificate, key)),
        )
        .await
        .unwrap(),
    )
    .await
}

/// A TLS 1.3 server checks the client's certificate after the client's side
/// of the handshake is done, so a refused certificate shows on the first
/// request, never as an answer.
async fn assert_certificate_refused(address: std::net::SocketAddr, certificate: &str, key: &str) {
    let Ok(stream) = tls_connect_as(
        address,
        &[&tokio_rustls::rustls::version::TLS13],
        Some((certificate, key)),
    )
    .await
    else {
        return;
    };
    let (mut sender, connection) = http1::handshake(TokioIo::new(stream)).await.unwrap();
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let request = hyper::Request::get("/health")
        .header("host", "anet")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let answered = sender.send_request(request).await;
    assert!(
        answered.is_err(),
        "the certificate {certificate} was answered: {:?}",
        answered.map(|response| response.status())
    );
}

/// specs/0118, PCC-1, PCC-3, PCC-4, PCC-7, PCC-8: a certificate from the
/// bound authority is that program for the life of its connection, with
/// one login recorded with the authority and the pseudonymised address;
/// other certificates fail the handshake; connections without one are
/// unchanged.
#[tokio::test(flavor = "multi_thread")]
async fn a_bound_client_certificate_is_its_program() {
    let site = Site::prepare(false, bind_client_authority);
    let (running, address) =
        start_networked_with(&site, Some(tls_fixture("client-authority.pem"))).await;
    let digest = client_authority_digest().to_string();
    let opened = site.events_named(&running.log, "network_listener_started");
    assert_eq!(opened[0]["fields"]["client_authority"], digest.as_str());

    let mut program = program_client(address, "program.pem", "program.key").await;
    for _ in 0..3 {
        let (status, body) = program.json("GET", "/v1/models", None, None).await;
        assert_eq!(status, 200, "{body}");
    }
    let logins: Vec<_> = site
        .events_named(&running.log, "login_succeeded")
        .into_iter()
        .filter(|event| event["fields"]["authority"] == digest.as_str())
        .collect();
    assert_eq!(
        logins.len(),
        1,
        "one session for the connection: {logins:?}"
    );
    assert_eq!(logins[0]["fields"]["kind"], "program");
    let address_pseudonym = logins[0]["fields"]["address"].as_str().unwrap();
    assert_eq!(address_pseudonym.len(), 64);
    assert!(!address_pseudonym.contains("127.0.0.1"));
    let session = logins[0]["fields"]["session"].as_str().unwrap().to_string();

    let mut person = Client::over(
        tls_connect(address, &[&tokio_rustls::rustls::version::TLS13])
            .await
            .unwrap(),
    )
    .await;
    let (status, body) = person.json("GET", "/v1/models", None, None).await;
    assert_eq!(
        status, 401,
        "a connection without a certificate acted: {body}"
    );
    let token = person.login("operator", PERSON_PASSWORD).await;
    let (status, body) = person.json("GET", "/v1/models", Some(&token), None).await;
    assert_eq!(status, 200, "{body}");

    assert_certificate_refused(address, "stranger.pem", "stranger.key").await;
    assert_certificate_refused(
        address,
        "program-server-usage.pem",
        "program-server-usage.key",
    )
    .await;

    drop(program);
    let mut ended = false;
    for _ in 0..200 {
        ended = site
            .events_named(&running.log, "session_ended")
            .iter()
            .any(|event| event["fields"]["session"] == session.as_str());
        if ended {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(ended, "closing the connection did not end its session");
    running.stop().await;
}

/// specs/0118, PCC-3: only a SecurityAdmin binds a client authority, only to
/// a program, and can remove it again.
#[test]
fn client_authority_bindings_are_for_programs_set_by_security_admins() {
    let workspace = anet_test_support::private_temp_dir();
    let access = workspace.path().join("access");
    let log_directory = workspace.path().join("log");
    for directory in [&access, &log_directory] {
        private_directory(directory);
    }
    let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
    let fixture = AccessFixture::create(&access, log, site_key());
    let account = anet_trust::PeerAccount::ClientAuthority {
        authority: client_authority_digest(),
    };
    let binding = |principal: &str| Binding {
        principal: principal.to_string(),
        account: account.clone(),
        executable_sha256: None,
    };
    let by_operator = fixture
        .control
        .set_binding(&fixture.operator, binding("vendor-product"));
    assert!(
        matches!(
            by_operator,
            Err(anet_trust::errors::AccessError::Refused { .. })
        ),
        "{by_operator:?}"
    );
    let to_person = fixture
        .control
        .set_binding(&fixture.security_admin, binding("operator"));
    assert!(
        matches!(
            to_person,
            Err(anet_trust::errors::AccessError::NotAProgram(_))
        ),
        "{to_person:?}"
    );
    bind_client_authority(&fixture);
    let bound = fixture.control.bindings(&fixture.security_admin).unwrap();
    assert!(bound.iter().any(|binding| binding.account == account));
    fixture
        .control
        .remove_binding(&fixture.security_admin, &account)
        .unwrap();
    assert!(fixture.control.peer_binding(&account).is_none());
}

/// specs/0118, PCC-5: a verified certificate whose authority no binding
/// names is refused on every request and recorded once per connection.
#[tokio::test(flavor = "multi_thread")]
async fn an_unbound_client_authority_is_refused_once_per_connection() {
    let site = Site::prepare(false, |_| {});
    let (running, address) =
        start_networked_with(&site, Some(tls_fixture("client-authority.pem"))).await;
    let mut program = program_client(address, "program.pem", "program.key").await;
    for _ in 0..2 {
        let (status, body) = program.json("GET", "/v1/models", None, None).await;
        assert_eq!(status, 401, "{body}");
        assert_eq!(body["error"]["type"], "unbound_certificate");
    }
    let refused: Vec<_> = site
        .events_named(&running.log, "login_refused")
        .into_iter()
        .filter(|event| event["fields"]["reason"] == "unbound certificate")
        .collect();
    assert_eq!(refused.len(), 1, "{refused:?}");
    running.stop().await;
}

/// specs/0118, PCC-6: a bound connection that also sends a token acts as
/// neither identity.
#[tokio::test(flavor = "multi_thread")]
async fn a_bound_connection_may_not_carry_a_token() {
    let site = Site::prepare(false, bind_client_authority);
    let (running, address) =
        start_networked_with(&site, Some(tls_fixture("client-authority.pem"))).await;
    let mut program = program_client(address, "program.pem", "program.key").await;
    for header in [
        ("authorization", "Bearer something"),
        ("x-api-key", "something"),
    ] {
        let (status, _, bytes) = program
            .send_with_headers("GET", "/v1/models", &[header], None)
            .await;
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(status, 400, "{body}");
        assert_eq!(body["error"]["type"], "ambiguous_identity");
    }
    let refused: Vec<_> = site
        .events_named(&running.log, "request_refused")
        .into_iter()
        .filter(|event| event["fields"]["reason"] == "ambiguous_identity")
        .collect();
    assert_eq!(refused.len(), 2, "{refused:?}");
    assert!(
        site.events_named(&running.log, "login_succeeded")
            .iter()
            .all(|event| event["fields"]["authority"].is_null()),
        "a request with a token logged the program in"
    );
    running.stop().await;
}

/// specs/0118, PCC-10: a bound program's request ID is recorded with its
/// request; a malformed one is refused; a person's is not recorded.
#[tokio::test(flavor = "multi_thread")]
async fn a_bound_programs_request_id_is_recorded() {
    let site = Site::prepare(false, bind_client_authority);
    let (running, address) =
        start_networked_with(&site, Some(tls_fixture("client-authority.pem"))).await;
    let mut program = program_client(address, "program.pem", "program.key").await;
    let (status, _, _) = program
        .send_with_headers("GET", "/v1/models", &[("x-request-id", "req-0001")], None)
        .await;
    assert_eq!(status, 200);
    let too_long = "a".repeat(129);
    for malformed in [too_long.as_str(), "has space"] {
        let (status, _, bytes) = program
            .send_with_headers("GET", "/v1/models", &[("x-request-id", malformed)], None)
            .await;
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(status, 400, "{body}");
        assert_eq!(body["error"]["type"], "malformed");
    }
    let mut person = Client::over(
        tls_connect(address, &[&tokio_rustls::rustls::version::TLS13])
            .await
            .unwrap(),
    )
    .await;
    let token = person.login("operator", PERSON_PASSWORD).await;
    let bearer = format!("Bearer {token}");
    let (status, _, _) = person
        .send_with_headers(
            "GET",
            "/v1/models",
            &[
                ("authorization", bearer.as_str()),
                ("x-request-id", "person-1"),
            ],
            None,
        )
        .await;
    assert_eq!(status, 200);

    let recorded = site.events_named(&running.log, "program_request");
    assert_eq!(recorded.len(), 1, "{recorded:?}");
    assert_eq!(recorded[0]["fields"]["request_id"], "req-0001");
    assert_eq!(recorded[0]["fields"]["path"], "/v1/models");
    assert_eq!(recorded[0]["fields"]["method"], "GET");
    running.stop().await;
}

/// CON-1, CON-2, CON-3, CON-5: the console's files with their headers; the
/// browser session's cookie, accepted alone and cleared at logout; a cookie
/// request that changes something needs the request header; a person
/// changes their own password.
#[tokio::test(flavor = "multi_thread")]
async fn the_console_and_its_browser_session() {
    let site = Site::prepare(false, |_| {});
    let console = anet_test_support::private_temp_dir();
    std::fs::create_dir(console.path().join("assets")).unwrap();
    std::fs::write(console.path().join("index.html"), b"<html>console</html>").unwrap();
    std::fs::write(console.path().join("assets/app.js"), b"run()").unwrap();
    let mut config = site.config();
    config.network = Some(network_config("server.key"));
    config.console = Some(console.path().to_path_buf());
    let engine = StubEngine::new(vec!["ok"]);
    let service = Service::open_with(config, move |_| Ok(engine)).unwrap();
    let log = Arc::clone(&service.state().log);
    let access = Arc::clone(&service.state().access);
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(service.run(async move {
        let _ = shutdown_rx.await;
    }));
    let running = Running {
        log,
        access,
        shutdown: Some(shutdown_tx),
        task: Some(task),
        socket_path: site.socket_path.clone(),
    };
    let mut address = None;
    for _ in 0..200 {
        if let Some(event) = site
            .events_named(&running.log, "network_listener_started")
            .first()
        {
            address = Some(
                event["fields"]["address"]
                    .as_str()
                    .unwrap()
                    .parse()
                    .unwrap(),
            );
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let address: std::net::SocketAddr = address.expect("the network listener did not open");
    const TLS13: &[&tokio_rustls::rustls::SupportedProtocolVersion] =
        &[&tokio_rustls::rustls::version::TLS13];
    let tls = || tls_connect(address, TLS13);
    let mut browser = Client::over(tls().await.unwrap()).await;

    let (status, content_type, body) = browser.send("GET", "/console/", None, None).await;
    assert_eq!(
        (status, content_type.as_str(), body.as_ref()),
        (
            200,
            "text/html; charset=utf-8",
            &b"<html>console</html>"[..]
        )
    );
    let (status, content_type, _) = browser
        .send("GET", "/console/assets/app.js", None, None)
        .await;
    assert_eq!(
        (status, content_type.as_str()),
        (200, "text/javascript; charset=utf-8")
    );
    for refused in [
        "/console/../index.html",
        "/console/assets",
        "/console/missing.js",
    ] {
        let (status, _, _) = browser.send("GET", refused, None, None).await;
        assert_eq!(status, 404, "{refused}");
    }

    // The login sets the cookie; the cookie alone then authenticates.
    let login = serde_json::json!({ "name": "operator", "password": PERSON_PASSWORD });
    let mut request = hyper::Request::builder()
        .method("POST")
        .uri("/v1/login")
        .header("host", "anet")
        .header("content-type", "application/json");
    request = request.header("x-anet-request", "1");
    browser.sender.ready().await.unwrap();
    let response = browser
        .sender
        .send_request(
            request
                .body(Full::new(Bytes::from(login.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    let cookie = response.headers()["set-cookie"]
        .to_str()
        .unwrap()
        .to_string();
    for attribute in [
        "anet_session=",
        "HttpOnly",
        "Secure",
        "SameSite=Strict",
        "Path=/",
    ] {
        assert!(cookie.contains(attribute), "{cookie}");
    }
    let pair = cookie.split(';').next().unwrap().to_string();
    let _ = response.into_body().collect().await.unwrap();
    let mut other = Client::over(tls().await.unwrap()).await;
    let (status, _, _) = other
        .send_with_headers("GET", "/v1/models", &[("cookie", &pair)], None)
        .await;
    assert_eq!(status, 200);

    // A change by cookie needs the request header (CON-3).
    let change = serde_json::json!({ "current_password": PERSON_PASSWORD, "new_password": "a new passphrase 5 for the console" });
    let (status, _, _) = other
        .send_with_headers(
            "POST",
            "/v1/password",
            &[("cookie", &pair)],
            Some(change.clone()),
        )
        .await;
    assert_eq!(status, 403);
    assert!(
        site.events_named(&running.log, "request_refused")
            .iter()
            .any(|event| event["fields"]["reason"] == "cross_site_request")
    );
    // specs/0150, MET-3: a request a layer refuses before its route is
    // still counted under the route's template.
    let (status, _, page) = other
        .send_with_headers("GET", "/metrics", &[("cookie", &pair)], None)
        .await;
    assert_eq!(status, 200);
    let page = String::from_utf8(page.to_vec()).unwrap();
    assert!(
        page.contains("anet_requests_total{route=\"/v1/password\",status=\"403\"} 1\n"),
        "{page}"
    );
    let (status, _, body) = other
        .send_with_headers(
            "POST",
            "/v1/password",
            &[("cookie", &pair), ("x-anet-request", "1")],
            Some(change),
        )
        .await;
    assert_eq!(status, 204, "{}", String::from_utf8_lossy(&body));

    // specs/0165, OWN-8: accounts are not managed over the network.
    for (method, path) in [
        ("GET", "/v1/people"),
        ("POST", "/v1/people"),
        ("PUT", "/v1/people/operator/roles"),
        ("DELETE", "/v1/people/operator"),
        ("GET", "/v1/programs"),
        ("POST", "/v1/programs"),
        ("DELETE", "/v1/programs/vendor-product"),
    ] {
        let (status, _, body) = other
            .send_with_headers(
                method,
                path,
                &[("cookie", &pair), ("x-anet-request", "1")],
                None,
            )
            .await;
        let body = String::from_utf8_lossy(&body).into_owned();
        assert_eq!(status, 403, "{method} {path}: {body}");
        assert!(body.contains("anet person"), "{method} {path}: {body}");
    }

    // Logout clears the cookie and ends the session.
    let (status, _, _) = other
        .send_with_headers(
            "POST",
            "/v1/logout",
            &[("cookie", &pair), ("x-anet-request", "1")],
            None,
        )
        .await;
    assert_eq!(status, 204);
    let (status, _, _) = browser
        .send_with_headers("GET", "/v1/models", &[("cookie", &pair)], None)
        .await;
    assert_eq!(status, 401);
    let mut again = Client::over(tls().await.unwrap()).await;
    again
        .login("operator", "a new passphrase 5 for the console")
        .await;
    running.stop().await;
}

/// specs/0150, MET-1 to MET-4 and MET-8: the page answers an allowed caller
/// in the text format, counts each request under its route's template and
/// status, counts a chat answer's tokens and its first token by model, and
/// never makes a label of a model the store does not hold; a caller the
/// site does not know is refused.
#[tokio::test]
async fn the_metrics_page_counts_requests_and_tokens() {
    let unknown_site = Site::prepare(false, |_| {});
    let unknown = Running::start(&unknown_site, StubEngine::new(vec!["x"])).await;
    let mut stranger = unknown.connect().await;
    let (status, _, _) = stranger.send("GET", "/metrics", None, None).await;
    assert_eq!(status, 401);
    unknown.stop().await;

    let site = Site::prepare(true, |_| {});
    let running = Running::start(&site, StubEngine::new(vec!["a", "b"])).await;
    let mut client = running.connect().await;
    let (status, body) = client
        .json("POST", "/v1/chat/completions", None, Some(chat_body("hi")))
        .await;
    assert_eq!(status, 200, "{body}");
    let mut not_held = chat_body("hi");
    not_held["model"] = serde_json::json!("not-in-the-store");
    let (status, _) = client
        .json("POST", "/v1/chat/completions", None, Some(not_held))
        .await;
    assert_ne!(status, 200);
    let (status, _) = client
        .json(
            "GET",
            "/v1/tasks/anything/decisions/7/explanation",
            None,
            None,
        )
        .await;
    assert_ne!(status, 200);
    let (status, _) = client.json("GET", "/v1/nothing", None, None).await;
    assert_eq!(status, 404);

    let (status, content_type, page) = client.send("GET", "/metrics", None, None).await;
    assert_eq!(status, 200);
    assert_eq!(content_type, anet_serve::metrics::CONTENT_TYPE);
    let page = String::from_utf8(page.to_vec()).unwrap();
    assert!(
        page.contains("anet_requests_total{route=\"/v1/chat/completions\",status=\"200\"} 1\n"),
        "{page}"
    );
    assert!(
        page.contains("route=\"/v1/tasks/{task}/decisions/{id}/explanation\""),
        "{page}"
    );
    assert!(
        !page.contains("anything"),
        "a path's values never become labels"
    );
    assert!(
        page.contains("anet_requests_total{route=\"unmatched\",status=\"404\"} 1\n"),
        "{page}"
    );
    assert!(
        page.contains(&format!(
            "anet_completion_tokens_total{{model=\"{MODEL}\"}} 2\n"
        )),
        "{page}"
    );
    assert!(
        page.contains(&format!(
            "anet_prompt_tokens_total{{model=\"{MODEL}\"}} {STUB_PROMPT_TOKENS}\n"
        )),
        "{page}"
    );
    assert!(
        page.contains(&format!(
            "anet_time_to_first_token_seconds_count{{model=\"{MODEL}\"}} 1\n"
        )),
        "{page}"
    );
    assert!(!page.contains("not-in-the-store"), "{page}");
    running.stop().await;
}

/// specs/0180 CAR-6: more than the limit is answered with the limit, on
/// every chat route, and a Responses answer says which one held.
#[tokio::test]
async fn an_answer_limit_above_the_sites_is_lowered_on_every_route() {
    const MOST: u32 = 3;
    let site = Site::prepare(true, |fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.max_response_tokens = MOST;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let engine = StubEngine::new(vec!["one", " two", " three"]);
    let running = Running::start(&site, engine.clone()).await;
    let mut client = running.connect().await;
    let messages = serde_json::json!([{ "role": "user", "content": "hi" }]);
    let far_more = 1_000_000;
    for (path, body, where_it_ended, how_it_ended) in [
        (
            "/v1/chat/completions",
            serde_json::json!({ "model": MODEL, "messages": messages, "max_completion_tokens": far_more }),
            "/choices/0/finish_reason",
            "length",
        ),
        (
            "/v1/messages",
            serde_json::json!({ "model": MODEL, "messages": messages, "max_tokens": far_more }),
            "/stop_reason",
            "max_tokens",
        ),
        (
            "/v1/responses",
            serde_json::json!({ "model": MODEL, "input": "hi", "max_output_tokens": far_more }),
            "/incomplete_details/reason",
            "max_output_tokens",
        ),
        (
            "/api/chat",
            serde_json::json!({
                "model": MODEL, "messages": messages, "stream": false,
                "options": { "num_predict": far_more }
            }),
            "/done_reason",
            "length",
        ),
    ] {
        let (status, answer) = client.json("POST", path, None, Some(body)).await;
        assert_eq!(status, 200, "{path}: {answer}");
        assert_eq!(
            answer.pointer(where_it_ended),
            Some(&serde_json::json!(how_it_ended)),
            "{path}: {answer}"
        );
        if path == "/v1/responses" {
            assert_eq!(answer["max_output_tokens"], MOST);
        }
    }
    for (_, options) in engine.calls.lock().unwrap().iter() {
        assert_eq!(options.max_tokens.get(), MOST);
    }
    running.stop().await;
}

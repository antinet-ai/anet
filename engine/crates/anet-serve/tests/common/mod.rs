//! Shared helpers of the service tests that run on real models
//! (specs/0023): a running service on a signed site, one HTTP/1.1
//! connection with an optional person login, the log's events and the
//! import of further signed bundles into the site.
#![allow(dead_code)]

#[cfg(target_os = "linux")]
pub mod card;
pub mod changes;
pub mod connected_site;
pub mod embedding_site;
pub mod rerank_site;
pub mod scripted_engine;
pub mod sdk;

use anet_serve::{ServeConfig, Service, TaskRegistry, WorkerConfig};
use anet_test_support::projectors::SmallProjector;
use anet_test_support::{PERSON_PASSWORD, SignedModelSite as Site};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{Password, SecurityLog, security_log};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

pub fn config(site: &Site, memory_bytes: u64) -> ServeConfig {
    ServeConfig {
        listener_path: site.socket_path.clone(),
        store_root: site.store_root.clone(),
        access_directory: site.access_directory.clone(),
        security_log_directory: site.log_directory.clone(),
        records_directory: None,
        site_key: Site::site_key(),
        vendor_anchors: vec![site.vendor_anchor()],
        memory_bytes,
        threads: NonZeroU32::new(2).unwrap(),
        tasks: TaskRegistry::new(),
        worker: engine_under_test(),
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
    }
}

/// The engine the suites run on (specs/0028, WRK-6): the in-process one,
/// or the worker process when `ANET_TEST_ENGINE` is `worker`.
/// `ANET_TEST_WORKER_CGROUP` then names a delegated cgroup directory to
/// cap the worker under (WRK-12).
pub fn engine_under_test() -> Option<WorkerConfig> {
    match std::env::var("ANET_TEST_ENGINE").as_deref() {
        Ok("worker") => Some(WorkerConfig {
            executable: PathBuf::from(env!("CARGO_BIN_EXE_anet-worker")),
            cgroup_directory: std::env::var_os("ANET_TEST_WORKER_CGROUP").map(PathBuf::from),
        }),
        Ok("in-process") | Err(std::env::VarError::NotPresent) => None,
        other => panic!("ANET_TEST_ENGINE must be `worker` or `in-process`, not {other:?}"),
    }
}

pub struct Running {
    pub log: Arc<SecurityLog>,
    pub engine: Arc<dyn anet_serve::engine::Engine>,
    pub socket_path: PathBuf,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<Result<(), anet_serve::ServeError>>>,
}

impl Running {
    pub async fn start(config: ServeConfig) -> Self {
        let socket_path = config.listener_path.clone();
        Self::run(Service::open(config).unwrap(), socket_path).await
    }

    pub async fn run(service: Service, socket_path: PathBuf) -> Self {
        let log = Arc::clone(&service.state().log);
        let engine = Arc::clone(&service.state().engine);
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(service.run(async move {
            let _ = shutdown_rx.await;
        }));
        for _ in 0..200 {
            if anet_test_support::listener_ready(&socket_path) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            anet_test_support::listener_ready(&socket_path),
            "the service did not bind its socket"
        );
        // The socket is there a moment before it takes connections.
        while anet_test_support::connect_local(&socket_path)
            .await
            .is_err()
        {
            assert!(!task.is_finished(), "the service ended while it started");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        Self {
            log,
            engine,
            socket_path,
            shutdown: Some(shutdown_tx),
            task: Some(task),
        }
    }

    pub async fn connect(&self) -> Connection {
        Connection::open(&self.socket_path).await
    }

    pub async fn stop(mut self) {
        let _ = self.shutdown.take().unwrap().send(());
        self.task.take().unwrap().await.unwrap().unwrap();
    }
}

/// Every record of the site's log so far.
pub fn records(site: &Site, log: &SecurityLog) -> Vec<serde_json::Value> {
    let head = log.head().unwrap();
    let mut exported = Vec::new();
    security_log::export_records(&site.log_directory, 1, head.seq, &mut exported).unwrap();
    exported
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).unwrap())
        .collect()
}

pub fn events_named(site: &Site, log: &SecurityLog, name: &str) -> Vec<serde_json::Value> {
    records(site, log)
        .into_iter()
        .filter(|record| record["event"] == name)
        .collect()
}

/// One HTTP/1.1 connection, kept open so a person's token stays valid on
/// it (SRV-6).
pub struct Connection {
    sender: http1::SendRequest<Full<Bytes>>,
    token: Option<String>,
    _task: tokio::task::JoinHandle<()>,
}

impl Connection {
    pub async fn open(socket_path: &Path) -> Self {
        let stream = anet_test_support::connect_local(socket_path).await.unwrap();
        let (sender, connection) = http1::handshake(TokioIo::new(stream)).await.unwrap();
        let task = tokio::spawn(async move {
            let _ = connection.await;
        });
        Self {
            sender,
            token: None,
            _task: task,
        }
    }

    /// Logs the person in on this connection; later requests carry the
    /// token.
    pub async fn login(&mut self, name: &str) {
        self.login_with(name, PERSON_PASSWORD).await;
    }

    pub async fn login_with(&mut self, name: &str, password: &str) {
        let (status, body) = self
            .request(
                "POST",
                "/v1/login",
                Some(serde_json::json!({ "name": name, "password": password })),
            )
            .await;
        assert_eq!(status, 200, "{body}");
        self.token = Some(body["token"].as_str().unwrap().to_string());
    }

    pub async fn raw(
        &mut self,
        method: &str,
        path: &str,
        body: Option<serde_json::Value>,
    ) -> (u16, String, Bytes) {
        let response = self.open_request(method, path, body).await;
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
    pub async fn open_request(
        &mut self,
        method: &str,
        path: &str,
        body: Option<serde_json::Value>,
    ) -> hyper::Response<hyper::body::Incoming> {
        let mut request = hyper::Request::builder()
            .method(method)
            .uri(path)
            .header("host", "anet");
        if let Some(token) = &self.token {
            request = request.header("authorization", format!("Bearer {token}"));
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

    /// A request with a body of bytes and extra headers; the answer's
    /// status, headers and body as it came.
    pub async fn raw_bytes(
        &mut self,
        method: &str,
        path: &str,
        headers: &[(&str, String)],
        body: Vec<u8>,
    ) -> (u16, hyper::HeaderMap, Bytes) {
        let mut request = hyper::Request::builder()
            .method(method)
            .uri(path)
            .header("host", "anet");
        if let Some(token) = &self.token {
            request = request.header("authorization", format!("Bearer {token}"));
        }
        for (name, value) in headers {
            request = request.header(*name, value);
        }
        self.sender.ready().await.unwrap();
        let response = self
            .sender
            .send_request(request.body(Full::new(Bytes::from(body))).unwrap())
            .await
            .unwrap();
        let status = response.status().as_u16();
        let headers = response.headers().clone();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        (status, headers, body)
    }

    /// A request with a body of bytes and extra headers; the answer's
    /// status, headers and JSON body.
    pub async fn bytes(
        &mut self,
        method: &str,
        path: &str,
        headers: &[(&str, String)],
        body: Vec<u8>,
    ) -> (u16, hyper::HeaderMap, serde_json::Value) {
        let (status, headers, body) = self.raw_bytes(method, path, headers, body).await;
        let value = if body.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::from_slice(&body)
                .unwrap_or_else(|_| panic!("not JSON: {}", String::from_utf8_lossy(&body)))
        };
        (status, headers, value)
    }

    pub async fn request(
        &mut self,
        method: &str,
        path: &str,
        body: Option<serde_json::Value>,
    ) -> (u16, serde_json::Value) {
        let (status, _, bytes) = self.raw(method, path, body).await;
        let value = if bytes.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::from_slice(&bytes)
                .unwrap_or_else(|_| panic!("not JSON: {}", String::from_utf8_lossy(&bytes)))
        };
        (status, value)
    }

    /// `model` in the listing, once it is measured: a listing does not wait
    /// for that any longer than a few seconds (specs/0191, MSR-12).
    pub async fn listed_with_figures(&mut self, model: &str) -> serde_json::Value {
        for _ in 0..30 {
            let (status, listed) = self.request("GET", "/v1/models", None).await;
            assert_eq!(status, 200, "{listed}");
            let model = listed["data"]
                .as_array()
                .unwrap()
                .iter()
                .find(|listed| listed["id"] == model)
                .unwrap_or_else(|| panic!("{model} is listed in {listed}"));
            if model["estimated_bytes"].is_u64() {
                return model.clone();
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("{model} was not measured");
    }
}

/// The `data:` objects of an OpenAI stream, without the final `[DONE]`.
pub fn sse_chunks(text: &str) -> Vec<serde_json::Value> {
    let frames: Vec<&str> = text
        .split("\n\n")
        .filter(|frame| frame.starts_with("data:"))
        .collect();
    assert_eq!(
        frames.last().map(|frame| frame.trim()),
        Some("data: [DONE]"),
        "{text}"
    );
    frames[..frames.len() - 1]
        .iter()
        .map(|frame| serde_json::from_str(frame.trim_start_matches("data:").trim()).unwrap())
        .collect()
}

/// The named events of a Messages stream, in order.
pub fn sse_events(text: &str) -> Vec<(String, serde_json::Value)> {
    text.split("\n\n")
        .filter(|frame| frame.contains("event:"))
        .map(|frame| {
            let mut name = String::new();
            let mut data = String::new();
            for line in frame.lines() {
                if let Some(value) = line.strip_prefix("event:") {
                    name = value.trim().to_string();
                } else if let Some(value) = line.strip_prefix("data:") {
                    data.push_str(value.trim());
                }
            }
            (name, serde_json::from_str(&data).unwrap())
        })
        .collect()
}

/// Signs `source` with the site's vendor keys and imports it as the
/// engineer, so a test can add bundles the fixture does not make.
pub fn import_bundle(site: &Site, source: &Path, spec: &BundleSpec) -> anet_trust::Sha256Digest {
    sign_bundle_directory(source, spec, &site.vendor_keys).unwrap();
    let opened = site.open();
    let engineer = opened
        .access
        .login_person("engineer", &Password::new(PERSON_PASSWORD))
        .unwrap();
    opened.store.import(&engineer, source).unwrap()
}

/// How wide the embeddings of the site's model are, which a projector has to
/// match.
pub fn embedding_width(site: &Site) -> u64 {
    let header = anet_gguf::read(&site.model_path).unwrap();
    let described = anet_gguf::ModelDescription::of_header(&header).unwrap();
    described.embedding_length.unwrap().into()
}

/// A small projector that opens beside the site's model.
pub fn small_projector(site: &Site) -> SmallProjector {
    SmallProjector::plain(embedding_width(site), 64, 2)
}

/// A private directory under the site's workspace.
pub fn site_directory(site: &Site, name: &str) -> PathBuf {
    let directory = site.workspace.path().join(name);
    anet_test_support::private_directory(&directory);
    directory
}

/// Whether this build's CPU kernels repack any weight of the test model,
/// which decides whether a load of its sealed copy reads it or maps it
/// (specs/0126, MOE-17).
pub fn build_repacks_the_test_model() -> bool {
    let path = std::env::var("TEST_MODEL").expect("TEST_MODEL is not set");
    let header = anet_gguf::read(Path::new(&path)).expect("the test model's header");
    let place = anet_explain::measure::WeightsPlace::Cpu { repack: true };
    anet_explain::memory::ModelShape::of(&header, place)
        .expect("the test model is measured")
        .model_memory()
        .reads_the_files()
}

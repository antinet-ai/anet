//! A site whose owner opens the address for editors, and an editor that
//! keeps a connection to it.

use crate::common::scripted_engine::{ScriptedEngine, Written};
use crate::common::{Connection, Running};
use anet_explain::infill::CannotFillIn;
use anet_serve::text_completion::TextCompletionFacts;
use anet_serve::{ServeConfig, Service};
use anet_test_support::{AccessFixture, TempWorkspace, private_directory, private_temp_dir};
use anet_trust::{
    AccessConfig, AccessControl, PeerIdentity, SecurityLog, SecurityLogConfig, SiteKey,
    security_log,
};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde_json::Value;
use std::net::SocketAddrV4;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

pub const EDITOR: &str = "/v1/editor";

pub struct Site {
    pub folders: [PathBuf; 4],
    socket_path: PathBuf,
    /// Last, so it is deleted after what holds its files open.
    _workspace: TempWorkspace,
}

fn site_key() -> SiteKey {
    SiteKey::from_bytes([7; 32])
}

impl Site {
    pub fn new(create_access: impl FnOnce(&PathBuf, Arc<SecurityLog>)) -> Self {
        let workspace = private_temp_dir();
        let folders = ["store", "access", "log", "run"].map(|name| workspace.path().join(name));
        for folder in &folders {
            private_directory(folder);
        }
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&folders[2])).unwrap();
        create_access(&folders[1], log);
        let socket_path = anet_test_support::listener_path(&folders[3], workspace.path());
        Self {
            folders,
            socket_path,
            _workspace: workspace.into(),
        }
    }

    pub fn personal() -> Self {
        Self::new(|directory, log| {
            let account = anet_test_support::current_peer_account();
            let control = AccessControl::create_personal(
                AccessConfig::new(directory, site_key(), log),
                "owner",
                account.clone(),
            )
            .unwrap();
            let owner = PeerIdentity {
                account,
                pid: None,
                network_address: None,
            };
            let session = control.login_bound(&owner, None).unwrap();
            control.create_site_signing_key(&session).unwrap();
        })
    }

    pub fn enterprise() -> Self {
        Self::new(|directory, log| {
            let fixture = AccessFixture::create(directory, log, site_key());
            fixture
                .control
                .create_site_signing_key(&fixture.security_admin)
                .unwrap();
        })
    }

    pub async fn start(&self) -> Running {
        self.start_with(None, Vec::new()).await
    }

    /// `local_api` is where apps built for a local model service are
    /// answered, and `answers` what the model writes.
    pub async fn start_with(
        &self,
        local_api: Option<SocketAddrV4>,
        answers: Vec<Vec<Written>>,
    ) -> Running {
        self.run(self.service(local_api, answers)).await
    }

    /// The site's service before it listens, for a test that adds to it.
    pub fn service(&self, local_api: Option<SocketAddrV4>, answers: Vec<Vec<Written>>) -> Service {
        let engine = ScriptedEngine::new(None, 4096, answers);
        self.service_on(engine, local_api)
    }

    pub fn service_on(
        &self,
        engine: Arc<ScriptedEngine>,
        local_api: Option<SocketAddrV4>,
    ) -> Service {
        let [store_root, access_directory, security_log_directory, _] = self.folders.clone();
        let config = ServeConfig {
            listener_path: self.socket_path.clone(),
            store_root,
            access_directory,
            security_log_directory,
            records_directory: None,
            site_key: site_key(),
            vendor_anchors: Vec::new(),
            memory_bytes: 1 << 30,
            threads: NonZeroU32::new(1).unwrap(),
            tasks: Vec::new(),
            worker: None,
            measuring: None,
            network: None,
            local_api,
            console: None,
            typed_runner: None,
            npu_card: None,
            lm_worker: None,
            npu_lm_worker: None,
            socket_group: None,
            board_port: None,
            release: None,
        };
        engine.completes_text(TextCompletionFacts {
            infill: Err(CannotFillIn::MarksMissing),
            is_completion_only: false,
        });
        Service::open_with(config, move |_| Ok(engine)).unwrap()
    }

    pub async fn run(&self, service: Service) -> Running {
        let running = Running::run(service, self.socket_path.clone()).await;
        // The editors' port opens after the socket and before the first answer.
        let (status, _) = running
            .connect()
            .await
            .request("GET", "/health", None)
            .await;
        assert_eq!(status, 200);
        running
    }

    pub fn events(&self, log: &SecurityLog) -> Vec<Value> {
        let mut exported = Vec::new();
        let last = log.head().unwrap().seq;
        security_log::export_records(&self.folders[2], 1, last, &mut exported).unwrap();
        String::from_utf8(exported)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    pub fn count(&self, log: &SecurityLog, event: &str) -> usize {
        self.events(log)
            .iter()
            .filter(|record| record["event"] == event)
            .count()
    }

    /// Every byte the site has stored, its log included.
    pub fn stored_bytes(&self) -> Vec<u8> {
        let mut folders: Vec<PathBuf> = self.folders.to_vec();
        let mut bytes = Vec::new();
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).unwrap() {
                let entry = entry.unwrap();
                let kind = entry.file_type().unwrap();
                if kind.is_dir() {
                    folders.push(entry.path());
                } else if kind.is_file() {
                    bytes.extend(std::fs::read(entry.path()).unwrap());
                }
            }
        }
        bytes
    }
}

/// A port that was free a moment ago.
pub fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

pub async fn opened(owner: &mut Connection, wanted: Value) -> (u16, Option<String>) {
    let (status, answer) = owner.request("PUT", EDITOR, Some(wanted)).await;
    assert_eq!(status, 200, "{answer}");
    let port = u16::try_from(answer["port"].as_u64().unwrap()).unwrap();
    assert_eq!(answer["base_url"], format!("http://127.0.0.1:{port}"));
    (port, answer["key"].as_str().map(str::to_string))
}

/// A connection to the address, as an editor keeps one.
pub struct Editor {
    port: u16,
    sender: http1::SendRequest<Full<Bytes>>,
    connection: tokio::task::JoinHandle<()>,
}

impl Editor {
    pub async fn connect(port: u16) -> Self {
        let stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        let (sender, connection) = http1::handshake(TokioIo::new(stream)).await.unwrap();
        let connection = tokio::spawn(async move {
            let _ = connection.await;
        });
        Self {
            port,
            sender,
            connection,
        }
    }

    pub async fn ask(&mut self, key: &str) -> (u16, Value) {
        let bearer = format!("Bearer {key}");
        let headers = [("authorization", bearer.as_str())];
        self.send("GET", "/v1/models", &headers, None).await
    }

    /// `host` among the headers replaces the address's own.
    pub async fn send(
        &mut self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<Value>,
    ) -> (u16, Value) {
        let answer = self.open(method, path, headers, body).await;
        let status = answer.status().as_u16();
        let bytes = answer.into_body().collect().await.unwrap().to_bytes();
        let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, body)
    }

    /// As [`Self::send`], with the answer's body still open.
    pub async fn open(
        &mut self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<Value>,
    ) -> hyper::Response<hyper::body::Incoming> {
        let mut request = hyper::Request::builder().method(method).uri(path);
        if !headers.iter().any(|(name, _)| *name == "host") {
            request = request.header("host", format!("127.0.0.1:{}", self.port));
        }
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        let body = body.map_or_else(Bytes::new, |body| Bytes::from(body.to_string()));
        self.sender.ready().await.unwrap();
        self.sender
            .send_request(request.body(Full::new(body)).unwrap())
            .await
            .unwrap()
    }

    pub async fn has_been_closed(self) {
        tokio::time::timeout(Duration::from_secs(5), self.connection)
            .await
            .expect("the service closes the connection")
            .unwrap();
    }
}

pub async fn status_with(port: u16, key: &str) -> u16 {
    Editor::connect(port).await.ask(key).await.0
}

pub async fn is_closed(port: u16) -> bool {
    tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .is_err()
}

pub fn reopened_log(site: &Site) -> Arc<SecurityLog> {
    SecurityLog::open(SecurityLogConfig::new(&site.folders[2])).unwrap()
}

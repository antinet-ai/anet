//! A served site with connections, on an engine whose rounds each test writes out.

use super::scripted_engine::{MODEL, ScriptedEngine, Written};
use super::{Connection, Running, config};
use anet_connections::ReaderProgram;
use anet_serve::{ConnectionsConfig, Service};
use anet_test_support::{SignedModelSite as Site, private_temp_dir};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;

pub const CONTEXT: u32 = 8192;
pub const QUESTION: &str = "What is the deposit for the flat?";
pub const FLAT: &str = "Address: 4 Rose Street.\nThe deposit is 900.\n";

pub struct Lab {
    pub site: Site,
    pub place: tempfile::TempDir,
    pub engine: Arc<ScriptedEngine>,
    pub running: Running,
}

impl Lab {
    pub async fn new(has_own_tool_format: Option<bool>, context_tokens: u32) -> Self {
        // Most tests connect no database, so nothing starts this.
        let no_reader = ReaderProgram {
            executable: "/no/reader".into(),
            arguments: Vec::new(),
        };
        Self::with_reader(has_own_tool_format, context_tokens, no_reader).await
    }

    pub async fn with_reader(
        has_own_tool_format: Option<bool>,
        context_tokens: u32,
        database_reader: ReaderProgram,
    ) -> Self {
        let site = Site::prepare(|_| {});
        let engine = ScriptedEngine::new(has_own_tool_format, context_tokens, Vec::new());
        let served = Arc::clone(&engine);
        let service = Service::open_with(config(&site, 1 << 30), move |_| Ok(served))
            .unwrap()
            .with_connections(ConnectionsConfig {
                database_reader,
                site_files: Vec::new(),
            })
            .unwrap();
        let running = Running::run(service, site.socket_path.clone()).await;
        let place = private_temp_dir();
        std::fs::create_dir(place.path().join("notes")).unwrap();
        Self {
            site,
            place,
            engine,
            running,
        }
    }

    pub fn folder(&self) -> PathBuf {
        self.place.path().join("notes")
    }

    pub fn write(&self, name: &str, text: &str) {
        std::fs::write(self.folder().join(name), text).unwrap();
    }

    /// Connects the folder as `notes` for the operator alone.
    pub async fn connect_notes(&self) {
        self.connect("notes", self.folder()).await;
    }

    pub async fn connect(&self, name: &str, path: PathBuf) {
        let mut admin = self.running.connect().await;
        admin.login("configure-admin").await;
        let wanted = json!({ "path": path, "users": ["operator"] });
        let route = format!("/v1/connections/{name}");
        let (status, answer) = admin.request("PUT", &route, Some(wanted)).await;
        assert_eq!(status, 200, "{answer}");
    }

    pub async fn operator(&self) -> Connection {
        let mut operator = self.running.connect().await;
        operator.login("operator").await;
        operator
    }
}

pub async fn with_flat() -> Lab {
    let lab = Lab::new(Some(true), CONTEXT).await;
    lab.write("flat.txt", FLAT);
    lab.connect_notes().await;
    lab
}

pub fn read_flat() -> Written {
    Written::Call("notes_read", json!({ "file": "flat.txt" }))
}

pub fn chat(question: &str) -> Value {
    json!({ "model": MODEL, "messages": [{ "role": "user", "content": question }] })
}

pub fn with(mut body: Value, name: &str, value: Value) -> Value {
    body[name] = value;
    body
}

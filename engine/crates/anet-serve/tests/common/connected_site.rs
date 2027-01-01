//! A served site with connections, on an engine whose rounds each test writes out.

use super::scripted_engine::{MODEL, ScriptedEngine, Written};
use super::{Connection, Running, config};
use anet_connections::HelperProgram;
use anet_serve::{ConnectionsConfig, Service};
use anet_test_support::{SignedModelSite as Site, private_temp_dir};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;

pub const CONTEXT: u32 = 8192;
/// How often a model is given results before it is asked for its answer
/// (specs/0182, RFW-11).
pub const MOST_ROUNDS: usize = 16;
pub const QUESTION: &str = "What is the deposit for the flat?";
pub const FLAT: &str = "Address: 4 Rose Street.\nThe deposit is 900.\n";

/// For tests that connect neither a database nor a program, so that nothing
/// starts these.
pub fn no_helpers() -> ConnectionsConfig {
    let missing = HelperProgram {
        executable: "/no/helper".into(),
        arguments: Vec::new(),
    };
    ConnectionsConfig {
        database_reader: missing.clone(),
        document_reader: missing.clone(),
        program_keeper: missing,
        program_cap: None,
        site_files: Vec::new(),
    }
}

pub struct Lab {
    pub site: Site,
    pub place: tempfile::TempDir,
    pub engine: Arc<ScriptedEngine>,
    pub running: Running,
}

impl Lab {
    pub async fn new(has_own_tool_format: Option<bool>, context_tokens: u32) -> Self {
        Self::with_helpers(has_own_tool_format, context_tokens, no_helpers()).await
    }

    pub async fn with_helpers(
        has_own_tool_format: Option<bool>,
        context_tokens: u32,
        helpers: ConnectionsConfig,
    ) -> Self {
        let site = Site::prepare(|_| {});
        let engine = ScriptedEngine::new(has_own_tool_format, context_tokens, Vec::new());
        let served = Arc::clone(&engine);
        let service = Service::open_with(config(&site, 1 << 30), move |_| Ok(served))
            .unwrap()
            .with_connections(helpers)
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
        let wanted = json!({ "path": path, "users": ["operator"] });
        let (status, answer) = self.manage("PUT", name, Some(wanted)).await;
        assert_eq!(status, 200, "{answer}");
    }

    /// Asks as the administrator for something of a connection.
    pub async fn manage(&self, method: &str, name: &str, wanted: Option<Value>) -> (u16, Value) {
        let mut admin = self.running.connect().await;
        admin.login("configure-admin").await;
        admin
            .request(method, &format!("/v1/connections/{name}"), wanted)
            .await
    }

    /// Connects the folder as `notes`, so that answers may prepare changes
    /// to it for these people.
    pub async fn connect_to_change(&self, users: &[&str]) {
        let wanted = json!({ "path": self.folder(), "users": users, "may_change": true });
        let (status, answer) = self.manage("PUT", "notes", Some(wanted)).await;
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["may_change"], true);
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

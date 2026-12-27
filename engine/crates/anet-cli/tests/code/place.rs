//! A site, a folder for the agent on a `PATH` of its own, and `anet` run
//! against both.

use crate::MODEL;
use anet_test_support::{TEST_MODEL_VARIABLE, private_temp_dir};
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const PATIENCE: Duration = Duration::from_secs(120);

pub fn test_model() -> String {
    std::env::var(TEST_MODEL_VARIABLE)
        .unwrap_or_else(|_| panic!("Set {TEST_MODEL_VARIABLE} to a GGUF chat model"))
}

pub struct Place {
    pub folder: tempfile::TempDir,
}

impl Place {
    pub fn new() -> Self {
        Self {
            folder: private_temp_dir(),
        }
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.folder.path().join(name)
    }

    pub fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.path(name)).unwrap()
    }

    fn search_path(&self) -> OsString {
        let system = if cfg!(windows) {
            let root = std::env::var_os("SystemRoot").unwrap();
            vec![PathBuf::from(root).join("System32")]
        } else {
            vec![PathBuf::from("/usr/bin"), PathBuf::from("/bin")]
        };
        let own = [self.path("bin")];
        std::env::join_paths(own.into_iter().chain(system)).unwrap()
    }

    pub fn command(&self, arguments: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_anet"));
        command
            .args(arguments)
            .env("ANET_HOME", self.path("site"))
            .env_remove("ANET_SOCKET")
            .env("HOME", self.folder.path())
            .env("PATH", self.search_path())
            .current_dir(self.folder.path())
            .stdin(Stdio::null());
        command
    }

    pub fn anet(&self, arguments: &[&str]) -> Output {
        self.command(arguments).output().unwrap()
    }

    pub fn done(&self, arguments: &[&str]) -> String {
        let output = self.anet(arguments);
        assert!(
            output.status.success(),
            "{arguments:?}: {}",
            stderr(&output)
        );
        String::from_utf8(output.stdout).unwrap()
    }

    /// What `anet show` says a model is served with.
    pub fn served_with(&self, model: &str) -> String {
        self.done(&["show", model])
            .lines()
            .find(|line| line.starts_with("served with"))
            .unwrap()
            .to_string()
    }

    pub fn with_model(self) -> Self {
        self.done(&["setup"]);
        self.import(MODEL);
        self
    }

    pub fn import(&self, name: &str) {
        self.done(&["import", &test_model(), "--name", name]);
    }

    /// Imports a copy of the test model that states `tokens` as the context
    /// it was trained for, for an agent that needs more than it has.
    pub fn import_trained_for(&self, name: &str, tokens: u32) {
        const KEY: &[u8] = b".context_length";
        const TYPE_BYTES: usize = 4;
        let mut model = std::fs::read(test_model()).unwrap();
        let key = model
            .windows(KEY.len())
            .position(|bytes| bytes == KEY)
            .unwrap();
        let value = key + KEY.len() + TYPE_BYTES;
        model[value..value + 4].copy_from_slice(&tokens.to_le_bytes());
        let copy = self.path("trained-for-more.gguf");
        std::fs::write(&copy, model).unwrap();
        self.done(&["import", copy.to_str().unwrap(), "--name", name]);
        std::fs::remove_file(copy).unwrap();
    }

    pub fn run_files(&self) -> Vec<PathBuf> {
        let folder = self.path("site/agent-runs");
        if !folder.exists() {
            return Vec::new();
        }
        std::fs::read_dir(folder)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| !path.ends_with("folder.lock"))
            .collect()
    }

    pub fn wait_for(&self, name: &str) {
        let started = Instant::now();
        while !self.path(name).exists() {
            assert!(started.elapsed() < PATIENCE, "{name} did not come");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

/// A failed check must not leave the test's service running.
impl Drop for Place {
    fn drop(&mut self) {
        if self.path("site").exists() {
            self.anet(&["stop"]);
        }
    }
}

pub fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

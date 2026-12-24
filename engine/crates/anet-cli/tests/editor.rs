//! `anet editor` on a personal site (specs/0172, FIM-36, FIM-38, FIM-44).

use anet_test_support::private_temp_dir;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

struct Site {
    workspace: tempfile::TempDir,
}

impl Site {
    fn new() -> Self {
        let site = Self {
            workspace: private_temp_dir(),
        };
        site.done(&["setup"]);
        site
    }

    fn anet(&self, arguments: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_anet"))
            .args(arguments)
            .current_dir(self.workspace.path())
            .env("ANET_HOME", self.workspace.path().join("site"))
            .env_remove("ANET_SOCKET")
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }

    fn done(&self, arguments: &[&str]) -> String {
        let output = self.anet(arguments);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{arguments:?}: {errors}");
        String::from_utf8(output.stdout).unwrap()
    }

    /// Every file the site keeps, the service's own log included.
    fn files(&self) -> Vec<(PathBuf, Vec<u8>)> {
        let mut folders = vec![self.workspace.path().to_path_buf()];
        let mut files = Vec::new();
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).unwrap() {
                let entry = entry.unwrap();
                let kind = entry.file_type().unwrap();
                if kind.is_dir() {
                    folders.push(entry.path());
                } else if kind.is_file() {
                    files.push((entry.path(), std::fs::read(entry.path()).unwrap()));
                }
            }
        }
        files
    }

    fn refused(&self, arguments: &[&str]) -> String {
        let output = self.anet(arguments);
        assert!(!output.status.success(), "{arguments:?}");
        String::from_utf8(output.stderr).unwrap()
    }
}

impl Drop for Site {
    fn drop(&mut self) {
        self.anet(&["stop"]);
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

fn key_in(shown: &str) -> &str {
    let line = shown
        .lines()
        .find(|line| line.starts_with("  key"))
        .unwrap();
    line.split_whitespace().nth(1).unwrap()
}

/// The status line of the model list, or none where nothing listens.
fn models_with(port: u16, key: &str) -> Option<String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    let request = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    answer.lines().next().map(str::to_string)
}

#[test]
fn an_owner_opens_the_address_changes_its_key_and_closes_it() {
    let site = Site::new();
    let port = free_port();
    let text = port.to_string();
    let shown = site.done(&["editor", "--port", &text]);
    assert!(
        shown.contains(&format!("http://127.0.0.1:{port}")),
        "{shown}"
    );
    let first = key_in(&shown).to_string();
    assert_eq!(first.len(), 64, "{shown}");
    let is_answered = Some("HTTP/1.1 200 OK".to_string());
    let is_refused = Some("HTTP/1.1 401 Unauthorized".to_string());
    assert_eq!(models_with(port, &first), is_answered);

    let again = site.done(&["editor"]);
    assert!(!again.contains(&first), "{again}");
    assert!(again.contains("--new-key"), "{again}");

    site.done(&["stop"]);
    assert_eq!(models_with(port, &first), None);
    site.done(&["list"]);
    assert_eq!(models_with(port, &first), is_answered);

    let second = key_in(&site.done(&["editor", "--new-key"])).to_string();
    assert_eq!(models_with(port, &first), is_refused);
    assert_eq!(models_with(port, &second), is_answered);

    let status = site.done(&["status"]);
    assert!(
        status.contains(&format!("editors: http://127.0.0.1:{port}")),
        "{status}"
    );
    assert!(site.done(&["editor", "--off"]).contains("closed"));
    assert_eq!(models_with(port, &second), None);
    assert!(site.done(&["editor", "--off"]).contains("was not open"));
    assert!(!site.done(&["status"]).contains("editors:"));

    let files = site.files();
    assert!(files.iter().any(|(path, _)| path.ends_with("service.log")));
    for (path, bytes) in files {
        for key in [&first, &second] {
            let found = bytes.windows(key.len()).any(|part| part == key.as_bytes());
            assert!(!found, "{} holds a key", path.display());
        }
    }
}

#[test]
fn what_cannot_be_done_is_said_and_changes_nothing() {
    let site = Site::new();
    let other_program = TcpListener::bind("127.0.0.1:0").unwrap();
    let taken = other_program.local_addr().unwrap().port().to_string();
    let refused = site.refused(&["editor", "--port", &taken]);
    assert!(refused.contains(&taken), "{refused}");
    assert!(refused.contains("--port"), "{refused}");
    assert!(site.done(&["editor", "--off"]).contains("was not open"));

    for (arguments, said) in [
        (vec!["editor", "--off", "--new-key"], "--off"),
        (vec!["editor", "--port", "70000"], "--port"),
        (vec!["editor", "qwen3:4b"], "not on this machine"),
        (vec!["editor", "a", "b"], "one model"),
        (vec!["editor", "--off", "a"], "--off"),
    ] {
        let refused = site.refused(&arguments);
        assert!(refused.contains(said), "{arguments:?}: {refused}");
    }
}

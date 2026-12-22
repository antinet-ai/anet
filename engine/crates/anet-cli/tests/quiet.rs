//! A new account's first day with anet leaves its home folder as it was,
//! but for the one folder under the platform's own place for program data
//! (specs/0151, QIN-1, QIN-3). Needs `TEST_MODEL`.

use anet_test_support::{TEST_MODEL_VARIABLE, private_temp_dir_in};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// macOS limits a socket's path to this many bytes, and the folder it gives
/// each account for temporary files is long enough to pass it.
#[cfg(target_os = "macos")]
const LONGEST_SOCKET_PATH: usize = 103;

#[cfg(windows)]
const DATA_FOLDER: &str = "AppData/Local";
#[cfg(target_os = "macos")]
const DATA_FOLDER: &str = "Library/Application Support";
#[cfg(all(unix, not(target_os = "macos")))]
const DATA_FOLDER: &str = ".local/share";

struct Account {
    home: tempfile::TempDir,
}

impl Account {
    fn new() -> Self {
        Self {
            home: private_temp_dir_in(&folder_for_accounts()),
        }
    }

    fn data_folder(&self) -> PathBuf {
        self.home.path().join(DATA_FOLDER)
    }

    fn command(&self, arguments: &[&str]) -> std::process::Output {
        Command::new(env!("CARGO_BIN_EXE_anet"))
            .args(arguments)
            .env("HOME", self.home.path())
            .env("USERPROFILE", self.home.path())
            .env("LOCALAPPDATA", self.data_folder())
            .env_remove("XDG_DATA_HOME")
            .env_remove("ANET_HOME")
            .env_remove("ANET_SOCKET")
            .current_dir(self.home.path())
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }

    fn run(&self, arguments: &[&str]) {
        let output = self.command(arguments);
        assert!(
            output.status.success(),
            "{arguments:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// A failed check must not leave the test's service running.
impl Drop for Account {
    fn drop(&mut self) {
        if self.data_folder().join("anet").join("site").exists() {
            self.command(&["stop"]);
        }
    }
}

#[cfg(target_os = "macos")]
fn folder_for_accounts() -> PathBuf {
    let usual = std::env::temp_dir();
    let socket = usual
        .join(".tmpXXXXXX")
        .join(DATA_FOLDER)
        .join("anet/site/anet.sock");
    if socket.as_os_str().len() > LONGEST_SOCKET_PATH {
        PathBuf::from("/tmp")
    } else {
        usual
    }
}

#[cfg(not(target_os = "macos"))]
fn folder_for_accounts() -> PathBuf {
    std::env::temp_dir()
}

fn everything_under(folder: &Path, found: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(folder).unwrap() {
        let entry = entry.unwrap();
        found.push(entry.path());
        if entry.file_type().unwrap().is_dir() {
            everything_under(&entry.path(), found);
        }
    }
}

#[test]
fn a_first_day_leaves_nothing_outside_the_data_folder() {
    let model = std::env::var(TEST_MODEL_VARIABLE)
        .unwrap_or_else(|_| panic!("Set {TEST_MODEL_VARIABLE} to a GGUF chat model"));
    let account = Account::new();
    // Windows has this folder in every account's profile.
    #[cfg(windows)]
    std::fs::create_dir_all(account.data_folder()).unwrap();

    account.run(&["import", &model, "--name", "small"]);
    account.run(&["chat", "small", "Say hello.", "--max-tokens", "4"]);
    account.run(&["list"]);
    account.run(&["stop"]);

    let own_folder = account.data_folder().join("anet");
    assert!(own_folder.join("site").join("personal").is_file());
    let mut found = Vec::new();
    everything_under(account.home.path(), &mut found);
    let strays: Vec<&PathBuf> = found
        .iter()
        .filter(|path| !path.starts_with(&own_folder) && !own_folder.starts_with(path))
        .collect();
    assert!(
        strays.is_empty(),
        "left outside {}: {strays:?}",
        own_folder.display()
    );
}

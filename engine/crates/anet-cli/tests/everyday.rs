//! A day with a personal site through the commands alone (specs/0156):
//! `import` makes the site and starts its service, `list`, `show`, `ps`,
//! `stop` and `rm` work on it, another build of anet takes the service over,
//! and `stop` ends it. Needs `TEST_MODEL`.

use anet_test_support::{TEST_MODEL_VARIABLE, private_temp_dir};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Site {
    workspace: tempfile::TempDir,
}

struct Answer {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Site {
    fn home(&self) -> PathBuf {
        self.workspace.path().join("site")
    }

    /// The store `import --from-ollama` reads.
    fn local_store(&self) -> PathBuf {
        self.workspace.path().join("local-store")
    }

    /// Fills that store with `model` under each of `names`.
    fn fill_local_store(&self, model: &Path, names: &[&str]) {
        let bytes = std::fs::read(model).unwrap();
        let digest = anet_trust::Sha256Digest::of_bytes(&bytes).to_string();
        let blobs = self.local_store().join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join(format!("sha256-{digest}")), &bytes).unwrap();
        for name in names {
            let folder = self
                .local_store()
                .join("manifests/registry.ollama.ai/library")
                .join(name);
            std::fs::create_dir_all(&folder).unwrap();
            let manifest = serde_json::json!({ "layers": [{
                "mediaType": "application/vnd.ollama.image.model",
                "digest": format!("sha256:{digest}"),
                "size": bytes.len(),
            }]});
            std::fs::write(folder.join("latest"), manifest.to_string()).unwrap();
        }
    }

    fn run(&self, executable: &Path, arguments: &[&OsStr]) -> Answer {
        let output = Command::new(executable)
            .args(arguments)
            .env("ANET_HOME", self.home())
            .env("OLLAMA_MODELS", self.local_store())
            .env_remove("ANET_SOCKET")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        Answer {
            code: output.status.code(),
            stdout: String::from_utf8(output.stdout).unwrap(),
            stderr: String::from_utf8(output.stderr).unwrap(),
        }
    }

    fn anet(&self, arguments: &[&str]) -> Answer {
        let arguments: Vec<&OsStr> = arguments.iter().map(OsStr::new).collect();
        self.run(Path::new(env!("CARGO_BIN_EXE_anet")), &arguments)
    }

    /// The stdout of a command that must succeed.
    fn done(&self, arguments: &[&str]) -> String {
        let answer = self.anet(arguments);
        assert_eq!(answer.code, Some(0), "{arguments:?}: {}", answer.stderr);
        answer.stdout
    }
}

fn file_named(folder: &Path, name: &str) -> Option<PathBuf> {
    std::fs::read_dir(folder).unwrap().find_map(|entry| {
        let path = entry.unwrap().path();
        if path.is_dir() {
            file_named(&path, name)
        } else {
            (path.file_name() == Some(OsStr::new(name))).then_some(path)
        }
    })
}

/// A failed check must not leave the test's service running.
impl Drop for Site {
    fn drop(&mut self) {
        if self.home().exists() {
            self.anet(&["stop"]);
        }
    }
}

#[test]
fn a_model_and_the_service_are_handled_with_short_commands() {
    let model = std::env::var(TEST_MODEL_VARIABLE)
        .unwrap_or_else(|_| panic!("Set {TEST_MODEL_VARIABLE} to a GGUF chat model"));
    let site = Site {
        workspace: private_temp_dir(),
    };

    // CMD-13: with no site, a command says how to get one and makes none.
    let answer = site.anet(&["list"]);
    if !Path::new(anet_client::DEFAULT_SOCKET).exists() {
        assert_eq!(answer.code, Some(1), "{}", answer.stderr);
        assert!(
            answer.stderr.contains("anet pull <model>"),
            "{}",
            answer.stderr
        );
        assert_eq!(answer.stderr.lines().count(), 1, "{}", answer.stderr);
    }
    assert!(!site.home().exists());

    let imported = site.done(&["import", &model, "--name", "small"]);
    assert!(imported.contains("imported small v1"), "{imported}");
    let listed = site.done(&["list"]);
    assert!(listed.starts_with("NAME"), "{listed}");
    assert!(listed.contains("small"), "{listed}");
    let shown = site.done(&["show", "small"]);
    for fact in ["family", "parameters", "quantization", "context", "digest"] {
        assert!(shown.contains(fact), "{shown}");
    }

    // specs/0147 TWI-11: a copied model never takes a stored model's name.
    site.fill_local_store(Path::new(&model), &["copied", "small"]);
    let answer = site.anet(&["import", "--from-ollama"]);
    assert_eq!(answer.code, Some(0), "{}", answer.stderr);
    assert!(
        answer.stdout.contains("imported copied v"),
        "{}",
        answer.stdout
    );
    assert!(!answer.stdout.contains("small"), "{}", answer.stdout);
    assert!(
        answer.stderr.contains("small is already in the store"),
        "{}",
        answer.stderr
    );
    // CMD-6: a stored model the list leaves out can be removed as well.
    let stored = file_named(&site.home(), "copied.gguf").unwrap();
    std::fs::remove_file(&stored).unwrap();
    std::fs::write(&stored, b"not a model any more").unwrap();
    assert!(!site.done(&["list"]).contains("copied"));
    assert_eq!(site.done(&["rm", "copied"]), "removed copied\n");

    assert_eq!(site.done(&["ps"]), "no model is loaded\n");
    site.done(&["chat", "small", "Say hello.", "--max-tokens", "4"]);
    assert!(site.done(&["ps"]).contains("small"));
    assert!(site.done(&["status"]).contains("site: personal"));
    assert_eq!(site.done(&["stop", "small"]), "unloaded small\n");
    assert_eq!(site.done(&["stop", "small"]), "small is not loaded\n");

    // CMD-14: the same executable at another path is another build.
    let other = site.workspace.path().join("anet");
    std::fs::copy(env!("CARGO_BIN_EXE_anet"), &other).unwrap();
    let answer = site.run(&other, &[OsStr::new("list")]);
    assert_eq!(answer.code, Some(0), "{}", answer.stderr);
    assert!(answer.stderr.contains("another build"), "{}", answer.stderr);
    assert!(answer.stdout.contains("small"), "{}", answer.stdout);
    let again = site.run(&other, &[OsStr::new("list")]);
    assert_eq!(again.stderr, "");

    // CMD-10, CMD-12: once `stop` returns the site is free, and asking
    // about it starts nothing.
    assert_eq!(site.done(&["stop"]), "the service is stopped\n");
    assert!(!anet_trust::AccessControl::is_in_use(&site.home().join("access")).unwrap());
    assert_eq!(site.done(&["stop"]), "the service is not running\n");
    for command in ["ps", "status"] {
        let answer = site.anet(&[command]);
        assert_eq!(answer.code, Some(1), "{command}");
        assert!(answer.stderr.contains("not running"), "{}", answer.stderr);
    }

    // CMD-17: a log an earlier release left open to others is closed.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let log = site.home().join("service.log");
        let mode = || std::fs::metadata(&log).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(), 0o600);
        std::fs::set_permissions(&log, std::fs::Permissions::from_mode(0o644)).unwrap();
        site.done(&["list"]);
        assert_eq!(mode(), 0o600);
    }

    // CMD-6: nothing is removed when one of the names is unknown.
    let answer = site.anet(&["rm", "small", "nosuch"]);
    assert_eq!(answer.code, Some(1));
    assert!(
        answer.stderr.contains("nosuch is not on this machine"),
        "{}",
        answer.stderr
    );
    assert!(site.done(&["list"]).contains("small"));
    assert_eq!(site.done(&["rm", "small"]), "removed small\n");
    assert!(site.done(&["list"]).contains("anet pull"));
}

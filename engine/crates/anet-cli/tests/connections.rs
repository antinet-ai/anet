//! `anet connect`, `anet connections` and `anet disconnect` on a personal site (specs/0170, CNX-1).

use anet_test_support::private_temp_dir;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// On Windows an account has one service address, whatever the site's home,
/// so only one test's service may run at a time.
static RUNNING_SITE: Mutex<()> = Mutex::new(());

struct Site {
    workspace: tempfile::TempDir,
    _only_one: MutexGuard<'static, ()>,
}

struct Answer {
    is_done: bool,
    stdout: String,
    stderr: String,
}

impl Site {
    fn new() -> Self {
        let site = Self {
            workspace: private_temp_dir(),
            _only_one: RUNNING_SITE.lock().unwrap_or_else(PoisonError::into_inner),
        };
        site.done(&["setup"]);
        site
    }

    fn home(&self) -> PathBuf {
        self.workspace.path().join("site")
    }

    fn folder(&self, name: &str) -> PathBuf {
        let folder = self.workspace.path().join(name);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    fn anet(&self, arguments: &[&str]) -> Answer {
        let output = Command::new(env!("CARGO_BIN_EXE_anet"))
            .args(arguments)
            .current_dir(self.workspace.path())
            .env("ANET_HOME", self.home())
            .env_remove("ANET_SOCKET")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        Answer {
            is_done: output.status.success(),
            stdout: String::from_utf8(output.stdout).unwrap(),
            stderr: String::from_utf8(output.stderr).unwrap(),
        }
    }

    fn done(&self, arguments: &[&str]) -> String {
        let answer = self.anet(arguments);
        assert!(answer.is_done, "{arguments:?}: {}", answer.stderr);
        answer.stdout
    }

    fn refused(&self, arguments: &[&str]) -> String {
        let answer = self.anet(arguments);
        assert!(!answer.is_done, "{arguments:?}: {}", answer.stdout);
        answer.stderr
    }
}

impl Drop for Site {
    fn drop(&mut self) {
        self.anet(&["stop"]);
    }
}

fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[test]
fn a_folder_and_a_database_are_connected_listed_and_disconnected() {
    let site = Site::new();
    assert!(site.done(&["connections"]).contains("no connections yet"));

    let notes = site.folder("My Notes");
    std::fs::write(notes.join("flat.txt"), "The deposit is 900.").unwrap();
    std::fs::write(notes.join("photo.jpg"), b"\xff\xd8\0\0").unwrap();
    std::fs::write(notes.join(".hidden"), "not counted").unwrap();
    std::fs::create_dir(notes.join(".git")).unwrap();
    std::fs::write(notes.join(".gitignore"), "*.tmp\nbuild/\n").unwrap();
    std::fs::create_dir_all(notes.join("sub").join(".gitignore")).unwrap();
    std::fs::write(notes.join("draft.tmp"), "passed over").unwrap();
    std::fs::create_dir(notes.join("build")).unwrap();
    std::fs::write(notes.join("build").join("out.txt"), "not entered").unwrap();
    let connected = site.done(&["connect", "My Notes"]);
    assert!(
        connected.contains("connected my-notes, the folder"),
        "{connected}"
    );
    assert!(connected.contains("1 file can be read"), "{connected}");
    assert!(connected.contains("1 file left out"), "{connected}");
    assert!(
        connected.contains("1 file and 1 folder passed over"),
        "{connected}"
    );
    assert!(
        connected.contains("the rules of 1 ignore file could not be read and were not applied"),
        "{connected}"
    );
    assert!(
        connected.contains("programs that use an antinet library"),
        "{connected}"
    );

    let shop = site.workspace.path().join("shop.db");
    // A sample of the reader's fuzz target: a statement's line, then a file.
    let sample = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../anet-connections/fuzz/seeds/database_file/table");
    let sample = std::fs::read(sample).unwrap();
    let statement_end = sample.iter().position(|byte| *byte == b'\n').unwrap();
    std::fs::write(&shop, &sample[statement_end + 1..]).unwrap();
    let connected = site.done(&[
        "connect",
        text(&shop),
        "--name",
        "orders",
        "--for",
        "everyone",
    ]);
    assert!(
        connected.contains("connected orders, the database"),
        "{connected}"
    );
    assert!(connected.contains("everyone on this site"), "{connected}");

    let listed = site.done(&["connections"]);
    for fact in [
        "my-notes",
        "search, read",
        "orders",
        "tables, query",
        "everyone",
    ] {
        assert!(listed.contains(fact), "{fact}: {listed}");
    }
    assert!(!listed.contains("cannot be used"), "{listed}");

    // Connected again without --for, it stays for everyone.
    let again = site.done(&["connect", text(&shop), "--name", "orders"]);
    assert!(again.contains("everyone on this site"), "{again}");

    std::fs::rename(&notes, site.workspace.path().join("moved")).unwrap();
    std::fs::write(&shop, "no longer a database").unwrap();
    let listed = site.done(&["connections"]);
    assert!(listed.contains("my-notes cannot be used now"), "{listed}");
    assert!(listed.contains("orders cannot be used now"), "{listed}");

    site.done(&["disconnect", "my-notes"]);
    site.done(&["disconnect", "orders"]);
    assert!(shop.exists());
    assert!(
        site.refused(&["disconnect", "orders"])
            .contains("No connection is named")
    );
    assert!(site.done(&["connections"]).contains("no connections yet"));
}

#[test]
fn what_must_not_be_connected_is_refused_with_the_reason() {
    let site = Site::new();
    let refused = |path: &str, reason: &str| {
        let said = site.refused(&["connect", path, "--name", "wanted"]);
        assert!(said.contains(reason), "{path}: {said}");
    };
    let own = site.home();
    refused(text(site.workspace.path()), "It holds anet's own files");
    refused(text(&own), "It holds anet's own files");
    refused(text(&own.join("access")), "It is among anet's own files");
    refused(text(&own.join("site.key")), "It is among anet's own files");
    refused("nowhere", "there is no folder or file at nowhere");

    let note = site.workspace.path().join("note.txt");
    std::fs::write(&note, "text").unwrap();
    refused(text(&note), "Only a folder or a SQLite database file");
    let broken = site.workspace.path().join("broken.db");
    std::fs::write(
        &broken,
        [b"SQLite format 3\0".as_slice(), &[7; 200]].concat(),
    )
    .unwrap();
    refused(text(&broken), "It cannot be used");

    #[cfg(unix)]
    {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let link = site.workspace.path().join("link");
        symlink(&own, &link).unwrap();
        refused("link", "It holds anet's own files");
        let closed = site.folder("closed");
        std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o000)).unwrap();
        refused("closed", "The service cannot open it");
        std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o700)).unwrap();
    }

    let notes = site.folder("notes");
    let said = site.refused(&["connect", text(&notes), "--name", "My Notes"]);
    assert!(said.contains("lowercase letters"), "{said}");
    let said = site.refused(&["connect", text(&notes), "--for", "stranger"]);
    assert!(said.contains("stranger"), "{said}");
    site.done(&["connect", text(&notes)]);
    let other = site.folder("other");
    let said = site.refused(&["connect", text(&other), "--name", "notes"]);
    assert!(said.contains("notes"), "{said}");
    assert!(site.done(&["connections"]).lines().count() == 2);
}

/// CHG-1, CHG-14 of specs/0177, as far as it goes without a terminal.
#[test]
fn a_folder_is_connected_to_change_and_nothing_is_decided_without_a_terminal() {
    let site = Site::new();
    let notes = site.folder("notes");
    std::fs::write(notes.join("shopping.txt"), "milk\n").unwrap();
    let connected = site.done(&["connect", "notes", "--may-change"]);
    let who = "a change is made only when you say yes to it in `anet changes`";
    assert!(connected.contains(who), "{connected}");
    assert!(site.done(&["connections"]).contains("with a yes"));

    assert!(site.done(&["changes"]).contains("no changes wait"));
    assert!(site.done(&["undo"]).contains("no change was made"));
    assert!(
        site.refused(&["undo", "1"])
            .contains("there is no change 1")
    );
    assert!(site.refused(&["undo", "first"]).contains("not the number"));
    assert!(site.refused(&["changes", "1"]).contains("takes no number"));

    let read_only = site.done(&["connect", "notes"]);
    assert!(!read_only.contains("anet changes"), "{read_only}");
    let listed = site.done(&["connections"]);
    assert!(listed.contains("never"), "{listed}");

    let refused = site.refused(&["connect", text(site.workspace.path()), "--may-change"]);
    assert!(refused.contains("anet's own files"), "{refused}");
    let refused = site.refused(&["connect", "cat", "--may-change", "--", "/bin/cat"]);
    assert!(refused.contains("folder"), "{refused}");
}

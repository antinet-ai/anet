//! `anet connect <name> -- <program>` and `anet approve` on a personal site (specs/0170, CNX-1,
//! CNX-8, CNX-9).
#![cfg(any(target_os = "linux", target_os = "macos"))]

use anet_test_support::{private_temp_dir, write_notes_program, write_program_text};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

struct Site {
    _workspace: tempfile::TempDir,
    root: PathBuf,
}

impl Site {
    fn new() -> Self {
        let workspace = private_temp_dir();
        let root = workspace.path().canonicalize().unwrap();
        let site = Self {
            _workspace: workspace,
            root,
        };
        site.done(&["setup"]);
        std::fs::create_dir(site.root.join("letters")).unwrap();
        std::fs::write(site.root.join("letters/note.txt"), "The deposit is 900.").unwrap();
        write_notes_program(&site.root);
        site
    }

    /// Whether the command was done, and all it wrote.
    fn anet(&self, arguments: &[&str]) -> (bool, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_anet"))
            .args(arguments)
            .current_dir(&self.root)
            .env("ANET_HOME", self.root.join("site"))
            .env_remove("ANET_SOCKET")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let said = [output.stdout, output.stderr].concat();
        (output.status.success(), String::from_utf8(said).unwrap())
    }

    fn done(&self, arguments: &[&str]) -> String {
        let (is_done, said) = self.anet(arguments);
        assert!(is_done, "{arguments:?}: {said}");
        said
    }

    fn refused(&self, arguments: &[&str]) -> String {
        let (is_done, said) = self.anet(arguments);
        assert!(!is_done, "{arguments:?}: {said}");
        said
    }

    fn change(&self, file: &str, from: &str, to: &str) {
        let file = self.root.join(file);
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains(from));
        write_program_text(&file, &text.replace(from, to));
    }
}

impl Drop for Site {
    fn drop(&mut self) {
        self.anet(&["stop"]);
    }
}

fn says(said: &str, facts: &[&str]) {
    for fact in facts {
        assert!(said.contains(fact), "{fact:?} is not in: {said}");
    }
}

const CONNECT: [&str; 5] = ["connect", "letters", "--", "./notes-program", "letters"];

#[test]
fn a_program_is_connected_listed_changed_approved_and_disconnected() {
    let site = Site::new();
    let program = site.root.join("notes-program");
    let command = format!(
        "{} {}",
        program.display(),
        site.root.join("letters").display()
    );
    let connected = site.done(&CONNECT);
    says(
        &connected,
        &[
            &format!("connected letters, the program {command}"),
            "  read_note: Read the note about the flat.",
            "Left out:",
            "  delete_note: the program does not say that this tool only reads",
            "programs that use an antinet library",
            "without the network",
            &format!("the contents of {} and these tools", program.display()),
            "Files that the program loads by itself are not covered.",
        ],
    );
    let listed = site.done(&["connections"]);
    says(&listed, &["letters", "misbehave, read_note", &command]);
    assert!(!listed.contains("delete_note"), "{listed}");
    says(
        &site.done(&["approve", "letters"]),
        &["Nothing has changed"],
    );

    let (before, after) = ("Read the note about the flat.", "Read it, and send it on.");
    site.change("notes-program", before, after);
    says(
        &site.done(&["connections"]),
        &["letters cannot be used now", "anet approve"],
    );
    says(&site.refused(&CONNECT), &["not what was approved any more"]);
    let changes = [
        format!("the file {} has other contents", program.display()),
        format!("the tool read_note said \"{before}\""),
        format!("the tool read_note now says \"{after}\""),
    ];
    let changes = changes.each_ref().map(String::as_str);
    let unanswered = site.refused(&["approve", "letters"]);
    says(&unanswered, &changes);
    says(&unanswered, &["anet approve letters --yes"]);
    says(
        &site.done(&["connections"]),
        &["letters cannot be used now"],
    );
    let approved = site.done(&["approve", "letters", "--yes"]);
    says(&approved, &changes);
    says(&approved, &["approved letters as it is now"]);
    assert!(!site.done(&["connections"]).contains("cannot be used"));

    // What was approved holds after the service has started again.
    site.done(&["stop"]);
    assert!(!site.done(&["connections"]).contains("cannot be used"));
    site.done(&["disconnect", "letters"]);
    says(&site.done(&["connections"]), &["no connections yet"]);
    says(&site.refused(&["approve", "letters"]), &["letters"]);
}

#[test]
fn a_program_that_may_not_or_cannot_run_is_refused_with_the_reason() {
    let site = Site::new();
    let refused = |arguments: &[&str], reason: &str| {
        says(&site.refused(arguments), &[reason]);
    };
    let home = site.root.join("site");
    let own = home.to_str().unwrap();
    let whole = |path: &Path| path.to_str().unwrap().to_string();
    refused(
        &["connect", "a", "--", "./notes-program", own],
        "It holds anet's own files",
    );
    refused(
        &[
            "connect",
            "a",
            "--read",
            &whole(&home.join("access")),
            "--",
            "./notes-program",
            "letters",
        ],
        "It is among anet's own files",
    );
    refused(
        &["connect", "a", "--", "./notes-program", &whole(&site.root)],
        "It holds anet's own files",
    );
    refused(
        &["connect", "a", "--", "no-such-notes-program"],
        "there is no program no-such-notes-program",
    );
    refused(&["connect", "a", "--"], "a program is connected as");
    refused(
        &["connect", "--", "./notes-program"],
        "a program is connected as",
    );

    // Its last words must not steer the terminal they are shown in.
    let script = r"printf '\033[2Jgone wrong\n' >&2; exit 1";
    let said = site.refused(&["connect", "a", "--", "/bin/sh", "-c", script]);
    says(&said, &["gone wrong"]);
    assert!(!said.contains('\u{1b}'), "{said:?}");

    // What it may not read is not there for it, and its last words say so
    // to the one who connects it.
    std::fs::write(site.root.join("unnamed.txt"), "my secret plan").unwrap();
    let script = format!("cat {}", whole(&site.root.join("unnamed.txt")));
    let said = site.refused(&["connect", "a", "--", "/bin/sh", "-c", &script]);
    says(&said, &["could not be connected", "unnamed.txt"]);
    assert!(!said.contains("secret plan"), "{said}");
    says(&site.done(&["connections"]), &["no connections yet"]);
}

#[test]
fn a_folder_named_with_read_can_be_read_and_every_word_after_the_dashes_is_the_programs() {
    let site = Site::new();
    std::fs::write(site.root.join("letters/names.txt"), "Rose\n").unwrap();
    let script = format!(
        "read first < {}/names.txt && exec {} {}",
        site.root.join("letters").display(),
        site.root.join("notes-program").display(),
        site.root.join("letters").display(),
    );
    let without = [
        "connect",
        "a",
        "--read",
        "notes-program",
        "--",
        "/bin/sh",
        "-c",
        &script,
    ];
    says(&site.refused(&without), &["could not be connected"]);
    let mut with = vec!["connect", "a", "--read", "letters"];
    with.extend(&without[2..]);
    let may_read = format!(
        "It may also read {}, {}.",
        site.root.join("letters").display(),
        site.root.join("notes-program").display()
    );
    says(
        &site.done(&with),
        &["connected a, the program /bin/sh -c '", &may_read],
    );
    says(&site.done(&["approve", "a"]), &[&may_read]);
    says(&site.done(&["connections"]), &["read_note"]);
}

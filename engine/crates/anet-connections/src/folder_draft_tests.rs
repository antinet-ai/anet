use super::*;
use crate::call::{CallLimits, ProgramDeaths, StopSignal};
use crate::folder::Folder;
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

struct Notes {
    place: tempfile::TempDir,
    draft: FolderDraft,
}

impl Notes {
    fn with(files: &[(&str, &str)]) -> Self {
        let place = tempfile::tempdir().unwrap();
        for (name, text) in files {
            fs::write(place.path().join(name), text).unwrap();
        }
        Self {
            place,
            draft: FolderDraft::default(),
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.place.path().join(name)
    }

    fn call(&mut self, tool: &str, arguments: Value) -> Result<CallResult, CallError> {
        let limits = CallLimits {
            max_result_bytes: 4096,
            stop: StopSignal::after(Duration::from_secs(10)),
            deaths: ProgramDeaths::default(),
            passages_not_shown: Vec::new(),
            passages_shown_before: Vec::new(),
        };
        Folder::new(self.place.path().to_path_buf()).call_preparing(
            tool,
            &arguments,
            &limits,
            &mut self.draft,
        )
    }

    fn edit(&mut self, file: &str, old: &str, new: &str) -> Result<CallResult, CallError> {
        self.call(
            "edit",
            json!({ "file": file, "old_text": old, "new_text": new }),
        )
    }

    fn create(&mut self, file: &str, text: &str) -> Result<CallResult, CallError> {
        self.call("create", json!({ "file": file, "text": text }))
    }

    fn change(self) -> Vec<FileChange> {
        self.draft
            .into_change()
            .map(|change| change.files)
            .unwrap_or_default()
    }
}

fn changed(file: &str, before: Option<&str>, after: Option<&str>) -> FileChange {
    FileChange {
        file: file.to_string(),
        before: before.map(str::to_string),
        after: after.map(str::to_string),
    }
}

#[test]
fn an_edit_is_held_and_the_file_stays_as_it_is() {
    let mut notes = Notes::with(&[("shopping.txt", "milk\neggs\n")]);
    let result = notes.edit("shopping.txt", "eggs", "eggs\nbread").unwrap();
    assert!(result.text.contains("not made yet"), "{}", result.text);
    assert_eq!(
        fs::read_to_string(notes.path("shopping.txt")).unwrap(),
        "milk\neggs\n"
    );
    assert_eq!(fs::read_dir(notes.place.path()).unwrap().count(), 1);
    assert_eq!(
        notes.change(),
        [changed(
            "shopping.txt",
            Some("milk\neggs\n"),
            Some("milk\neggs\nbread\n")
        )]
    );
}

#[test]
fn later_calls_see_what_earlier_ones_prepared() {
    let mut notes = Notes::with(&[("a.txt", "one\n")]);
    notes.edit("a.txt", "one", "two").unwrap();
    notes.edit("./a.txt", "two", "three").unwrap();
    notes.create("new.txt", "a violin lesson\n").unwrap();
    let read = notes.call("read", json!({ "file": "a.txt" })).unwrap();
    assert_eq!(read.text, "three\n");
    let found = notes.call("search", json!({ "query": "violin" })).unwrap();
    assert!(found.text.contains("new.txt"), "{}", found.text);
    assert_eq!(
        notes.change(),
        [
            changed("a.txt", Some("one\n"), Some("three\n")),
            changed("new.txt", None, Some("a violin lesson\n")),
        ]
    );
}

#[test]
fn a_passage_has_to_be_there_exactly_once() {
    let mut notes = Notes::with(&[("a.txt", "tea tea\naaa\n")]);
    assert_eq!(
        notes.edit("a.txt", "coffee", "tea"),
        Err(CallError::PassageNotFound)
    );
    assert_eq!(
        notes.edit("a.txt", "tea", "coffee"),
        Err(CallError::PassageNotUnique { times: 2 })
    );
    assert_eq!(
        notes.edit("a.txt", "aa", "b"),
        Err(CallError::PassageNotUnique { times: 2 })
    );
    assert_eq!(
        notes.edit("a.txt", "aaa", "aaa"),
        Err(CallError::NothingChanged)
    );
    assert!(matches!(
        notes.edit("a.txt", "", "b"),
        Err(CallError::Arguments(_))
    ));
    assert!(notes.draft.is_empty());
}

#[test]
fn a_failing_call_leaves_what_was_prepared() {
    let mut notes = Notes::with(&[("a.txt", "one\n")]);
    notes.edit("a.txt", "one", "two").unwrap();
    notes.edit("a.txt", "one", "three").unwrap_err();
    notes.create("b.txt", "a\0b").unwrap_err();
    assert_eq!(
        notes.change(),
        [changed("a.txt", Some("one\n"), Some("two\n"))]
    );
}

#[test]
fn an_edit_that_is_undone_by_the_next_is_no_change() {
    let mut notes = Notes::with(&[("a.txt", "one\n")]);
    notes.edit("a.txt", "one", "two").unwrap();
    notes.edit("a.txt", "two", "one").unwrap();
    assert_eq!(notes.change(), []);
}

#[test]
fn line_endings_and_the_byte_order_mark_stay() {
    let mut notes = Notes::with(&[("w.txt", "\u{feff}one\r\ntwo\r\n")]);
    notes.edit("w.txt", "one\ntwo", "one\n1.5\ntwo").unwrap();
    assert_eq!(
        notes.change()[0].after.as_deref(),
        Some("\u{feff}one\r\n1.5\r\ntwo\r\n")
    );
    let mut mixed = Notes::with(&[("m.txt", "one\r\ntwo\n")]);
    mixed.edit("m.txt", "two", "2\n3").unwrap();
    assert_eq!(mixed.change()[0].after.as_deref(), Some("one\r\n2\n3\n"));
}

#[test]
fn a_new_file_needs_a_free_name_in_a_folder_that_is_there() {
    let mut notes = Notes::with(&[("a.txt", "one\n")]);
    fs::create_dir(notes.path("plans")).unwrap();
    notes.create("plans/trip.txt", "Rome\n").unwrap();
    for (name, expected) in [
        ("a.txt", CallError::FileExists),
        ("plans/TRIP.txt", CallError::FileExists),
        ("plans", CallError::FileExists),
        ("nowhere/b.txt", CallError::NoSuchFolder),
        ("../b.txt", CallError::NoSuchFolder),
        (".b.txt", CallError::NoSuchFolder),
        ("/b.txt", CallError::NoSuchFolder),
    ] {
        assert_eq!(notes.create(name, "x"), Err(expected), "{name}");
    }
    for name in ["run.sh", "RUN.BAT", "a\u{1b}[2J.txt", "b.txt ", "b."] {
        assert!(
            matches!(
                notes.create(name, "x"),
                Err(CallError::FileNotChangeable(_))
            ),
            "{name}"
        );
    }
    assert_eq!(notes.change().len(), 1);
}

#[test]
fn one_file_is_not_taken_for_two_by_its_spelling() {
    let mut notes = Notes::with(&[("Flat.txt", "900\n")]);
    assert_eq!(
        notes.edit("flat.txt", "900", "950"),
        Err(CallError::NoSuchFile)
    );
    notes.edit("Flat.txt", "900", "950").unwrap();
}

#[cfg(unix)]
#[test]
fn files_that_are_not_plain_notes_are_refused() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let mut notes = Notes::with(&[
        ("real.txt", "x\n"),
        ("two.txt", "x\n"),
        ("run.txt", "x\n"),
        ("locked.txt", "x\n"),
        ("s.py", "x\n"),
    ]);
    symlink(notes.path("real.txt"), notes.path("link.txt")).unwrap();
    fs::hard_link(notes.path("two.txt"), notes.path("also-two.txt")).unwrap();
    fs::write(notes.path("latin.txt"), b"caf\xe9 x\n").unwrap();
    let set = |name: &str, mode| {
        fs::set_permissions(notes.path(name), fs::Permissions::from_mode(mode)).unwrap();
    };
    set("run.txt", 0o744);
    set("locked.txt", 0o444);
    for name in ["link.txt", "two.txt", "run.txt", "locked.txt", "s.py"] {
        assert!(
            matches!(
                notes.edit(name, "x", "y"),
                Err(CallError::FileNotChangeable(_))
            ),
            "{name}"
        );
    }
    assert_eq!(notes.edit("latin.txt", "x", "y"), Err(CallError::NotText));
    assert!(notes.draft.is_empty());
}

#[test]
fn a_change_has_a_largest_size() {
    let mut notes = Notes::with(&[("a.txt", "12345")]);
    notes.draft = FolderDraft::with_limits(ChangeLimits {
        text_bytes: 10,
        files: 2,
    });
    assert_eq!(
        notes.edit("a.txt", "5", "56"),
        Err(CallError::ChangeTooLarge)
    );
    notes.edit("a.txt", "5", "6").unwrap();
    assert_eq!(notes.create("b.txt", "1"), Err(CallError::ChangeTooLarge));
    notes.create("b.txt", "").unwrap();
    assert_eq!(notes.create("c.txt", ""), Err(CallError::ChangeTooLarge));
    assert_eq!(notes.change().len(), 2);
}

use super::*;
use crate::call::{CallError, CallLimits, ProgramDeaths, StopSignal};
use crate::folder::{Folder, READ_TOOL, SEARCH_TOOL};
use crate::folder_draft::{EDIT_TOOL, FolderDraft};
use crate::folder_files::{FileList, FolderFiles};
use serde_json::json;
use std::fs;
use std::time::Duration;
use tempfile::TempDir;

fn stop() -> StopSignal {
    StopSignal::after(Duration::from_secs(30))
}

fn limits() -> CallLimits {
    CallLimits {
        max_result_bytes: 4096,
        stop: stop(),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    }
}

/// Writes `files`, whose folders are made as needed, below a new folder.
fn place_with(files: &[(&str, &str)]) -> TempDir {
    let place = tempfile::tempdir().unwrap();
    write_below(place.path(), files);
    place
}

fn write_below(folder: &Path, files: &[(&str, &str)]) {
    for (path, text) in files {
        let file = folder.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, text).unwrap();
    }
}

fn list_of(folder: &Path) -> FileList {
    FolderFiles::open(folder).unwrap().list(&stop()).unwrap()
}

fn left_out(files: usize, folders: usize, rule_files_not_applied: usize) -> LeftOutByRules {
    LeftOutByRules {
        files,
        folders,
        rule_files_not_applied,
        rules_above_not_read: false,
    }
}

#[test]
fn a_named_folder_is_not_entered_and_a_named_file_is_left_out() {
    let checkout = place_with(&[
        (".git/HEAD", "ref: refs/heads/main"),
        (".gitignore", "# build output\ntarget/\n*.log\n!keep.log\n"),
        ("src/main.rs", "fn main() {}"),
        ("target/debug/main.o", "object"),
        ("target/main.d", "depends"),
        ("run.log", "started"),
        ("keep.log", "kept"),
        ("notes.md", "notes"),
    ]);
    let list = list_of(checkout.path());
    assert_eq!(list.paths, ["keep.log", "notes.md", "src/main.rs"]);
    assert!(list.is_whole);
    // The two files in `target` are not counted, since it was not entered.
    assert_eq!(list.left_out_by_rules, left_out(1, 1, 0));
}

#[test]
fn the_rule_files_above_hold_up_to_the_top_of_the_checkout_and_no_further() {
    let outside = place_with(&[
        (".gitignore", "*.rs\n"),
        ("work/.git", "gitdir: elsewhere"),
        (
            "work/.gitignore",
            "\u{feff}/engine/target/\nsecret.txt\n/src/\n",
        ),
        ("work/engine/.gitignore", "*.tmp\n"),
        ("work/engine/crates/src/lib.rs", "pub fn read() {}"),
        ("work/engine/crates/secret.txt", "a key"),
        ("work/engine/crates/draft.tmp", "draft"),
        ("work/engine/target/debug/lib.o", "object"),
        ("work/engine/build.rs", "fn main() {}"),
    ]);
    let engine = outside.path().join("work/engine");
    let list = list_of(&engine);
    assert_eq!(list.paths, ["build.rs", "crates/src/lib.rs"]);
    assert_eq!(list.left_out_by_rules, left_out(2, 1, 0));

    // `/src/` names a folder at the top alone, and `*.rs` stands above the checkout.
    let crates = engine.join("crates");
    let list = list_of(&crates);
    assert_eq!(list.paths, ["src/lib.rs"]);
    assert_eq!(list.left_out_by_rules, left_out(2, 0, 0));
}

#[test]
fn a_rule_file_below_decides_before_one_above() {
    let checkout = place_with(&[
        (".git/HEAD", "ref: refs/heads/main"),
        (".gitignore", "*.txt\n"),
        ("docs/.gitignore", "!keep.txt\n"),
        ("docs/keep.txt", "kept"),
        ("docs/other.txt", "left out"),
        ("other/keep.txt", "left out too"),
        ("other/read.md", "read"),
    ]);
    let list = list_of(checkout.path());
    assert_eq!(list.paths, ["docs/keep.txt", "other/read.md"]);
    assert_eq!(list.left_out_by_rules, left_out(2, 0, 0));
}

#[test]
fn a_folder_in_no_checkout_follows_no_rule_file() {
    let outside = place_with(&[
        (".gitignore", "*.md\n"),
        ("notes/.gitignore", "build/\n"),
        ("notes/plan.md", "plan"),
        ("notes/build/out.txt", "output"),
    ]);
    let list = list_of(&outside.path().join("notes"));
    assert_eq!(list.paths, ["build/out.txt", "plan.md"]);
    assert_eq!(list.left_out_by_rules, left_out(0, 0, 0));
}

#[test]
fn a_checkout_whose_top_lies_too_far_above_is_none() {
    let checkout = place_with(&[(".git/HEAD", "ref"), (".gitignore", "*.log\n")]);
    let mut deep = checkout.path().to_path_buf();
    for _ in 0..=MAX_FOLDERS_ABOVE {
        deep.push("a");
    }
    write_below(&deep, &[("run.log", "started")]);
    assert_eq!(list_of(&deep).paths, ["run.log"]);
    let one_higher = list_of(deep.parent().unwrap());
    assert!(one_higher.paths.is_empty());
    assert_eq!(one_higher.left_out_by_rules, left_out(1, 0, 0));
}

#[test]
fn a_connected_folder_that_the_rules_above_name_is_read_without_them() {
    // Named itself, named by a rule for everything, and lying in a named folder.
    for (rules, connected) in [
        ("target/\n*.txt\n", "target"),
        ("*\n", "docs"),
        ("/docs/\n*.txt\n", "docs/notes"),
    ] {
        let checkout = place_with(&[(".git/HEAD", "ref"), (".gitignore", rules)]);
        let connected_folder = checkout.path().join(connected);
        write_below(&connected_folder, &[("report.txt", "the report")]);
        let list = list_of(&connected_folder);
        assert_eq!(list.paths, ["report.txt"], "{rules:?}");
        assert_eq!(list.left_out_by_rules, left_out(0, 0, 0), "{rules:?}");
    }

    // The rule files of the folder itself still hold in it.
    let checkout = place_with(&[
        (".git/HEAD", "ref"),
        (".gitignore", "target/\n"),
        ("target/.gitignore", "*.o\n"),
        ("target/main.o", "object"),
        ("target/report.txt", "the report"),
    ]);
    let list = list_of(&checkout.path().join("target"));
    assert_eq!(list.paths, ["report.txt"]);
    assert_eq!(list.left_out_by_rules, left_out(1, 0, 0));

    // A rule that names what is in the folder, and not the folder, holds.
    let checkout = place_with(&[
        (".git/HEAD", "ref"),
        (".gitignore", "data/*\n"),
        ("data/table.csv", "a,b"),
    ]);
    let list = list_of(&checkout.path().join("data"));
    assert!(list.paths.is_empty());
    assert_eq!(list.left_out_by_rules, left_out(1, 0, 0));
}

#[test]
fn what_the_rules_name_counts_toward_no_limit() {
    let checkout = place_with(&[
        (".git/HEAD", "ref: refs/heads/main"),
        (".gitignore", "*.tmp\n"),
        ("kept.txt", "kept"),
    ]);
    const MORE_THAN_ARE_LISTED: usize = 20_050;
    for number in 0..MORE_THAN_ARE_LISTED {
        fs::write(checkout.path().join(format!("{number}.tmp")), "").unwrap();
    }
    let list = list_of(checkout.path());
    assert_eq!(list.paths, ["kept.txt"]);
    assert!(list.is_whole);
    assert_eq!(list.left_out_by_rules, left_out(MORE_THAN_ARE_LISTED, 0, 0));
}

#[test]
fn a_file_the_rules_leave_out_is_not_searched_and_is_read_by_name() {
    let checkout = place_with(&[
        (".git/HEAD", "ref: refs/heads/main"),
        (".gitignore", "*.log\n"),
        ("run.log", "The deposit arrived."),
        ("notes.md", "The deposit is 900."),
    ]);
    let folder = Folder::new(checkout.path().to_path_buf());
    let found = folder
        .call(SEARCH_TOOL, &json!({ "query": "deposit" }), &limits())
        .unwrap();
    assert_eq!(found.text, "notes.md, line 1:\nThe deposit is 900.");
    let read = folder
        .call(READ_TOOL, &json!({ "file": "run.log" }), &limits())
        .unwrap();
    assert_eq!(read.text, "The deposit arrived.");
    // The rule file itself is hidden, as it was before.
    assert!(matches!(
        folder.call(READ_TOOL, &json!({ "file": ".gitignore" }), &limits()),
        Err(CallError::NoSuchFile)
    ));
    let contents = folder.contents(&stop()).unwrap();
    assert_eq!((contents.text_files, contents.other_files), (1, 0));
    assert_eq!(contents.left_out_by_rules, left_out(1, 0, 0));

    // A change to it is prepared by name as well.
    let mut draft = FolderDraft::default();
    let edit = json!({ "file": "run.log", "old_text": "arrived", "new_text": "came" });
    let edited = folder.call_preparing(EDIT_TOOL, &edit, &limits(), &mut draft);
    assert!(edited.is_ok(), "{edited:?}");
}

#[test]
fn a_text_in_utf16_is_read_and_never_changed() {
    let checkout = place_with(&[]);
    let utf16: Vec<u8> = "\u{feff}The deposit arrived.\r\n"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    fs::write(checkout.path().join("note.txt"), &utf16).unwrap();
    let folder = Folder::new(checkout.path().to_path_buf());
    let mut draft = FolderDraft::default();
    let edit = json!({ "file": "note.txt", "old_text": "arrived", "new_text": "came" });
    assert_eq!(
        folder.call_preparing(EDIT_TOOL, &edit, &limits(), &mut draft),
        Err(CallError::FileNotChangeable(
            "a file in UTF-16 is read and not changed".to_string()
        ))
    );
    assert!(draft.is_empty());
    assert_eq!(fs::read(checkout.path().join("note.txt")).unwrap(), utf16);
}

#[test]
fn a_rule_file_that_cannot_be_trusted_is_not_applied_and_that_is_said() {
    let too_large = "a\n".repeat(MAX_RULE_FILE_BYTES as usize / 2 + 1);
    let too_many_lines = "a\n".repeat(MAX_LINES_IN_A_RULE_FILE + 1);
    let unreadable_rules: [(&str, &[u8]); 4] = [
        ("not UTF-8", b"*.log\n\xff\xfe\n"),
        ("too large", too_large.as_bytes()),
        ("too many lines", too_many_lines.as_bytes()),
        ("a range that runs backwards", b"*.log\n[z-a]\n"),
    ];
    for (what, rules) in unreadable_rules {
        let checkout = place_with(&[(".git/HEAD", "ref"), ("run.log", "The deposit arrived.")]);
        fs::write(checkout.path().join(".gitignore"), rules).unwrap();
        let list = list_of(checkout.path());
        assert_eq!(list.paths, ["run.log"], "{what}");
        assert_eq!(list.left_out_by_rules, left_out(0, 0, 1), "{what}");
    }

    let checkout = place_with(&[
        (".git/HEAD", "ref"),
        (".gitignore", "*.log\n"),
        ("sub/.gitignore/inside", "a folder of that name"),
        ("sub/run.log", "The deposit arrived."),
    ]);
    let folder = Folder::new(checkout.path().join("sub"));
    let found = folder
        .call(SEARCH_TOOL, &json!({ "query": "missing" }), &limits())
        .unwrap();
    assert!(
        found.text.contains("[Some ignore rules were not applied.]"),
        "{}",
        found.text
    );
    // The rules above still hold where those of the folder do not.
    assert_eq!(
        folder.contents(&stop()).unwrap().left_out_by_rules,
        left_out(1, 0, 1)
    );

    // A rule file above the folder that is not applied is counted as well.
    let checkout = place_with(&[(".git/HEAD", "ref"), ("sub/run.log", "started")]);
    fs::write(checkout.path().join(".gitignore"), b"*.log\n\xff\n").unwrap();
    let list = list_of(&checkout.path().join("sub"));
    assert_eq!(list.paths, ["run.log"]);
    assert_eq!(list.left_out_by_rules, left_out(0, 0, 1));
}

#[cfg(unix)]
#[test]
fn a_rule_file_that_is_a_link_or_closed_is_not_applied() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let elsewhere = place_with(&[("rules", "*.log\n")]);
    let checkout = place_with(&[(".git/HEAD", "ref"), ("run.log", "started")]);
    let rule_file = checkout.path().join(".gitignore");
    symlink(elsewhere.path().join("rules"), &rule_file).unwrap();
    let list = list_of(checkout.path());
    assert_eq!(list.paths, ["run.log"]);
    assert_eq!(list.left_out_by_rules, left_out(0, 0, 1));

    // A file with a second name could be one never meant to be read as rules.
    fs::remove_file(&rule_file).unwrap();
    fs::hard_link(elsewhere.path().join("rules"), &rule_file).unwrap();
    let list = list_of(checkout.path());
    assert_eq!(list.paths, ["run.log"]);
    assert_eq!(list.left_out_by_rules, left_out(0, 0, 1));

    fs::remove_file(&rule_file).unwrap();
    fs::write(&rule_file, "*.log\n").unwrap();
    assert_eq!(
        list_of(checkout.path()).left_out_by_rules,
        left_out(1, 0, 0)
    );
    fs::set_permissions(&rule_file, fs::Permissions::from_mode(0o000)).unwrap();
    // An administrator's account reads it all the same.
    if fs::read(&rule_file).is_err() {
        let list = list_of(checkout.path());
        assert_eq!(list.paths, ["run.log"]);
        assert_eq!(list.left_out_by_rules, left_out(0, 0, 1));
    }
}

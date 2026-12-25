//! Any two versions of a file, as a person is shown the change from one to the other (specs/0177,
//! CHG-15, CHG-16): every line that differs is there with its number, what is not listed is the
//! same on both sides, and no contents move the cursor or stand where the engine's words do.

#![no_main]

use anet_changes::{Beside, ChangeRecord, Direction, NewChange, view, visible};
use anet_connections::{FileChange, FolderChange, SourceChange};
use chrono::DateTime;
use libfuzzer_sys::fuzz_target;
use std::path::PathBuf;

/// A place in the text, how many of its characters go, and what comes there.
type Edit<'text> = (usize, u8, &'text str);

fuzz_target!(|input: (&str, Option<&str>, Option<Vec<Edit>>)| {
    let (name, before, edits) = input;
    let after = edits.map(|edits| edited(before.unwrap_or_default(), &edits));
    let after = after.as_deref();
    if before == after {
        return;
    }
    let file = FileChange {
        file: name.to_string(),
        before: before.map(str::to_string),
        after: after.map(str::to_string),
    };
    let change = NewChange {
        person: "p".to_string(),
        connection: "notes".to_string(),
        place: PathBuf::from("/notes"),
        read_before: Vec::new(),
        change: SourceChange::Folder(FolderChange { files: vec![file] }),
    };
    let record = ChangeRecord::new(1, DateTime::UNIX_EPOCH, change);
    let shown = view(&record, Direction::Make, &Beside::default()).expect("a waiting change shows");
    assert!(
        shown
            .chars()
            .all(|character| character == '\n' || !character.is_control())
    );

    let (_, contents) = shown
        .split_once("\n\n")
        .expect("the file stands below the heading");
    let mut lines = contents.split('\n');
    let heading = lines.next().expect("a file has a heading");
    assert!(heading.ends_with(&format!(" file {}", visible(name))));
    let (old, new) = (lines_of(before), lines_of(after));
    let (mut removed, mut added) = (vec![false; old.len()], vec![false; new.len()]);
    for line in lines {
        assert!(line.starts_with("  "), "{line:?}");
        let (side, listed) = match &line[..4] {
            "  - " => (&old, &mut removed),
            "  + " => (&new, &mut added),
            "    " if line.len() > 10 => {
                let (_, text) = numbered(line);
                assert!(new.iter().any(|line| is_shown_as(line, text)), "{line:?}");
                continue;
            }
            _ => continue,
        };
        let (number, text) = numbered(line);
        assert!(is_shown_as(side[number - 1], text), "{line:?}");
        assert!(!listed[number - 1], "{line:?} is listed twice");
        listed[number - 1] = true;
    }
    assert_eq!(unlisted(&old, &removed), unlisted(&new, &added));
});

fn edited(text: &str, edits: &[Edit]) -> String {
    let mut characters: Vec<char> = text.chars().collect();
    for &(place, removed, added) in edits {
        let start = place % (characters.len() + 1);
        let end = characters.len().min(start + usize::from(removed));
        characters.splice(start..end, added.chars());
    }
    characters.into_iter().collect()
}

fn lines_of(text: Option<&str>) -> Vec<&str> {
    let text = text.unwrap_or_default();
    if text.is_empty() {
        return Vec::new();
    }
    text.strip_suffix('\n')
        .unwrap_or(text)
        .split('\n')
        .collect()
}

fn numbered(line: &str) -> (usize, &str) {
    let (number, text) = line[4..]
        .trim_start()
        .split_once("  ")
        .expect("a number stands before the text");
    (number.parse().expect("a line has a number"), text)
}

/// The end of a Windows line is said once for the whole file.
fn is_shown_as(line: &str, text: &str) -> bool {
    visible(line) == text
        || line
            .strip_suffix('\r')
            .is_some_and(|line| visible(line) == text)
}

fn unlisted<'text>(lines: &[&'text str], listed: &[bool]) -> Vec<&'text str> {
    let lines = lines.iter().zip(listed);
    lines
        .filter(|(_, listed)| !**listed)
        .map(|(line, _)| *line)
        .collect()
}

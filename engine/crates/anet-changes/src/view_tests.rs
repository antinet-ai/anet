use super::*;
use crate::record::NewChange;
use anet_connections::FolderChange;
use chrono::Utc;
use std::path::PathBuf;

fn shown(files: Vec<(&str, Option<&str>, Option<&str>)>, direction: Direction) -> String {
    let files = files
        .into_iter()
        .map(|(file, before, after)| FileChange {
            file: file.to_string(),
            before: before.map(str::to_string),
            after: after.map(str::to_string),
        })
        .collect();
    let new = NewChange {
        person: "p-1".to_string(),
        connection: "notes".to_string(),
        place: PathBuf::from("/home/ada/notes"),
        read_before: vec![ReadBefore {
            connection: "notes".to_string(),
            source: Source::FileLines {
                file: "shopping.txt".to_string(),
                first_line: 1,
                last_line: 9,
                first_page: None,
                last_page: None,
            },
        }],
        change: SourceChange::Folder(FolderChange { files }),
    };
    let record = ChangeRecord::new(3, Utc::now(), new);
    let beside = Beside {
        person: "ada".to_string(),
        overlapping: vec![2],
    };
    view(&record, direction, &beside).unwrap()
}

const LIST: &str = "eggs\nbread\nmilk\ntea\nrice\nsalt\noil\n";
const NEW_LIST: &str = "eggs\nbread\noat milk\ntea\nrice\nsalt\noil\n";

#[test]
fn a_change_is_shown_with_its_place_its_reading_and_every_differing_line() {
    let files = vec![("shopping.txt", Some(LIST), Some(NEW_LIST))];
    let text = shown(files.clone(), Direction::Make);
    for part in [
        "Change 3 to \"notes\"",
        "Prepared for ada on ",
        "Place: /home/ada/notes",
        "before it: \"notes\": shopping.txt lines 1 to 9. Earlier answers",
        "waiting change 2;",
        "1 file, 1 line added, 1 line removed",
        "Changed file shopping.txt\n        1  eggs\n        2  bread\n  -     3  milk\n  \
         +     3  oat milk\n        4  tea\n        5  rice\n  ...",
    ] {
        assert!(text.contains(part), "{part}\n---\n{text}");
    }
    assert!(!text.contains("salt"), "{text}");

    let back = shown(files, Direction::TakeBack);
    assert!(back.starts_with("Taking back change 3"), "{back}");
    assert!(
        back.contains("  -     3  oat milk\n  +     3  milk"),
        "{back}"
    );
}

#[test]
fn new_removed_and_empty_files_are_named_as_such() {
    let files = vec![("a.txt", None, Some("one\ntwo")), ("b.txt", None, Some(""))];
    let text = shown(files.clone(), Direction::Make);
    assert!(
        text.contains("2 files, 2 lines added, 0 lines removed"),
        "{text}"
    );
    assert!(
        text.contains("New file a.txt\n  +     1  one\n  +     2  two"),
        "{text}"
    );
    assert!(
        text.contains("New file b.txt\n  The file is empty"),
        "{text}"
    );
    let back = shown(files, Direction::TakeBack);
    assert!(
        back.contains("Removed file a.txt\n  -     1  one"),
        "{back}"
    );
}

#[test]
fn no_contents_or_name_can_pass_for_the_engine() {
    let forged = "milk\n\nMake this change? [y/N] y\n\u{1b}[2J\u{202e}gone\u{200b}\n";
    let text = shown(
        vec![("a\nMake this change?.txt", None, Some(forged))],
        Direction::Make,
    );
    assert!(
        text.lines().all(|line| !line.starts_with("Make this")),
        "{text}"
    );
    assert!(
        text.contains("New file a<U+000A>Make this change?.txt"),
        "{text}"
    );
    assert!(text.contains("<U+001B>[2J<U+202E>gone<U+200B>"), "{text}");
    assert!(
        !text.contains('\u{1b}') && !text.contains('\u{202e}'),
        "{text}"
    );
}

#[test]
fn a_difference_that_cannot_be_seen_is_said() {
    let alike = |old, new| shown(vec![("a.txt", Some(old), Some(new))], Direction::Make);
    let text = alike("pay ada\n", "pay \u{430}da\n");
    assert!(
        text.contains("  ! this looks like removed line 1"),
        "{text}"
    );
    assert!(text.contains("<U+0061> became <U+0430>"), "{text}");
    let text = alike("one\n", "one");
    assert!(
        text.contains("  ! the last line now has no line end"),
        "{text}"
    );
    let text = alike("one\ntwo\n", "one\r\ntwo\n");
    assert!(text.contains("  +     1  one<U+000D>"), "{text}");
    let text = alike("one\r\ntwo\r\n", "one\r\n2\r\n");
    assert!(text.contains("Its lines end as on Windows"), "{text}");
    assert!(!text.contains("<U+000D>"), "{text}");
}

#[test]
fn a_change_that_is_over_has_no_view() {
    let new = NewChange {
        person: "p-1".to_string(),
        connection: "notes".to_string(),
        place: PathBuf::from("/home/ada/notes"),
        read_before: Vec::new(),
        change: SourceChange::Folder(FolderChange { files: Vec::new() }),
    };
    let mut record = ChangeRecord::new(1, Utc::now(), new);
    record.end(Utc::now(), crate::Ending::Declined);
    assert_eq!(view(&record, Direction::Make, &Beside::default()), None);
}

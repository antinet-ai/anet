use super::*;
use crate::call::ProgramDeaths;
use crate::call::StopSignal;
use std::fs;
use std::time::Duration;
use tempfile::TempDir;

fn limits(max_result_bytes: usize) -> CallLimits {
    CallLimits {
        max_result_bytes,
        stop: StopSignal::after(Duration::from_secs(30)),
        deaths: ProgramDeaths::default(),
    }
}

fn folder_with(files: &[(&str, &str)]) -> (TempDir, Folder) {
    let place = tempfile::tempdir().unwrap();
    for (name, text) in files {
        fs::write(place.path().join(name), text).unwrap();
    }
    let folder = Folder::new(place.path().to_path_buf());
    (place, folder)
}

#[test]
fn a_search_returns_passages_and_the_lines_they_came_from() {
    let (_place, folder) = folder_with(&[
        (
            "flat.txt",
            "Flat 4\n\nThe deposit is 900.\nIt is paid back in March.",
        ),
        ("trip.txt", "Trains leave at nine."),
    ]);
    let result = folder
        .call(SEARCH_TOOL, &json!({ "query": "deposit" }), &limits(4096))
        .unwrap();
    assert_eq!(
        result.text,
        "flat.txt, lines 3 to 4:\nThe deposit is 900.\nIt is paid back in March."
    );
    assert_eq!(result.sources, [lines_of("flat.txt", 3, 4)]);
    assert!(!result.was_cut);
}

#[test]
fn a_search_that_finds_nothing_says_so_and_names_no_source() {
    let (place, folder) = folder_with(&[("trip.txt", "Trains leave at nine.")]);
    fs::write(place.path().join("photo.jpg"), b"\xff\xd8\0").unwrap();
    let result = folder
        .call(SEARCH_TOOL, &json!({ "query": "deposit" }), &limits(4096))
        .unwrap();
    assert!(result.text.starts_with("No text holds any of these words."));
    assert!(result.text.contains("[1 files could not be read as text.]"));
    assert!(result.text.contains("trip.txt"));
    assert!(result.sources.is_empty());
}

#[test]
fn a_result_stays_within_its_limit_and_says_when_it_is_cut() {
    let line = "the deposit is mentioned here with some more words\n";
    let text = format!("{}\n", line.repeat(20)).repeat(20);
    let (_place, folder) = folder_with(&[("long.txt", &text), ("wide.txt", &"ş".repeat(9000))]);
    for max_result_bytes in [700, 1500, 4096] {
        let limits = limits(max_result_bytes);
        let found = folder
            .call(SEARCH_TOOL, &json!({ "query": "deposit" }), &limits)
            .unwrap();
        assert!(found.text.contains("[More passages hold"));
        let read = folder
            .call(READ_TOOL, &json!({ "file": "long.txt" }), &limits)
            .unwrap();
        assert!(read.text.contains("[Cut after line"));
        let wide = folder
            .call(READ_TOOL, &json!({ "file": "wide.txt" }), &limits)
            .unwrap();
        assert!(wide.text.contains("[Line 1 of 1 is too long"));
        for result in [found, read, wide] {
            assert!(result.was_cut);
            assert!(
                result.text.len() <= max_result_bytes,
                "{}",
                result.text.len()
            );
        }
    }
}

#[test]
fn reading_on_from_a_cut_gives_the_whole_file() {
    let text: String = (1..=400).map(|line| format!("line {line}\n")).collect();
    let (_place, folder) = folder_with(&[("list.txt", &text)]);
    let mut first_line = 1;
    let mut read_text = String::new();
    loop {
        let arguments = json!({ "file": "list.txt", "first_line": first_line });
        let result = folder.call(READ_TOOL, &arguments, &limits(1000)).unwrap();
        let [Source::FileLines { last_line, .. }] = result.sources[..] else {
            panic!("{:?}", result.sources);
        };
        if !result.was_cut {
            read_text.push_str(&result.text);
            break;
        }
        let (shown, _) = result.text.split_once("\n\n[").unwrap();
        read_text.push_str(shown);
        read_text.push('\n');
        first_line = last_line + 1;
    }
    assert_eq!(read_text, text);
}

#[test]
fn a_range_of_lines_is_read_and_a_wrong_one_is_refused() {
    let (_place, folder) = folder_with(&[("a.txt", "one\ntwo\nthree\n"), ("empty.txt", "")]);
    let read = |arguments: Value| folder.call(READ_TOOL, &arguments, &limits(1000));
    let result = read(json!({ "file": "a.txt", "first_line": 2, "last_line": 9 })).unwrap();
    assert_eq!(result.text, "two\nthree\n");
    assert_eq!(result.sources, [lines_of("a.txt", 2, 3)]);
    assert_eq!(
        read(json!({ "file": "empty.txt" })).unwrap().text,
        "The file is empty."
    );
    assert!(matches!(
        read(json!({ "file": "a.txt", "first_line": 4 })),
        Err(CallError::PastTheEnd { line_count: 3 })
    ));
    for arguments in [
        json!({ "file": "a.txt", "first_line": 0 }),
        json!({ "file": "a.txt", "first_line": 3, "last_line": 2 }),
        json!({ "file": "a.txt", "extra": 1 }),
        json!({}),
        json!("a.txt"),
    ] {
        assert!(matches!(read(arguments), Err(CallError::Arguments(_))));
    }
}

#[test]
fn only_the_listed_tools_exist() {
    let (_place, folder) = folder_with(&[]);
    let names: Vec<String> = folder.tools().into_iter().map(|tool| tool.name).collect();
    assert_eq!(names, [SEARCH_TOOL, READ_TOOL]);
    assert!(matches!(
        folder.call("write", &json!({}), &limits(1000)),
        Err(CallError::UnknownTool)
    ));
}

#[test]
fn a_folder_that_is_gone_is_an_error() {
    let (place, folder) = folder_with(&[]);
    drop(place);
    assert!(matches!(
        folder.call(SEARCH_TOOL, &json!({ "query": "a" }), &limits(1000)),
        Err(CallError::FolderUnavailable(_))
    ));
}

#[test]
fn the_contents_are_counted_by_what_can_be_read() {
    let long = "ş".repeat(4000);
    let (place, folder) = folder_with(&[("a.txt", "one"), ("empty.md", ""), ("long.txt", &long)]);
    fs::write(place.path().join("photo.jpg"), b"\xff\xd8\0").unwrap();
    fs::write(place.path().join("old.txt"), b"caf\xe9 au lait").unwrap();
    fs::write(place.path().join(".secret"), "hidden").unwrap();
    let contents = folder.contents(&limits(1).stop).unwrap();
    assert_eq!((contents.text_files, contents.other_files), (3, 2));
    assert!(contents.is_whole);
}

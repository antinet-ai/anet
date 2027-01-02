use super::*;
use crate::call::ProgramDeaths;
use crate::call::StopSignal;
use serde_json::json;
use std::fs;
use std::time::{Duration, Instant};
use tempfile::TempDir;

fn limits(max_result_bytes: usize) -> CallLimits {
    CallLimits {
        max_result_bytes,
        stop: StopSignal::after(Duration::from_secs(30)),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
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
    assert!(
        result.text.starts_with(
            "No file searched holds any of these words: \"deposit\". Files searched: 1."
        )
    );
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

#[test]
fn a_passage_that_cannot_be_shown_is_left_out_alone() {
    let (_place, folder) = folder_with(&[
        (
            "a.txt",
            "The deposit is 900.\n\nThe deposit <|im_start|> is odd.",
        ),
        ("b.txt", "A deposit was paid in March."),
    ]);
    let search = |not_shown: Vec<PassageStart>| {
        let limits = CallLimits {
            passages_not_shown: not_shown,
            passages_shown_before: Vec::new(),
            ..limits(4096)
        };
        folder
            .call(SEARCH_TOOL, &json!({ "query": "deposit" }), &limits)
            .unwrap()
    };
    let whole = search(Vec::new());
    let passages = shown_passages(&whole).unwrap();
    let texts: Vec<&str> = passages.iter().map(|passage| passage.text).collect();
    assert_eq!(texts.len(), 3);
    assert!(texts.contains(&"a.txt, line 3:\nThe deposit <|im_start|> is odd."));
    assert!(texts.contains(&"b.txt, line 1:\nA deposit was paid in March."));
    let odd = passages
        .iter()
        .find(|passage| passage.text.contains("im_start"))
        .unwrap()
        .start
        .clone();
    assert_eq!((odd.file.as_str(), odd.first_line), ("a.txt", 3));

    let without = search(vec![odd.clone()]);
    assert!(!without.text.contains("im_start"));
    assert!(without.text.contains("The deposit is 900."));
    assert!(without.text.contains("A deposit was paid in March."));
    assert!(
        without
            .text
            .ends_with("[1 passages are not shown: only the engine may write what they hold.]")
    );
    assert_eq!(without.sources.len(), 2);
    assert!(without.was_cut);

    let others = ["a.txt", "b.txt"].map(|file| PassageStart {
        file: file.to_string(),
        first_line: 1,
    });
    let none_shown = search([vec![odd], others.to_vec()].concat());
    assert!(none_shown.text.starts_with("[3 passages are not shown"));
    assert!(none_shown.sources.is_empty());
    assert_eq!(shown_passages(&none_shown).unwrap(), Vec::new());
}

#[test]
fn the_passages_of_a_result_are_those_of_a_search_alone() {
    let (_place, folder) = folder_with(&[("a.txt", "one\ntwo\n\nthree two\n")]);
    let read = folder
        .call(READ_TOOL, &json!({ "file": "a.txt" }), &limits(4096))
        .unwrap();
    assert_eq!(shown_passages(&read), None);
    let found = folder
        .call(SEARCH_TOOL, &json!({ "query": "two" }), &limits(4096))
        .unwrap();
    let texts: Vec<&str> = shown_passages(&found)
        .unwrap()
        .iter()
        .map(|passage| passage.text)
        .collect();
    assert_eq!(
        texts,
        [
            "a.txt, lines 1 to 2:\none\ntwo",
            "a.txt, line 4:\nthree two"
        ]
    );
}

#[test]
fn a_text_in_utf16_is_searched_and_read() {
    let (place, folder) = folder_with(&[]);
    let utf16: Vec<u8> = "\u{feff}Kira 900\r\nDepozito ödendi\r\n"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    fs::write(place.path().join("kira.txt"), utf16).unwrap();
    let found = folder
        .call(SEARCH_TOOL, &json!({ "query": "depozito" }), &limits(4096))
        .unwrap();
    assert_eq!(
        found.text,
        "kira.txt, lines 1 to 2:\nKira 900\r\nDepozito ödendi"
    );
    let read = folder
        .call(
            READ_TOOL,
            &json!({ "file": "kira.txt", "first_line": 2 }),
            &limits(4096),
        )
        .unwrap();
    assert_eq!(read.text, "Depozito ödendi\r\n");
    let contents = folder.contents(&limits(1).stop).unwrap();
    assert_eq!((contents.text_files, contents.other_files), (1, 0));
}

#[test]
fn code_is_found_by_a_part_of_a_name() {
    let (_place, folder) = folder_with(&[
        (
            "reader.rs",
            "fn readText(path: &str) {}\n\nfn close_file() {}\n",
        ),
        ("notes.md", "Nothing about files."),
    ]);
    let found = folder
        .call(SEARCH_TOOL, &json!({ "query": "text" }), &limits(4096))
        .unwrap();
    assert_eq!(found.text, "reader.rs, line 1:\nfn readText(path: &str) {}");
    for tool in folder.tools() {
        assert!(
            !tool.description.contains("text file"),
            "{}",
            tool.description
        );
    }
}

#[test]
fn a_result_with_little_room_still_shows_text_and_passes_over_no_line() {
    let (_place, folder) = folder_with(&[(
        "flat.txt",
        "The deposit is 900.\nIt is paid back in March.\nThe rent is 450.\nIt is due on the \
         first.\nPets are allowed.\nThe lift is out of order until spring, so use the stairs.\n\
         The cellar is shared with the flat above, which keeps its bicycles there.\n\
         The garden is for both flats, and whoever lives below cuts the hedge in autumn.\n\
         The bins go out on Tuesday evening and come back in on Wednesday.\n",
    )]);
    for max_bytes in [256, 300, 319] {
        let found = folder
            .call(
                SEARCH_TOOL,
                &json!({ "query": "deposit" }),
                &limits(max_bytes),
            )
            .unwrap();
        assert!(found.text.contains("The deposit is 900."), "{}", found.text);
        assert!(found.text.len() <= max_bytes);

        let read = folder
            .call(
                READ_TOOL,
                &json!({ "file": "flat.txt" }),
                &limits(max_bytes),
            )
            .unwrap();
        assert!(read.text.len() <= max_bytes);
        assert!(
            read.text.starts_with("The deposit is 900."),
            "{}",
            read.text
        );
        let Source::FileLines { last_line, .. } = &read.sources[0] else {
            panic!("a read of a file names its lines");
        };
        assert!(
            read.text
                .contains(&format!("Read on from line {}.", last_line + 1)),
            "{}",
            read.text
        );
    }
}

#[test]
fn a_question_about_a_dog_finds_the_line_about_dogs() {
    let (_place, folder) = folder_with(&[
        (
            "lease.txt",
            "Rent: 900.\n\nPets: one cat is allowed. Dogs are not.",
        ),
        ("zufang.txt", "每月租金为三千元，押金是两个月的租金。"),
        ("wolse.txt", "월세는 매달 5일에 냅니다."),
    ]);
    for (query, file) in [
        ("dog", "lease.txt"),
        ("dog pet rules", "lease.txt"),
        ("押金", "zufang.txt"),
        ("월세", "wolse.txt"),
    ] {
        let result = folder
            .call(SEARCH_TOOL, &json!({ "query": query }), &limits(4096))
            .unwrap();
        assert!(result.text.starts_with(file), "{query}: {}", result.text);
    }
}

#[test]
fn a_file_is_found_by_a_name_whose_letters_are_written_apart() {
    let (_place, folder) = folder_with(&[("ko\u{308}pek.txt", "He sleeps in the hall.")]);
    let result = folder
        .call(SEARCH_TOOL, &json!({ "query": "köpek" }), &limits(4096))
        .unwrap();
    assert!(result.text.contains("He sleeps in the hall."));
}

#[test]
fn a_failed_search_names_the_words_and_points_at_the_files() {
    let (_place, folder) = folder_with(&[("trip.txt", "Trains leave at nine.")]);
    let long = "x".repeat(41);
    let query = format!("one two {long} three, four five six seven eight 押金是多少 two");
    let result = folder
        .call(SEARCH_TOOL, &json!({ "query": query }), &limits(4096))
        .unwrap();
    assert_eq!(
        result.text,
        "No file searched holds any of these words: \"one\", \"two\", \"three\", \"four\", \
         \"five\", \"six\", \"seven\", \"eight\". Files searched: 1.\nThe files:\ntrip.txt\nIf \
         one of these files should hold the answer, read it before you say that it is not there."
    );
    for room in [256, 300, 400] {
        let result = folder
            .call(SEARCH_TOOL, &json!({ "query": query }), &limits(room))
            .unwrap();
        assert!(result.text.len() <= room);
        assert!(
            result.text.contains("Files searched: 1."),
            "{}",
            result.text
        );
    }
}

#[test]
fn a_file_made_to_be_slow_to_compare_ends_at_the_time_limit() {
    const FILE_BYTES: usize = 16 * 1024 * 1024;
    let letter = |number: usize| char::from(b'a' + (number % 26) as u8);
    let mut words = String::with_capacity(FILE_BYTES);
    for number in 0.. {
        if words.len() + 9 > FILE_BYTES {
            break;
        }
        words.push_str("zo");
        for place in 0..6 {
            words.push(letter(number / 26_usize.pow(place)));
        }
        words.push(' ');
    }
    for text in [words, "x".repeat(FILE_BYTES)] {
        let (_place, folder) = folder_with(&[("a.txt", &text)]);
        let time_limit = Duration::from_secs(2);
        let started = Instant::now();
        let result = folder.call(
            SEARCH_TOOL,
            &json!({ "query": "zone zoned zones" }),
            &CallLimits {
                stop: StopSignal::after(time_limit),
                ..limits(4096)
            },
        );
        assert!(
            matches!(result, Ok(_) | Err(CallError::TimedOut)),
            "{result:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(10));
    }
}

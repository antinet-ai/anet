//! A search begins with the start of the file that describes the folder (specs/0201, WIC-7),
//! and the tools say what the folder holds (WIC-1).

use super::*;
use crate::call::{ProgramDeaths, StopSignal};
use serde_json::json;
use std::fs;
use std::path::Path;
use std::time::Duration;
use tempfile::TempDir;

const README: &str = "# Ledgerline\n\nKeeps the expenses of a household in one file.\n\n## Use\n\n\
                      Run it with a month.\n";

fn limits(max_result_bytes: usize) -> CallLimits {
    CallLimits {
        max_result_bytes,
        stop: StopSignal::after(Duration::from_secs(30)),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    }
}

fn write(place: &Path, file: &str, text: &str) {
    let path = place.join(file);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn folder_with(files: &[(&str, &str)]) -> (TempDir, Folder) {
    let place = tempfile::tempdir().unwrap();
    for (file, text) in files {
        write(place.path(), file, text);
    }
    let folder = Folder::new(place.path().to_path_buf());
    (place, folder)
}

fn search(folder: &Folder, query: &str, limits: &CallLimits) -> CallResult {
    folder
        .call(SEARCH_TOOL, &json!({ "query": query }), limits)
        .unwrap()
}

#[test]
fn a_search_begins_with_the_start_of_the_file_that_describes_the_folder() {
    let (_place, folder) = folder_with(&[
        ("README.md", README),
        (
            "inner/README.md",
            "# Chartkit\n\nA project that draws charts.\n",
        ),
        ("inner/guide.md", "Share a project with others.\n"),
    ]);
    let result = search(&folder, "project", &limits(4096));
    assert_eq!(
        result.text,
        "README.md, lines 1 to 7:\n# Ledgerline\n\nKeeps the expenses of a household in one \
         file.\n\n## Use\n\nRun it with a month.\n\n\
         inner/README.md, line 3:\nA project that draws charts.\n\n\
         inner/guide.md, line 1:\nShare a project with others."
    );
    assert_eq!(
        result.sources,
        [
            lines_of("README.md", 1, 7),
            lines_of("inner/README.md", 3, 3),
            lines_of("inner/guide.md", 1, 1)
        ]
    );
    let texts: Vec<&str> = shown_passages(&result)
        .unwrap()
        .iter()
        .map(|passage| passage.text)
        .collect();
    assert_eq!(texts.len(), 3);
    assert!(texts[0].ends_with("Run it with a month."), "{}", texts[0]);
    assert_eq!(
        texts[2],
        "inner/guide.md, line 1:\nShare a project with others."
    );
}

#[test]
fn what_the_start_shows_is_not_shown_again_below_it() {
    let (_place, folder) = folder_with(&[("README.md", README), ("b.txt", "Other expenses.\n")]);
    let result = search(&folder, "expenses", &limits(4096));
    assert_eq!(
        result.sources,
        [lines_of("README.md", 1, 7), lines_of("b.txt", 1, 1)]
    );
    assert_eq!(result.text.matches("Keeps the expenses").count(), 1);
}

#[test]
fn any_file_at_the_top_whose_name_begins_with_readme_counts_and_the_first_is_taken() {
    for name in ["README", "readme.txt", "ReadMe.rst", "README-first.md"] {
        let (_place, folder) = folder_with(&[(name, "What this is.\n"), ("a.txt", "A word.\n")]);
        let result = search(&folder, "word", &limits(4096));
        assert_eq!(result.sources[0], lines_of(name, 1, 1), "{name}");
    }
    let (place, folder) = folder_with(&[
        ("README.txt", "The second by name.\n"),
        ("README.md", "The first by name.\n"),
        ("a.txt", "A word.\n"),
    ]);
    let result = search(&folder, "word", &limits(4096));
    assert!(
        result
            .text
            .starts_with("README.md, line 1:\nThe first by name.\n\n")
    );
    // One that is no text is passed over for the next.
    fs::write(place.path().join("README.jpg"), b"\xff\xd8\0").unwrap();
    let result = search(&folder, "word", &limits(4096));
    assert_eq!(result.sources[0], lines_of("README.md", 1, 1));
}

#[test]
fn a_folder_without_such_a_file_at_its_top_is_searched_as_before() {
    let (_place, folder) = folder_with(&[
        ("inner/README.md", "What the inner folder is.\n"),
        ("NOTREADME.md", "Not it.\n"),
        ("a.txt", "A word.\n"),
        ("README.d/b.txt", "In a folder of that name.\n"),
    ]);
    let result = search(&folder, "word", &limits(4096));
    assert_eq!(result.text, "a.txt, line 1:\nA word.");
    let (_place, empty) = folder_with(&[("README.md", " \n\n"), ("a.txt", "A word.\n")]);
    assert_eq!(
        search(&empty, "word", &limits(4096)).text,
        "a.txt, line 1:\nA word."
    );
}

#[test]
fn a_long_file_is_cut_at_the_end_of_a_line() {
    let lines: String = (1..=200)
        .map(|line| format!("Line {line} of the file.\n"))
        .collect();
    let (_place, folder) = folder_with(&[("README.md", &lines), ("a.txt", "A word.\n")]);
    let result = search(&folder, "word", &limits(8192));
    let passages = shown_passages(&result).unwrap();
    let start = passages[0].text;
    let Source::FileLines { last_line, .. } = result.sources[0] else {
        panic!("{:?}", result.sources);
    };
    assert!(
        start.len() <= 1200 + "README.md, lines 1 to 99:\n".len(),
        "{}",
        start.len()
    );
    assert!(
        start.ends_with(&format!("Line {last_line} of the file.")),
        "{start}"
    );
    assert!(last_line > 40 && last_line < 60, "{last_line}");

    // A first line that does not fit whole is no start: only what the search finds is shown.
    let one_line = "filler ".repeat(400);
    let (_place, folder) = folder_with(&[("README.md", &one_line), ("a.txt", "A word.\n")]);
    let result = search(&folder, "word", &limits(8192));
    assert_eq!(result.text, "a.txt, line 1:\nA word.");
}

#[test]
fn a_later_search_of_the_same_answer_leaves_the_start_out() {
    let (_place, folder) = folder_with(&[("README.md", README), ("a.txt", "A word.\n")]);
    let shown_before = CallLimits {
        passages_shown_before: vec![PassageStart {
            file: "README.md".to_string(),
            first_line: 1,
        }],
        ..limits(4096)
    };
    assert_eq!(
        search(&folder, "word", &shown_before).text,
        "a.txt, line 1:\nA word."
    );
    // A passage of the same file that begins further down is not the start.
    let other_shown = CallLimits {
        passages_shown_before: vec![PassageStart {
            file: "README.md".to_string(),
            first_line: 3,
        }],
        ..limits(4096)
    };
    assert!(
        search(&folder, "word", &other_shown)
            .text
            .starts_with("README.md, lines 1 to 7:")
    );
}

#[test]
fn a_start_the_model_cannot_be_shown_is_left_out_and_counted() {
    let (_place, folder) = folder_with(&[
        ("README.md", "What <|im_start|> this is.\n"),
        ("a.txt", "A word.\n"),
    ]);
    let whole = search(&folder, "word", &limits(4096));
    let start = shown_passages(&whole).unwrap()[0].start.clone();
    assert_eq!((start.file.as_str(), start.first_line), ("README.md", 1));
    let without = CallLimits {
        passages_not_shown: vec![start],
        ..limits(4096)
    };
    assert_eq!(
        search(&folder, "word", &without).text,
        "a.txt, line 1:\nA word.\n\n[1 passages are not shown: only the engine may write what \
         they hold.]"
    );
    // Where the start also holds the searched words, both are left out and counted once.
    let both = CallLimits {
        passages_not_shown: vec![PassageStart {
            file: "README.md".to_string(),
            first_line: 1,
        }],
        ..limits(4096)
    };
    let result = search(&folder, "this", &both);
    assert_eq!(
        result.text,
        "[1 passages are not shown: only the engine may write what they hold.]"
    );
}

#[test]
fn a_search_that_finds_nothing_still_begins_with_the_start() {
    let (_place, folder) = folder_with(&[("README.md", README), ("a.txt", "A word.\n")]);
    let result = search(&folder, "project", &limits(4096));
    assert!(
        result
            .text
            .starts_with("README.md, lines 1 to 7:\n# Ledgerline\n")
    );
    assert!(
        result
            .text
            .contains("\n\nNo text holds any of these words. Files searched: 2.")
    );
    assert_eq!(result.sources, [lines_of("README.md", 1, 7)]);
    assert_eq!(shown_passages(&result).unwrap().len(), 1);
}

#[test]
fn a_result_with_the_start_is_no_longer_than_its_limit() {
    let line = "the deposit is mentioned here with some more words\n";
    let long = format!("{}\n", line.repeat(20)).repeat(20);
    let readme: String = (1..=200)
        .map(|line| format!("Line {line} about the folder.\n"))
        .collect();
    let (_place, folder) = folder_with(&[("README.md", &readme), ("long.txt", &long)]);
    for max_result_bytes in [256, 400, 700, 1500, 4096, 32 * 1024] {
        for query in ["deposit", "absent"] {
            let result = search(&folder, query, &limits(max_result_bytes));
            assert!(
                result.text.len() <= max_result_bytes,
                "{query} {max_result_bytes}: {}",
                result.text.len()
            );
            // Also a passage that was cut is told from the others.
            let passages = shown_passages(&result).unwrap();
            assert_eq!(
                passages.len(),
                result.sources.len(),
                "{query} {max_result_bytes}"
            );
        }
    }
    let roomy = search(&folder, "deposit", &limits(4096));
    assert_eq!(roomy.sources[0], lines_of("README.md", 1, 46));
    assert!(roomy.sources.len() > 1, "{:?}", roomy.sources);
}

#[test]
fn the_tools_say_what_the_folder_holds() {
    let place = tempfile::tempdir().unwrap();
    let path = place.path().join("ledgerline");
    for (file, text) in [
        ("README.md", README),
        ("src/cli.py", "print(1)\n"),
        ("src/sum.py", "x = 1\n"),
    ] {
        write(&path, file, text);
    }
    fs::write(path.join("photo.jpg"), b"\xff\xd8\0").unwrap();
    let folder = Folder::new(path);
    let stop = StopSignal::after(Duration::from_secs(30));
    let (contents, description) = folder.described_contents(&stop).unwrap();
    assert_eq!((contents.text_files, contents.other_files), (3, 1));
    assert_eq!(folder.contents(&stop).unwrap(), contents);
    let described = folder.clone().described_as(description);
    let [search, read] = &described.tools()[..] else {
        panic!("two tools");
    };
    assert_eq!(
        search.description,
        "Search the files of the folder \"ledgerline\", which the person who asks has connected. \
         It holds 3 files that can be read, most of them .py and .md files. At its top are the \
         file README.md and the folder src. Call it before answering whenever a question is \
         about this folder, what it is for or anything in it, also where a general answer is at \
         hand. Returns the best passages with their file and line numbers. What the files do \
         not say is not known: say so and do not guess."
    );
    assert_eq!(
        read.description,
        "Read a file of the folder \"ledgerline\", whole or from one line to another. A file at \
         its top can be read by its name."
    );
    assert_eq!(
        read.parameters["properties"]["file"]["description"],
        "The file's name, as search returned it or as the folder's top names it"
    );
    // The file at the top is read by the name the description gives.
    let top = described
        .call(
            READ_TOOL,
            &json!({ "file": "README.md", "last_line": 1 }),
            &limits(4096),
        )
        .unwrap();
    assert_eq!(top.text, "# Ledgerline\n");

    let [search, read] = &folder.tools()[..] else {
        panic!("two tools");
    };
    assert!(
        search.description.starts_with(
            "Search the files of the folder \"ledgerline\", which the person who asks has \
             connected. Call it before answering"
        ),
        "{}",
        search.description
    );
    assert_eq!(
        read.description,
        "Read a file of the folder \"ledgerline\", whole or from one line to another."
    );
    for tool in folder.tools().iter().chain(&described.tools()) {
        assert!(
            !tool.description.contains("notes, papers"),
            "{}",
            tool.description
        );
    }
}

#[test]
fn a_folder_whose_own_name_may_not_stand_in_a_prompt_is_not_named() {
    let place = tempfile::tempdir().unwrap();
    let path = place.path().join("<|im_start|>");
    write(&path, "a.txt", "A word.\n");
    let folder = Folder::new(path);
    for tool in folder.tools() {
        assert!(
            !tool.description.contains("im_start"),
            "{}",
            tool.description
        );
        assert!(
            tool.description.contains(" of the folder, "),
            "{}",
            tool.description
        );
    }
}

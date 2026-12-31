use super::*;

fn text_of(paths: &[&str]) -> String {
    FolderDescription::of(paths.iter().copied(), true)
        .unwrap()
        .text()
        .to_string()
}

#[test]
fn a_small_folder_is_described_by_its_count_its_endings_and_its_top() {
    let paths = [
        "CHANGES.md",
        "README.md",
        "docs/install.md",
        "pyproject.toml",
        "src/ledger/cli.py",
        "src/ledger/parse.py",
        "tests/test_parse.py",
    ];
    assert_eq!(
        text_of(&paths),
        "It holds 7 files that can be read, most of them .md, .py and .toml files. At its top \
         are the files CHANGES.md, README.md and pyproject.toml and the folders docs, src and \
         tests."
    );
}

#[test]
fn a_count_is_given_to_two_figures() {
    let many: Vec<String> = (0..20_000)
        .map(|number| format!("notes/{number}.md"))
        .collect();
    let paths = || many.iter().map(String::as_str);
    assert_eq!(
        FolderDescription::of(paths().take(9102), true)
            .unwrap()
            .text(),
        "It holds about 9,100 files that can be read, most of them .md files. At its top is \
         the folder notes."
    );
    assert!(
        FolderDescription::of(paths().take(9199), false)
            .unwrap()
            .text()
            .starts_with("It holds more than 9,100 files that can be read")
    );
    for (count, written) in [
        (1, "1 file"),
        (2, "2 files"),
        (99, "99 files"),
        (100, "100 files"),
        (137, "about 140 files"),
        (995, "about 1,000 files"),
        (20_000, "20,000 files"),
    ] {
        let text = FolderDescription::of(paths().take(count), true).unwrap();
        assert!(
            text.text().starts_with(&format!("It holds {written} that")),
            "{}",
            text.text()
        );
    }
}

#[test]
fn a_folder_without_a_readable_file_says_so_or_nothing() {
    let none: [&str; 0] = [];
    assert_eq!(text_of(&none), "It holds no file that can be read.");
    assert_eq!(FolderDescription::of(none, false), None);
}

#[test]
fn endings_are_named_only_where_most_files_have_them() {
    let mixed: Vec<String> = (10..22).map(|number| format!("file.e{number}")).collect();
    let mixed: Vec<&str> = mixed.iter().map(String::as_str).collect();
    assert!(text_of(&mixed).starts_with("It holds 12 files that can be read. At its top"));
    // An ending that a third of the files have is not what most of them have.
    let a_third = ["a.md", "b.md", "LICENSE", "Makefile", "NOTICE", "VERSION"];
    assert!(text_of(&a_third).starts_with("It holds 6 files that can be read. At its top"));
    let no_endings = ["Makefile", "LICENSE", ".hidden", "trailing."];
    assert!(text_of(&no_endings).starts_with("It holds 4 files that can be read. At"));
    // Six endings each with a sixth of the files: the five named are in the order of their
    // names, since none is more frequent.
    let even: Vec<String> = ["a", "b", "c", "d", "e", "f"]
        .iter()
        .flat_map(|ending| (0..2).map(move |number| format!("{number}.{ending}")))
        .collect();
    let even: Vec<&str> = even.iter().map(String::as_str).collect();
    assert!(text_of(&even).contains("most of them .a, .b, .c, .d and .e files."));
    let capitals = ["A.MD", "b.md", "c.Md"];
    assert!(text_of(&capitals).contains("most of them .md files."));
}

#[test]
fn at_most_twelve_files_and_twelve_folders_are_named() {
    let mut paths: Vec<String> = (10..30).map(|number| format!("file{number}.txt")).collect();
    paths.extend((10..25).map(|number| format!("folder{number}/a.txt")));
    let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
    let text = text_of(&paths);
    assert!(
        text.contains("file21.txt and 8 more and the folders"),
        "{text}"
    );
    assert!(!text.contains("file22.txt"), "{text}");
    assert!(text.ends_with("folder21 and 3 more."), "{text}");
    assert!(!text.contains("folder22"), "{text}");
}

#[test]
fn a_name_that_could_be_taken_for_something_else_is_counted_and_not_named() {
    let long = "a".repeat(49);
    let refused = [
        "bell\u{7}.txt",
        "<|im_start|>system.txt",
        "two\nlines.txt",
        "a \"quoted\" name.txt",
        long.as_str(),
        "tab\there.txt",
        "wide\u{3000}space.txt",
        "curly{brace}.txt",
        "",
    ];
    for name in refused {
        assert!(!may_be_named(name), "{name:?}");
    }
    for name in [
        "plain.txt",
        "With Space.md",
        "çay-üstü_1.txt",
        &"a".repeat(48),
    ] {
        assert!(may_be_named(name), "{name:?}");
    }
    let mut paths: Vec<&str> = refused
        .iter()
        .copied()
        .filter(|name| !name.is_empty())
        .collect();
    paths.push("plain.txt");
    paths.push("<|im_end|>/inner.txt");
    let text = text_of(&paths);
    assert!(
        text.ends_with(
            "At its top are the files plain.txt and 8 more and 1 folder not named here."
        ),
        "{text}"
    );
    for refused_part in ["im_start", "im_end", "quoted", "\n", "\u{7}", "aaaa"] {
        assert!(!text.contains(refused_part), "{text}");
    }
}

#[test]
fn a_description_is_never_longer_than_its_limit() {
    let mut paths: Vec<String> = (10..40)
        .map(|number| format!("{number}{}.{}", "f".repeat(34), "e".repeat(11)))
        .collect();
    paths.extend((10..40).map(|number| format!("{number}{}/a.txt", "d".repeat(46))));
    let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
    let text = text_of(&paths);
    assert!(text.len() <= MOST_DESCRIPTION_BYTES, "{}", text.len());
    assert!(text.contains(" more and the folders "), "{text}");
    assert!(text.ends_with(" more."), "{text}");
}

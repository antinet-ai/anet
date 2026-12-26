//! Crafted hub listings for the choice of a model's files (specs/0154,
//! SPL-9, SPL-11): whole files, split sets at the top level and in a
//! quantisation's folder, and listings that try to name a file the
//! reference does not mean.

use super::*;

pub(crate) fn file(path: &str) -> ListingEntry {
    ListingEntry {
        path: path.to_string(),
        kind: "file".to_string(),
        lfs: Some(LargeFile {
            oid: "a".repeat(64),
            size: 1,
        }),
    }
}

fn listing(paths: &[&str]) -> Vec<ListingEntry> {
    paths.iter().map(|path| file(path)).collect()
}

fn chosen(listing: &[ListingEntry], label: Option<&str>) -> Vec<String> {
    let chosen = choose("o/r", listing, label).unwrap();
    chosen
        .files
        .iter()
        .map(|entry| entry.path.clone())
        .collect()
}

fn refusal(listing: &[ListingEntry], label: Option<&str>) -> String {
    choose("o/r", listing, label).unwrap_err().to_string()
}

#[test]
fn the_named_quantisation_is_chosen() {
    let files = listing(&[
        "M-Q4_K_M.gguf",
        "M-Q8_0.gguf",
        "mmproj-M-F16.gguf",
        "README.md",
    ]);
    assert_eq!(chosen(&files, Some("q8_0")), vec!["M-Q8_0.gguf"]);
    assert_eq!(chosen(&files, None), vec!["M-Q4_K_M.gguf"]);
}

#[test]
fn a_lone_model_file_needs_no_name() {
    let files = listing(&["gpt-oss-20b-MXFP4.gguf", "mmproj-x.gguf"]);
    assert_eq!(chosen(&files, None), vec!["gpt-oss-20b-MXFP4.gguf"]);
}

#[test]
fn a_missing_quantisation_lists_the_choices() {
    let files = listing(&[
        "M-Q4_0.gguf",
        "M-Q8_0.gguf",
        "M-BF16-00001-of-00002.gguf",
        "M-BF16-00002-of-00002.gguf",
    ]);
    let error = refusal(&files, None);
    for choice in ["hf.co/o/r:Q4_0", "hf.co/o/r:Q8_0", "hf.co/o/r:BF16"] {
        assert!(error.contains(choice), "{error} lacks {choice}");
    }
}

#[test]
fn two_whole_files_of_one_quantisation_are_refused_by_name() {
    let files = listing(&["M-Q4_K_M.gguf", "N-Q4_K_M.gguf"]);
    let error = refusal(&files, None);
    assert!(
        error.contains("M-Q4_K_M.gguf") && error.contains("N-Q4_K_M.gguf"),
        "{error}"
    );
}

#[test]
fn a_hub_listing_parses() {
    let json = r#"[{"type":"file","oid":"x","size":134,"path":"Qwen3-0.6B-Q8_0.gguf",
        "lfs":{"oid":"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031","size":639446688,"pointerSize":134}},
        {"type":"directory","oid":"y","size":0,"path":"docs"}]"#;
    let entries: Vec<ListingEntry> = serde_json::from_str(json).unwrap();
    let chosen = choose("Qwen/Qwen3-0.6B-GGUF", &entries, None).unwrap();
    assert_eq!(chosen.files[0].lfs.as_ref().unwrap().size, 639_446_688);
}

/// SPL-9: a quantisation published only as a split set is every part of
/// that set, in part order whatever order the listing gives.
#[test]
fn a_split_set_at_the_top_level_is_every_part_in_order() {
    let files = listing(&[
        "M-Q8_0.gguf",
        "M-Q4_K_M-00003-of-00003.gguf",
        "M-Q4_K_M-00001-of-00003.gguf",
        "mmproj-M-Q4_K_M-00001-of-00002.gguf",
        "M-Q4_K_M-00002-of-00003.gguf",
    ]);
    let expected = vec![
        "M-Q4_K_M-00001-of-00003.gguf",
        "M-Q4_K_M-00002-of-00003.gguf",
        "M-Q4_K_M-00003-of-00003.gguf",
    ];
    assert_eq!(chosen(&files, None), expected);
    assert_eq!(chosen(&files, Some("Q4_K_M")), expected);
    assert_eq!(chosen(&files, Some("q8_0")), vec!["M-Q8_0.gguf"]);
}

#[test]
fn a_whole_file_is_taken_before_a_split_set_of_its_quantisation() {
    let files = listing(&[
        "M-Q4_K_M-00001-of-00002.gguf",
        "M-Q4_K_M-00002-of-00002.gguf",
        "M-Q4_K_M.gguf",
    ]);
    assert_eq!(chosen(&files, None), vec!["M-Q4_K_M.gguf"]);
}

#[test]
fn a_lone_split_set_needs_no_name_but_a_wrong_name_is_refused() {
    let files = listing(&["M-BF16-00002-of-00002.gguf", "M-BF16-00001-of-00002.gguf"]);
    assert_eq!(
        chosen(&files, None),
        vec!["M-BF16-00001-of-00002.gguf", "M-BF16-00002-of-00002.gguf"]
    );
    let error = refusal(&files, Some("Q8_0"));
    assert!(error.contains("hf.co/o/r:BF16"), "{error}");
}

#[test]
fn a_set_missing_a_part_is_refused_naming_the_part() {
    let files = listing(&[
        "M-Q4_K_M-00001-of-00003.gguf",
        "M-Q4_K_M-00003-of-00003.gguf",
    ]);
    let error = refusal(&files, None);
    assert!(
        error.contains("lacks M-Q4_K_M-00002-of-00003.gguf, part 2"),
        "{error}"
    );

    let elsewhere = listing(&[
        "M-Q4_K_M-00001-of-00002.gguf",
        "x/M-Q4_K_M-00002-of-00002.gguf",
    ]);
    let error = refusal(&elsewhere, None);
    assert!(
        error.contains("lacks M-Q4_K_M-00002-of-00002.gguf"),
        "{error}"
    );

    let only_later = listing(&["M-Q4_K_M-00002-of-00002.gguf"]);
    let error = refusal(&only_later, None);
    assert!(error.contains("M-Q4_K_M-00001-of-00002.gguf"), "{error}");
}

#[test]
fn a_part_listed_twice_is_refused() {
    let files = listing(&[
        "M-Q4_K_M-00001-of-00002.gguf",
        "M-Q4_K_M-00002-of-00002.gguf",
        "M-Q4_K_M-00002-of-00002.gguf",
    ]);
    let error = refusal(&files, None);
    assert!(
        error.contains("part 2") && error.contains("twice"),
        "{error}"
    );
}

#[test]
fn two_matching_sets_are_refused_naming_both() {
    let other_count = listing(&[
        "M-Q4_K_M-00001-of-00002.gguf",
        "M-Q4_K_M-00002-of-00002.gguf",
        "M-Q4_K_M-00001-of-00003.gguf",
        "M-Q4_K_M-00002-of-00003.gguf",
        "M-Q4_K_M-00003-of-00003.gguf",
    ]);
    let error = refusal(&other_count, None);
    assert!(
        error.contains("M-Q4_K_M-*-of-00002.gguf") && error.contains("M-Q4_K_M-*-of-00003.gguf"),
        "{error}"
    );

    let other_prefix = listing(&[
        "M-Q4_K_M-00001-of-00002.gguf",
        "M-Q4_K_M-00002-of-00002.gguf",
        "N-Q4_K_M-00001-of-00002.gguf",
        "N-Q4_K_M-00002-of-00002.gguf",
    ]);
    let error = refusal(&other_prefix, Some("Q4_K_M"));
    assert!(error.contains("more than one Q4_K_M model"), "{error}");
}

#[test]
fn a_set_of_more_than_64_parts_is_refused() {
    let names: Vec<String> = (1..=65)
        .map(|part| format!("M-Q4_K_M-{part:05}-of-00065.gguf"))
        .collect();
    let files: Vec<ListingEntry> = names.iter().map(|name| file(name)).collect();
    let error = refusal(&files, None);
    assert!(error.contains("anet takes 1 to 64"), "{error}");
}

#[test]
fn a_part_whose_name_could_change_the_url_is_refused() {
    for paths in [
        vec![
            "../M-Q4_K_M-00001-of-00002.gguf",
            "../M-Q4_K_M-00002-of-00002.gguf",
        ],
        vec![
            ".M-Q4_K_M-00001-of-00002.gguf",
            ".M-Q4_K_M-00002-of-00002.gguf",
        ],
        vec![
            "M%2F-Q4_K_M-00001-of-00002.gguf",
            "M%2F-Q4_K_M-00002-of-00002.gguf",
        ],
        vec!["../M-Q4_K_M.gguf"],
        vec!["M?x=-Q4_K_M.gguf"],
    ] {
        let error = refusal(&listing(&paths), None);
        assert!(
            error.contains("not a plain file name"),
            "{paths:?}: {error}"
        );
    }
}

#[test]
fn entries_that_are_not_files_are_never_chosen() {
    let entries = vec![
        ListingEntry {
            kind: "directory".to_string(),
            ..file("M-Q4_K_M.gguf")
        },
        file("M-Q8_0.gguf"),
    ];
    assert_eq!(chosen(&entries, None), vec!["M-Q8_0.gguf"]);
}

/// A repository that keeps each quantisation's parts in a folder named
/// after it.
#[test]
fn a_quantisation_folder_is_chosen_when_the_top_level_has_no_match() {
    let files = listing(&[
        "M-Q2_K.gguf",
        "Q4_K_M/M-Q4_K_M-00002-of-00002.gguf",
        "Q4_K_M/M-Q4_K_M-00001-of-00002.gguf",
        "q8_0/model.gguf",
        "README.md",
    ]);
    let parts = [
        "Q4_K_M/M-Q4_K_M-00001-of-00002.gguf",
        "Q4_K_M/M-Q4_K_M-00002-of-00002.gguf",
    ];
    assert_eq!(chosen(&files, None), parts);
    assert_eq!(chosen(&files, Some("q4_k_m")), parts);
    assert_eq!(chosen(&files, Some("Q8_0")), ["q8_0/model.gguf"]);
}

#[test]
fn a_top_level_match_is_taken_before_a_folder() {
    let files = listing(&["Q4_K_M/M-Q4_K_M.gguf", "M-Q4_K_M.gguf"]);
    assert_eq!(chosen(&files, None), ["M-Q4_K_M.gguf"]);
}

#[test]
fn two_folders_of_one_quantisation_are_refused() {
    let files = listing(&["Q4_K_M/m.gguf", "q4_k_m/m.gguf"]);
    let error = refusal(&files, None);
    assert!(error.contains("more than one Q4_K_M folder"), "{error}");
}

#[test]
fn a_folder_with_several_models_and_no_match_is_refused() {
    let files = listing(&["Q4_K_M/a-Q8_0.gguf", "Q4_K_M/b.gguf"]);
    let error = refusal(&files, None);
    assert!(error.contains("o/r's folder Q4_K_M"), "{error}");
    assert!(error.contains("hf.co/o/r:Q4_K_M/Q8_0"), "{error}");

    let error = refusal(&[file("Q4_K_M/README.md")], None);
    assert!(error.contains("holds no GGUF model file"), "{error}");
}

#[test]
fn a_set_missing_a_part_in_a_folder_is_refused_naming_the_part() {
    let files = listing(&[
        "Q4_K_M/M-Q4_K_M-00001-of-00003.gguf",
        "Q4_K_M/M-Q4_K_M-00002-of-00003.gguf",
    ]);
    let error = refusal(&files, None);
    assert!(
        error.contains("lacks Q4_K_M/M-Q4_K_M-00003-of-00003.gguf"),
        "{error}"
    );
}

/// WPM-6: at any depth, for files, sets and folders.
#[test]
fn a_nested_path_that_could_change_the_url_is_refused() {
    for path in [
        "../a/M-Q4_K_M.gguf",
        "a/../M-Q4_K_M.gguf",
        "a//M-Q4_K_M.gguf",
        "/a/M-Q4_K_M.gguf",
        "a b/c/M-Q4_K_M.gguf",
        "a/M%2e-Q4_K_M.gguf",
        "a/.M-Q4_K_M.gguf",
        "a/M?x=-Q4_K_M.gguf",
    ] {
        let error = refusal(&[file(path)], None);
        assert!(error.contains("not a plain"), "{path}: {error}");
    }
}

#[test]
fn raw_pieces_are_one_file_in_order() {
    let files = listing(&[
        "M.Q4_K_M.gguf.part2of2",
        "M.Q4_K_M.gguf.part1of2",
        "M.Q8_0.gguf.part00001-of-00002",
        "M.Q8_0.gguf.part00002-of-00002",
        "M.Q2_K.gguf",
    ]);
    let pieces = choose("o/r", &files, None).unwrap();
    assert!(pieces.are_pieces);
    assert_eq!(
        chosen(&files, None),
        ["M.Q4_K_M.gguf.part1of2", "M.Q4_K_M.gguf.part2of2"]
    );
    assert_eq!(chosen(&files, Some("Q8_0")).len(), 2);
    assert!(!choose("o/r", &files, Some("Q2_K")).unwrap().are_pieces);

    let whole_beside = listing(&["M.gguf.part1of2", "M.gguf.part2of2", "M.gguf"]);
    assert_eq!(chosen(&whole_beside, None), ["M.gguf"]);
}

/// WPM-9.
#[test]
fn raw_pieces_that_are_not_one_whole_file_are_refused() {
    let many: Vec<String> = (1..=65)
        .map(|piece| format!("M-Q4_K_M.gguf.part{piece}of65"))
        .collect();
    let many: Vec<&str> = many.iter().map(String::as_str).collect();
    for (paths, expected) in [
        (
            vec!["M-Q4_K_M.gguf.part1of3", "M-Q4_K_M.gguf.part3of3"],
            "lacks M-Q4_K_M.gguf.part2of3",
        ),
        (
            vec![
                "M-Q4_K_M.gguf.part1of2",
                "M-Q4_K_M.gguf.part01of2",
                "M-Q4_K_M.gguf.part2of2",
            ],
            "part 1 of M-Q4_K_M.gguf.part*of2 is listed twice",
        ),
        (
            vec![
                "M-Q4_K_M.gguf.part1of2",
                "M-Q4_K_M.gguf.part2of2",
                "M-Q4_K_M.gguf.part3of2",
            ],
            "a number outside it",
        ),
        (vec!["M-Q4_K_M.gguf.part1of1"], "anet takes 2 to 64"),
        (vec!["M-Q4_K_M.gguf.part0of0"], "anet takes 2 to 64"),
        (many, "anet takes 2 to 64"),
        (
            vec![
                "M-Q4_K_M.gguf.part1of2",
                "M-Q4_K_M.gguf.part2of2",
                "M-Q4_K_M.gguf.part1of3",
            ],
            "more than one Q4_K_M model",
        ),
    ] {
        let error = refusal(&listing(&paths), None);
        assert!(error.contains(expected), "{paths:?}: {error}");
    }
}

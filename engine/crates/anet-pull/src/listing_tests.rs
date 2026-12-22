//! Crafted hub listings for the choice of a model's files (specs/0154,
//! SPL-9, SPL-11): whole files, split sets at the top level and in a
//! quantisation's folder, and listings that try to name a file the
//! reference does not mean.

use super::*;

pub(super) fn file(path: &str) -> ListingEntry {
    ListingEntry {
        path: path.to_string(),
        kind: "file".to_string(),
        lfs: Some(LargeFile {
            oid: "a".repeat(64),
            size: 1,
        }),
    }
}

pub(super) fn folder(path: &str) -> ListingEntry {
    ListingEntry {
        path: path.to_string(),
        kind: "directory".to_string(),
        lfs: None,
    }
}

fn listing(paths: &[&str]) -> Vec<ListingEntry> {
    paths.iter().map(|path| file(path)).collect()
}

fn chosen_paths(chosen: &[&ListingEntry]) -> Vec<String> {
    chosen.iter().map(|entry| entry.path.clone()).collect()
}

fn top_level(listing: &[ListingEntry], quantisation: Option<&str>) -> Vec<String> {
    match choose_top_level("o/r", listing, quantisation).unwrap() {
        Choice::Files(chosen) => chosen_paths(&chosen),
        Choice::Folder(folder) => panic!("chose the folder {folder}"),
    }
}

fn top_level_error(listing: &[ListingEntry], quantisation: Option<&str>) -> String {
    choose_top_level("o/r", listing, quantisation)
        .unwrap_err()
        .to_string()
}

fn in_folder(folder: &str, listing: &[ListingEntry], quantisation: Option<&str>) -> Vec<String> {
    chosen_paths(&choose_in_folder("o/r", folder, listing, quantisation).unwrap())
}

fn in_folder_error(folder: &str, listing: &[ListingEntry], quantisation: Option<&str>) -> String {
    choose_in_folder("o/r", folder, listing, quantisation)
        .unwrap_err()
        .to_string()
}

#[test]
fn the_named_quantisation_is_chosen() {
    let files = listing(&[
        "M-Q4_K_M.gguf",
        "M-Q8_0.gguf",
        "mmproj-M-F16.gguf",
        "README.md",
    ]);
    assert_eq!(top_level(&files, Some("q8_0")), vec!["M-Q8_0.gguf"]);
    assert_eq!(top_level(&files, None), vec!["M-Q4_K_M.gguf"]);
}

#[test]
fn a_lone_model_file_needs_no_name() {
    let files = listing(&["gpt-oss-20b-MXFP4.gguf", "mmproj-x.gguf"]);
    assert_eq!(top_level(&files, None), vec!["gpt-oss-20b-MXFP4.gguf"]);
}

#[test]
fn a_missing_quantisation_lists_the_choices() {
    let files = listing(&[
        "M-Q4_0.gguf",
        "M-Q8_0.gguf",
        "M-BF16-00001-of-00002.gguf",
        "M-BF16-00002-of-00002.gguf",
    ]);
    let error = top_level_error(&files, None);
    for choice in ["hf.co/o/r:Q4_0", "hf.co/o/r:Q8_0", "hf.co/o/r:BF16"] {
        assert!(error.contains(choice), "{error} lacks {choice}");
    }
}

#[test]
fn two_whole_files_of_one_quantisation_are_refused_by_name() {
    let files = listing(&["M-Q4_K_M.gguf", "N-Q4_K_M.gguf"]);
    let error = top_level_error(&files, None);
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
    let Choice::Files(chosen) = choose_top_level("Qwen/Qwen3-0.6B-GGUF", &entries, None).unwrap()
    else {
        panic!("chose a folder");
    };
    assert_eq!(chosen[0].lfs.as_ref().unwrap().size, 639_446_688);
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
    assert_eq!(top_level(&files, None), expected);
    assert_eq!(top_level(&files, Some("Q4_K_M")), expected);
    assert_eq!(top_level(&files, Some("q8_0")), vec!["M-Q8_0.gguf"]);
}

#[test]
fn a_whole_file_is_taken_before_a_split_set_of_its_quantisation() {
    let files = listing(&[
        "M-Q4_K_M-00001-of-00002.gguf",
        "M-Q4_K_M-00002-of-00002.gguf",
        "M-Q4_K_M.gguf",
    ]);
    assert_eq!(top_level(&files, None), vec!["M-Q4_K_M.gguf"]);
}

#[test]
fn a_lone_split_set_needs_no_name_but_a_wrong_name_is_refused() {
    let files = listing(&["M-BF16-00002-of-00002.gguf", "M-BF16-00001-of-00002.gguf"]);
    assert_eq!(
        top_level(&files, None),
        vec!["M-BF16-00001-of-00002.gguf", "M-BF16-00002-of-00002.gguf"]
    );
    let error = top_level_error(&files, Some("Q8_0"));
    assert!(error.contains("hf.co/o/r:BF16"), "{error}");
}

#[test]
fn a_set_missing_a_part_is_refused_naming_the_part() {
    let files = listing(&[
        "M-Q4_K_M-00001-of-00003.gguf",
        "M-Q4_K_M-00003-of-00003.gguf",
    ]);
    let error = top_level_error(&files, None);
    assert!(
        error.contains("lacks M-Q4_K_M-00002-of-00003.gguf, part 2"),
        "{error}"
    );

    let only_later = listing(&["M-Q4_K_M-00002-of-00002.gguf"]);
    let error = top_level_error(&only_later, None);
    assert!(error.contains("M-Q4_K_M-00001-of-00002.gguf"), "{error}");
}

#[test]
fn a_part_listed_twice_is_refused() {
    let files = listing(&[
        "M-Q4_K_M-00001-of-00002.gguf",
        "M-Q4_K_M-00002-of-00002.gguf",
        "M-Q4_K_M-00002-of-00002.gguf",
    ]);
    let error = top_level_error(&files, None);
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
    let error = top_level_error(&other_count, None);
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
    let error = top_level_error(&other_prefix, Some("Q4_K_M"));
    assert!(error.contains("more than one Q4_K_M model"), "{error}");
}

#[test]
fn a_set_of_more_than_64_parts_is_refused() {
    let names: Vec<String> = (1..=65)
        .map(|part| format!("M-Q4_K_M-{part:05}-of-00065.gguf"))
        .collect();
    let files: Vec<ListingEntry> = names.iter().map(|name| file(name)).collect();
    let error = top_level_error(&files, None);
    assert!(error.contains("at most 64"), "{error}");
}

#[test]
fn a_part_whose_name_could_change_the_url_is_refused() {
    for paths in [
        vec![
            "M-Q4_K_M-00001-of-00002.gguf",
            "x/M-Q4_K_M-00002-of-00002.gguf",
        ],
        vec![
            "../M-Q4_K_M-00001-of-00002.gguf",
            "M-Q4_K_M-00002-of-00002.gguf",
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
        let error = top_level_error(&listing(&paths), None);
        assert!(
            error.contains("not a plain file name"),
            "{paths:?}: {error}"
        );
    }
}

#[test]
fn entries_that_are_not_files_are_never_chosen() {
    let entries = vec![folder("M-Q4_K_M.gguf"), file("M-Q8_0.gguf")];
    assert_eq!(top_level(&entries, None), vec!["M-Q8_0.gguf"]);
}

/// A repository that keeps each quantisation's parts in a folder named
/// after it: the top level names the folder, and the folder's listing
/// names the parts.
#[test]
fn a_quantisation_folder_is_chosen_when_the_top_level_has_no_match() {
    let top = vec![
        file("M-Q2_K.gguf"),
        folder("Q4_K_M"),
        folder("Q8_0"),
        file("README.md"),
    ];
    for (quantisation, expected) in [(None, "Q4_K_M"), (Some("q8_0"), "Q8_0")] {
        match choose_top_level("o/r", &top, quantisation).unwrap() {
            Choice::Folder(found) => assert_eq!(found, expected),
            Choice::Files(chosen) => panic!("chose {:?}", chosen_paths(&chosen)),
        }
    }
    let lower = vec![folder("q4_k_m"), file("M-Q2_K.gguf")];
    assert!(matches!(
        choose_top_level("o/r", &lower, Some("Q4_K_M")).unwrap(),
        Choice::Folder("q4_k_m")
    ));
}

#[test]
fn a_top_level_match_is_taken_before_a_folder() {
    let top = vec![folder("Q4_K_M"), file("M-Q4_K_M.gguf")];
    assert_eq!(top_level(&top, None), vec!["M-Q4_K_M.gguf"]);
}

#[test]
fn two_folders_of_one_quantisation_are_refused() {
    let top = vec![folder("Q4_K_M"), folder("q4_k_m")];
    let error = top_level_error(&top, None);
    assert!(error.contains("more than one Q4_K_M folder"), "{error}");
}

#[test]
fn a_set_in_a_quantisation_folder_is_every_part_in_order() {
    let files = listing(&[
        "Q4_K_M/M-Q4_K_M-00002-of-00002.gguf",
        "Q4_K_M/M-Q4_K_M-00001-of-00002.gguf",
    ]);
    let expected = vec![
        "Q4_K_M/M-Q4_K_M-00001-of-00002.gguf",
        "Q4_K_M/M-Q4_K_M-00002-of-00002.gguf",
    ];
    assert_eq!(in_folder("Q4_K_M", &files, None), expected);
    assert_eq!(in_folder("Q4_K_M", &files, Some("Q4_K_M")), expected);
}

/// A folder such as `UD-Q4_K_XL` whose files end in a shorter name: the
/// folder already names the quantisation, so its only model is taken.
#[test]
fn a_folders_only_model_is_taken_whatever_its_files_are_named() {
    let files = listing(&[
        "UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf",
        "UD-Q4_K_XL/M-UD-Q4_K_XL-00002-of-00002.gguf",
    ]);
    assert_eq!(in_folder("UD-Q4_K_XL", &files, Some("UD-Q4_K_XL")).len(), 2);
    let whole = listing(&["Q4_K_M/model.gguf"]);
    assert_eq!(in_folder("Q4_K_M", &whole, None), vec!["Q4_K_M/model.gguf"]);
}

#[test]
fn a_folder_with_several_models_and_no_match_is_refused() {
    let files = listing(&["Q4_K_M/a.gguf", "Q4_K_M/b.gguf"]);
    let error = in_folder_error("Q4_K_M", &files, None);
    assert!(error.contains("o/r's folder Q4_K_M"), "{error}");

    let empty = vec![file("Q4_K_M/README.md")];
    let error = in_folder_error("Q4_K_M", &empty, None);
    assert!(error.contains("holds no GGUF model file"), "{error}");
}

#[test]
fn a_set_missing_a_part_in_a_folder_is_refused_naming_the_part() {
    let files = listing(&[
        "Q4_K_M/M-Q4_K_M-00001-of-00003.gguf",
        "Q4_K_M/M-Q4_K_M-00002-of-00003.gguf",
    ]);
    let error = in_folder_error("Q4_K_M", &files, None);
    assert!(
        error.contains("lacks M-Q4_K_M-00003-of-00003.gguf"),
        "{error}"
    );
}

/// A folder's listing that holds a file outside the folder, deeper in it,
/// or under a folder whose name only starts with the same letters, is not
/// that folder's listing.
#[test]
fn a_folder_listing_that_reaches_outside_the_folder_is_refused() {
    for path in [
        "M-Q4_K_M-00001-of-00002.gguf",
        "Q8_0/M-Q4_K_M-00001-of-00002.gguf",
        "Q4_K_M/../M-Q4_K_M-00001-of-00002.gguf",
        "Q4_K_M/sub/M-Q4_K_M-00001-of-00002.gguf",
        "Q4_K_Mx/M-Q4_K_M-00001-of-00002.gguf",
        "Q4_K_M//M-Q4_K_M-00001-of-00002.gguf",
    ] {
        let files = listing(&[path, "Q4_K_M/M-Q4_K_M-00002-of-00002.gguf"]);
        let error = in_folder_error("Q4_K_M", &files, None);
        assert!(
            error.contains("the listing of Q4_K_M holds"),
            "{path}: {error}"
        );
    }
}

#[test]
fn a_part_in_a_folder_whose_name_could_change_the_url_is_refused() {
    for name in [
        ".M-Q4_K_M-00001-of-00002.gguf",
        "M%2e-Q4_K_M-00001-of-00002.gguf",
    ] {
        let first = format!("Q4_K_M/{name}");
        let second = format!("Q4_K_M/{}", name.replace("00001-of", "00002-of"));
        let files = listing(&[&first, &second]);
        let error = in_folder_error("Q4_K_M", &files, None);
        assert!(error.contains("not a plain file name"), "{name}: {error}");
    }
}

#[test]
fn a_folder_that_is_not_a_plain_name_is_refused() {
    for name in ["..", "a/b", ".hidden", "Q4%2FK"] {
        let error = in_folder_error(name, &[], None);
        assert!(error.contains("not a plain folder name"), "{name}: {error}");
    }
}

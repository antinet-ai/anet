//! The layouts published repositories use (specs/0154, amendment 1), each
//! with the file names of one that does, cut to the files that matter.

use super::tests::file;
use super::*;
use crate::refusal::MAX_NAMED_CHOICES;

fn resolved(repository: &str, paths: &[&str], label: Option<&str>) -> Vec<String> {
    try_resolve(repository, paths, label).unwrap()
}

fn refusal(repository: &str, paths: &[&str], quantisation: Option<&str>) -> String {
    try_resolve(repository, paths, quantisation)
        .unwrap_err()
        .to_string()
}

fn try_resolve(
    repository: &str,
    paths: &[&str],
    label: Option<&str>,
) -> Result<Vec<String>, PullError> {
    let listing: Vec<ListingEntry> = paths.iter().map(|path| file(path)).collect();
    let chosen = choose(repository, &listing, label)?;
    Ok(chosen
        .files
        .iter()
        .map(|entry| entry.path.clone())
        .collect())
}

#[test]
fn a_folder_with_the_models_whole_name_is_taken_by_its_ending() {
    let paths = [
        "Llama-3.3-70B-Instruct-Q4_K_M.gguf",
        "Llama-3.3-70B-Instruct-Q5_K_L/Llama-3.3-70B-Instruct-Q5_K_L-00001-of-00002.gguf",
        "Llama-3.3-70B-Instruct-Q5_K_L/Llama-3.3-70B-Instruct-Q5_K_L-00002-of-00002.gguf",
    ];
    for reference in ["Q5_K_L", "q5_k_l", "Llama-3.3-70B-Instruct-Q5_K_L"] {
        assert_eq!(
            resolved("o/r", &paths, Some(reference)),
            &paths[1..],
            "{reference}"
        );
    }
}

/// The folder named exactly as the reference is taken before one that only
/// ends with it, which stays reachable by its whole name.
#[test]
fn an_exact_folder_comes_before_an_ending() {
    let paths = [
        "Llama-3.3-70B-Instruct-Q6_K/Llama-3.3-70B-Instruct-Q6_K.gguf",
        "Q6_K/Llama-3.3-70B-Instruct-Q6_K.gguf",
    ];
    assert_eq!(resolved("o/r", &paths, Some("Q6_K")), &paths[1..]);
    assert_eq!(
        resolved("o/r", &paths, Some("Llama-3.3-70B-Instruct-Q6_K")),
        &paths[..1]
    );
    let two_endings = ["A-Q6_K/m.gguf", "B-Q6_K/m.gguf"];
    let error = refusal("o/r", &two_endings, Some("Q6_K"));
    assert!(
        error.contains("more than one Q6_K folder: hf.co/o/r:A-Q6_K, hf.co/o/r:B-Q6_K"),
        "{error}"
    );
}

#[test]
fn a_marked_quantisation_is_its_own_file() {
    let paths = ["M-Q2_K.gguf", "M-UD-IQ1_M.gguf", "M-UD-Q2_K.gguf"];
    assert_eq!(resolved("o/r", &paths, Some("Q2_K")), ["M-Q2_K.gguf"]);
    assert_eq!(resolved("o/r", &paths, Some("UD-Q2_K")), ["M-UD-Q2_K.gguf"]);
    assert_eq!(resolved("o/r", &paths, Some("IQ1_M")), ["M-UD-IQ1_M.gguf"]);

    let folders = ["Q8_0/M-Q8_0.gguf", "UD-Q4_K_M/M-UD-Q4_K_M.gguf"];
    assert_eq!(resolved("o/r", &folders, None), &folders[1..]);
}

/// The draft has the wanted quantisation in one whole file, and the model
/// has it as a split set, at the top level or in a folder.
#[test]
fn a_draft_is_never_taken_for_the_model() {
    let beside = [
        "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
        "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "mtp-Qwen4-35B-A3B-Q8_0.gguf",
    ];
    assert_eq!(resolved("o/r", &beside, Some("Q8_0")), &beside[..2]);
    let above = [
        "Q8_0/M-Q8_0-00001-of-00002.gguf",
        "Q8_0/M-Q8_0-00002-of-00002.gguf",
        "dspark-M-Q8_0.gguf",
    ];
    assert_eq!(resolved("o/r", &above, Some("Q8_0")), &above[..2]);

    let model_lacks_it = ["M-IQ4_NL.gguf", "M-DFlash2-BF16.gguf"];
    let error = refusal("o/r", &model_lacks_it, Some("BF16"));
    assert!(error.contains("hf.co/o/r:IQ4_NL"), "{error}");
    assert!(error.contains("whole name"), "{error}");
    assert_eq!(
        resolved("o/r", &model_lacks_it, Some("M-DFlash2-BF16")),
        ["M-DFlash2-BF16.gguf"]
    );
    assert_eq!(
        resolved("o/r", &["imatrix.gguf", "M-BF16.gguf"], None),
        ["M-BF16.gguf"]
    );
}

#[test]
fn a_repository_of_drafts_gives_its_draft() {
    let named_for_it = [
        "Qwen3.8-27B-DFlash2-Q4_K_M.gguf",
        "Qwen3.8-27B-DFlash2-Q8_0.gguf",
        "assets/figure.png",
    ];
    let repository = "o/Qwen3.8-27B-DFlash2-GGUF";
    assert_eq!(
        resolved(repository, &named_for_it, None),
        &named_for_it[..1]
    );
    assert_eq!(
        resolved(repository, &named_for_it, Some("Q8_0")),
        &named_for_it[1..2]
    );
    let nothing_else = ["mmproj-F16.gguf", "mtp-M-Q8_0.gguf"];
    assert_eq!(
        resolved("o/r", &nothing_else, Some("Q8_0")),
        &nothing_else[1..]
    );
    let beside_folders = ["BF16/M-BF16.gguf", "mtp-M-Q8_0.gguf"];
    assert!(refusal("o/r", &beside_folders, Some("Q8_0")).contains("hf.co/o/r:BF16"));
}

/// A full model that keeps its multi-token-prediction head says so in
/// capitals.
#[test]
fn a_full_model_named_mtp_is_a_model() {
    let paths = ["Qwopus3.6-27B-v2-MTP-Q4_K_M.gguf", "mmproj-F32.gguf"];
    assert_eq!(resolved("o/r", &paths, Some("Q4_K_M")), &paths[..1]);
}

#[test]
fn a_whole_file_and_a_set_of_another_name_are_refused() {
    let paths = [
        "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
        "ple-Qwen4-35B-A3B-Q8_0.gguf",
    ];
    let error = refusal("o/r", &paths, Some("Q8_0"));
    assert!(
        error.contains("ple-Qwen4-35B-A3B-Q8_0.gguf")
            && error.contains("hf.co/o/r:Qwen4-35B-A3B-Q8_0"),
        "{error}"
    );
    assert_eq!(
        resolved("o/r", &paths, Some("Qwen4-35B-A3B-Q8_0")),
        &paths[..2]
    );
}

#[test]
fn a_refusal_names_folders_and_only_plain_names() {
    let mut paths: Vec<String> = (0..30).map(|bits| format!("IQ{bits}_X/m.gguf")).collect();
    paths.push("bad name/m.gguf".to_string());
    paths.push("M-\u{1b}[2J.gguf".to_string());
    paths.push("M-Q8_0.gguf".to_string());
    let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
    let error = refusal("o/r", &paths, None);
    assert!(error.contains("name one of: hf.co/o/r:Q8_0;"), "{error}");
    assert!(error.contains("hf.co/o/r:IQ0_X"), "{error}");
    assert_eq!(error.matches("_X").count(), MAX_NAMED_CHOICES, "{error}");
    assert!(!error.contains("bad name") && !error.contains('\u{1b}'));
}

#[test]
fn a_matching_folder_that_could_change_the_url_is_refused() {
    for name in ["..-Q4_K_M", "a%2f-Q4_K_M", "a?b=-Q4_K_M"] {
        let error = refusal("o/r", &[&format!("{name}/m.gguf")], None);
        assert!(error.contains("not a plain folder name"), "{name}: {error}");
    }
}

/// WPM-2: a set two folders deep, by the files' ending and by the folder's.
#[test]
fn a_model_in_nested_folders_is_found_by_its_label() {
    let paths = [
        "README.md",
        "gguf/BF16/M-BF16-00001-of-00002.gguf",
        "gguf/BF16/M-BF16-00002-of-00002.gguf",
        "gguf/Q4_K_M/model.gguf",
        "gguf/imatrix/imatrix-Q8_0.gguf",
    ];
    assert_eq!(resolved("o/r", &paths, Some("BF16")), &paths[1..3]);
    assert_eq!(resolved("o/r", &paths, None), &paths[3..4]);
    let error = refusal("o/r", &paths, Some("Q5_K_M"));
    assert!(
        error.contains("hf.co/o/r:gguf/BF16, hf.co/o/r:gguf/Q4_K_M"),
        "{error}"
    );
}

/// WPM-2, WPM-3: two models of one label are refused, and each is reached
/// by the reference that the refusal gives.
#[test]
fn an_ambiguous_nested_label_names_references_that_work() {
    let paths = [
        "Chat/A-Q4_K_M.gguf",
        "Code/small/B-Q4_K_M.gguf",
        "Code/small/B-Q8_0.gguf",
    ];
    let error = refusal("o/r", &paths, None);
    for path in &paths[..2] {
        assert!(error.contains(&format!("hf.co/o/r:{path}")), "{error}");
        assert_eq!(resolved("o/r", &paths, Some(path)), [*path]);
    }
    assert_eq!(resolved("o/r", &paths, Some("chat/q4_k_m")), &paths[..1]);
    assert_eq!(
        resolved("o/r", &paths, Some("Code/small/Q8_0")),
        &paths[2..]
    );
    for (label, expected) in [
        (
            "Code/Q8_0",
            "a model in a folder is named by it: hf.co/o/r:Code/small",
        ),
        ("Cod/small/Q8_0", "no folder Cod/small"),
        ("Code/small/Q5_0", "hf.co/o/r:Code/small/Q8_0"),
    ] {
        let error = refusal("o/r", &paths, Some(label));
        assert!(error.contains(expected), "{label}: {error}");
    }
}

/// WPM-4: only where the repository holds one model and no label is given.
#[test]
fn the_only_model_of_a_repository_is_taken_from_any_folder() {
    let paths = ["weights/chat/M-BF16.gguf", "weights/mmproj-F16.gguf"];
    assert_eq!(resolved("o/r", &paths, None), &paths[..1]);
    assert!(refusal("o/r", &paths, Some("Q8_0")).contains("no single Q8_0 model"));
    let two = ["a/M-BF16.gguf", "b/M-Q8_0.gguf"];
    assert!(refusal("o/r", &two, None).contains("hf.co/o/r:a, hf.co/o/r:b"));
}

/// A repository of drafts may keep each precision in a folder.
#[test]
fn a_draft_in_a_folder_is_taken_where_only_drafts_are_published() {
    let paths = [
        "Q4_K_M/M-DFlash.gguf",
        "Q8_0/M-DFlash.gguf",
        "mmproj-F16.gguf",
    ];
    assert_eq!(resolved("o/M-GGUF", &paths, Some("Q8_0")), &paths[1..2]);
    assert_eq!(
        resolved("o/M-DFlash-GGUF", &paths, Some("Q8_0/m-dflash")),
        &paths[1..2]
    );
    let beside_a_model = ["M-Q4_K_M.gguf", paths[1]];
    let error = refusal("o/M-GGUF", &beside_a_model, Some("Q8_0"));
    assert!(error.contains("no single Q8_0 model"), "{error}");
}

/// WPM-2: what a refusal names can be typed.
#[test]
fn a_draft_named_with_its_folder_is_found() {
    let paths = ["M-Q4_K_M.gguf", "a/mtp-M-Q8_0.gguf", "b/mtp-M-Q8_0.gguf"];
    let error = refusal("o/r", &paths, Some("mtp-M-Q8_0"));
    assert!(error.contains("hf.co/o/r:a/mtp-M-Q8_0.gguf"), "{error}");
    assert_eq!(
        resolved("o/r", &paths, Some("a/mtp-M-Q8_0.gguf")),
        &paths[1..2]
    );
}

/// WPM-4 and WPM-8: a file and its own pieces are one model.
#[test]
fn a_file_beside_its_pieces_is_the_only_model() {
    let paths = [
        "deep/M.gguf",
        "deep/M.gguf.part1of2",
        "deep/M.gguf.part2of2",
    ];
    assert_eq!(resolved("o/r", &paths, None), &paths[..1]);
}

/// WPM-5.
#[test]
fn a_refusal_names_the_folders_at_any_depth_below_the_typed_one() {
    let paths = ["a/b/c/M-Q4_K_M.gguf", "ab/M-Q4_K_M.gguf"];
    let error = refusal("o/r", &paths, Some("a/Q8_0"));
    assert!(error.contains("hf.co/o/r:a/b/c"), "{error}");
    assert!(!error.contains("hf.co/o/r:ab"), "{error}");
}

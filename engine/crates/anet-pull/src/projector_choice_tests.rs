//! Names of published repositories, cut to the files that matter.

use super::*;
use crate::listing::tests::file;

fn chosen(paths: &[&str], model: &str) -> ProjectorChoice<String> {
    let listing: Vec<ListingEntry> = paths.iter().map(|path| file(path)).collect();
    let name = file_name(model).trim_end_matches(".gguf");
    let named =
        |entries: Vec<&ListingEntry>| entries.iter().map(|entry| entry.path.clone()).collect();
    match choose_projector(&listing, model, name) {
        ProjectorChoice::NotPublished => ProjectorChoice::NotPublished,
        ProjectorChoice::OutOfReach(entries) => ProjectorChoice::OutOfReach(named(entries)),
        ProjectorChoice::Several(entries) => ProjectorChoice::Several(named(entries)),
        ProjectorChoice::One {
            entry,
            has_another_name,
        } => ProjectorChoice::One {
            entry: entry.path.clone(),
            has_another_name,
        },
    }
}

fn one(path: &str) -> ProjectorChoice<String> {
    ProjectorChoice::One {
        entry: path.to_string(),
        has_another_name: false,
    }
}

#[test]
fn a_projector_is_found_by_the_models_name() {
    let paths = [
        "gemma-3-12b-it-Q4_K_M.gguf",
        "gemma-3-4b-it-Q4_K_M.gguf",
        "mmproj-gemma-3-12b-it-f16.gguf",
        "mmproj-gemma-3-4b-it-f16.gguf",
        "mmproj-F16.gguf",
    ];
    assert_eq!(chosen(&paths, paths[0]), one(paths[2]));
    assert_eq!(chosen(&paths, paths[1]), one(paths[3]));
    assert_eq!(chosen(&paths, "llama-Q4_K_M.gguf"), one(paths[4]));
}

/// A finetune is named after the model it was made from, and the longer
/// name wins.
#[test]
fn a_part_of_the_models_name_counts_word_by_word() {
    let paths = ["mmproj-Qwen3.8.gguf", "mmproj-Qwen3.8-27B-Q8_0.gguf"];
    assert_eq!(
        chosen(&paths, "Qwen3.8-27B-Heretic-Q4_K_M.gguf"),
        one(paths[1])
    );
    let other = ["mmproj-Qwen3.8-2-F16.gguf"];
    assert_eq!(
        chosen(&other, "Qwen3.8-27B-Q4_K_M.gguf"),
        ProjectorChoice::One {
            entry: other[0].to_string(),
            has_another_name: true,
        }
    );
}

#[test]
fn a_name_after_the_model_counts_as_one_before_it() {
    let paths = ["OmniVLM.mmproj-Q8_0.gguf", "OmniVLM.mmproj-fp16.gguf"];
    assert_eq!(chosen(&paths, "OmniVLM.Q8_0.gguf"), one(paths[0]));
    assert_eq!(chosen(&paths, "OmniVLM.f16.gguf"), one(paths[1]));
}

#[test]
fn the_precision_closest_to_the_models_goes_first() {
    let paths = [
        "mmproj-BF16.gguf",
        "mmproj-F16.gguf",
        "mmproj-F32.gguf",
        "mmproj-model_q8_0.gguf",
    ];
    for (model, expected) in [
        ("M-UD-Q4_K_XL.gguf", paths[3]),
        ("M-Q8_0.gguf", paths[3]),
        ("M-BF16.gguf", paths[0]),
        ("M-F16.gguf", paths[1]),
        ("M-F32.gguf", paths[2]),
        ("Q8_0/M.gguf", paths[3]),
        ("Ternary-M.gguf", paths[1]),
    ] {
        assert_eq!(chosen(&paths, model), one(expected), "{model}");
    }
    let without_f16 = ["mmproj-BF16.gguf", "mmproj-F32.gguf"];
    assert_eq!(chosen(&without_f16, "Ternary-M.gguf"), one(without_f16[0]));
}

#[test]
fn the_nearest_folder_that_holds_one_decides() {
    let paths = [
        "mmproj-F16.gguf",
        "a/mmproj-F16.gguf",
        "a/bc/mmproj-F16.gguf",
    ];
    assert_eq!(chosen(&paths, "a/b/M-Q4_K_M.gguf"), one(paths[1]));
    assert_eq!(chosen(&paths, "a/bc/M-Q4_K_M.gguf"), one(paths[2]));
    assert_eq!(chosen(&paths, "b/M-Q4_K_M.gguf"), one(paths[0]));
    assert_eq!(
        chosen(&paths[1..2], "M-Q4_K_M.gguf"),
        ProjectorChoice::OutOfReach(vec![paths[1].to_string()])
    );
    assert_eq!(
        chosen(&["M-Q4_K_M.gguf"], "M-Q4_K_M.gguf"),
        ProjectorChoice::NotPublished
    );
}

#[test]
fn projectors_the_names_do_not_tell_apart_are_all_named() {
    let audio_and_speech = [
        "mmproj-DuplexJev-27B-audio-F16.gguf",
        "mmproj-Sophon-TTS-Flash-F16.gguf",
    ];
    let twice = ["mmproj-F16.gguf", "mmproj-model-f16.gguf"];
    for paths in [audio_and_speech, twice] {
        assert_eq!(
            chosen(&paths, "DuplexJev-27B-Q4_K_M.gguf"),
            ProjectorChoice::Several(paths.map(str::to_string).to_vec())
        );
    }
}

/// WPM-16: a file that states its precision goes before one that does not.
#[test]
fn a_projector_without_a_precision_goes_last() {
    let paths = ["mmproj.gguf", "mmproj-F16.gguf"];
    for model in ["M-Q4_K_M.gguf", "M.gguf"] {
        assert_eq!(chosen(&paths, model), one(paths[1]), "{model}");
    }
    assert_eq!(chosen(&paths[..1], "M-Q4_K_M.gguf"), one(paths[0]));
}

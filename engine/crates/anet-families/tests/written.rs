//! specs/0192, FAM-7: a small model of every architecture the runtime has
//! settings for is written with the engine's own test vocabulary, and the
//! file is one the engine's header reader takes.

use anet_families::{LEFT_OUT, architectures, small_models_of, write};
use anet_test_support::small_words::{CHAT_TEMPLATE, CONTEXT_LENGTH, small_vocabulary};

/// Its vocabulary holds sound codes and cannot be the tests'.
const NO_TEXT: &str = "qwen3tts";

#[test]
fn every_architecture_with_settings_is_written_with_the_engines_words() {
    let folder = anet_test_support::private_temp_dir();
    let names = architectures();
    assert!(names.len() > 100, "{names:?}");
    let mut failed = Vec::new();
    // Each name left out is one the runtime has.
    for (left_out, _) in LEFT_OUT {
        assert!(names.iter().any(|name| name == left_out), "{left_out}");
    }
    let models = names
        .iter()
        .filter(|name| *name != NO_TEXT)
        .flat_map(|name| small_models_of(name).expect("a name"));
    for (index, model) in models.enumerate() {
        let path = folder.path().join(format!("{index}.gguf"));
        if let Err(error) = write(&model, &path) {
            failed.push(error.to_string());
            continue;
        }
        let header = anet_gguf::read(&path).expect("the engine reads the header");
        std::fs::remove_file(&path).expect("the file is removed");
        assert_eq!(
            header.string("general.architecture").unwrap(),
            Some(model.architecture.as_str())
        );
        assert_eq!(
            header.string("tokenizer.chat_template").unwrap(),
            Some(CHAT_TEMPLATE),
            "{model:?}"
        );
        assert_eq!(
            header
                .u32(&format!("{}.context_length", model.architecture))
                .unwrap(),
            Some(CONTEXT_LENGTH),
            "{model:?}"
        );
        assert_eq!(
            header.array_len("tokenizer.ggml.tokens").unwrap(),
            Some(small_vocabulary(&[]).tokens.len() as u64),
            "{model:?}"
        );
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The header reader refuses what the runtime has no room for, and nothing
/// the runtime takes (found with a published file of 896 experts).
#[test]
fn the_reader_allows_as_many_experts_as_the_runtime() {
    const RUNTIME: &str = include_str!("../../../runtime/lm-sys/native/src/lm-hparams.h");
    let limit = RUNTIME
        .lines()
        .find_map(|line| line.strip_prefix("#define LM_MAX_EXPERTS "))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|number| number.parse().ok());
    assert_eq!(limit, Some(anet_gguf::experts::MAX_EXPERTS));
}

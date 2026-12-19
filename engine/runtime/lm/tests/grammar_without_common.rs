//! Checks that the grammar samplers work when the `common` feature is off.
//!
//! Set `LM_TEST_VOCAB_GGUF` to a GGUF file to run these.

use std::sync::OnceLock;

use anet_lm::backend::LmBackend;
use anet_lm::model::params::LmModelParams;
use anet_lm::model::LmModel;
use anet_lm::sampling::LmSampler;
use anet_lm::GrammarError;

const GRAMMAR: &str = r#"root ::= "{" "\"a\"" ":" [0-9] "}""#;

/// The vocabulary given by `LM_TEST_VOCAB_GGUF`, or `None` to skip.
///
/// The backend can be started only one time in a process, and the tests share
/// this process, so both the backend and the model are made one time here.
/// `vocab_only` keeps the load cheap: a grammar needs the token table and no
/// tensor data.
fn model() -> Option<&'static LmModel> {
    static MODEL: OnceLock<Option<(LmBackend, LmModel)>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let path = std::env::var("LM_TEST_VOCAB_GGUF").ok()?;
            let backend = LmBackend::init().unwrap();
            let params = LmModelParams::default().with_vocab_only(true);
            let model = LmModel::load_from_file(&backend, path, &params).unwrap();
            Some((backend, model))
        })
        .as_ref()
        .map(|(_backend, model)| model)
}

#[test]
fn grammar_is_accepted() {
    let Some(model) = model() else {
        return;
    };
    assert!(LmSampler::grammar(model, GRAMMAR, "root").is_ok());
}

#[test]
fn lazy_patterns_grammar_is_accepted() {
    let Some(model) = model() else {
        return;
    };
    let patterns = vec![r"\{".to_string()];
    assert!(LmSampler::grammar_lazy_patterns(model, GRAMMAR, "root", &patterns, &[]).is_ok());
}

#[test]
fn unparseable_grammar_gives_null_grammar() {
    let Some(model) = model() else {
        return;
    };
    assert_eq!(
        LmSampler::grammar(model, "root ::= <<<", "root").err(),
        Some(GrammarError::NullGrammar)
    );
}

#[test]
fn grammar_root_is_checked() {
    let Some(model) = model() else {
        return;
    };
    assert_eq!(
        LmSampler::grammar(model, GRAMMAR, "missing").err(),
        Some(GrammarError::RootNotFound)
    );
}

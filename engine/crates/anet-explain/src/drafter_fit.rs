//! Whether a file can draft for a model, read from both files' headers
//! before either is loaded (specs/0174, DRM-10 and DRM-12).

use anet_gguf::{GgufError, GgufHeader, MetadataArray, MetadataValue};

use crate::errors::MemoryError;
use crate::memory::ModelShape;

const ARCHITECTURE_KEY: &str = "general.architecture";
const TOKENIZER_KEY: &str = "tokenizer.ggml.model";
const TOKENS_KEY: &str = "tokenizer.ggml.tokens";
const BLOCK_DRAFTER_ARCHITECTURE: &str = "dflash";
/// These draft from what the target computed and cannot read a text alone.
const PREDICTION_HEADS: [&str; 2] = ["eagle3", "gemma4-assistant"];
/// These read a text with an encoder first and answer from what it gave.
const ENCODER_DECODERS: [&str; 2] = ["t5", "t5encoder"];

/// How a drafter comes to its tokens.
#[derive(Debug, Clone, PartialEq)]
pub enum DrafterKind {
    /// It works from what the target computed and drafts a block at once.
    Block,
    /// It is a small language model that reads the text itself.
    Ordinary(Box<ModelShape>),
}

#[derive(Debug, thiserror::Error)]
pub enum DrafterMismatch {
    #[error("its header is not usable: {0}")]
    Header(#[from] GgufError),
    #[error("its memory cannot be planned: {0}")]
    Memory(#[from] MemoryError),
    #[error("the {0} file names no {1}")]
    Missing(&'static str, &'static str),
    #[error("its architecture, {0}, has recurrent layers, which cannot be cut back after a refused draft")]
    Recurrent(String),
    #[error("its architecture, {0}, does not generate text")]
    GeneratesNoText(String),
    #[error("its architecture, {0}, reads what the model computed and not the text, which is not supported")]
    PredictionHead(String),
    #[error("its tokenizer is of the kind {drafter:?}, the model's of the kind {target:?}")]
    TokenizerKind { target: String, drafter: String },
    #[error("token {id} is {drafter:?} in its vocabulary and {target:?} in the model's")]
    Token {
        id: usize,
        target: String,
        drafter: String,
    },
}

/// The kind of the drafter with the header `drafter`, or why it cannot
/// draft for the model with the header `target`. What a block drafter reads
/// of its target is checked when it is loaded.
pub fn drafter_kind(
    target: &GgufHeader,
    drafter: &GgufHeader,
) -> Result<DrafterKind, DrafterMismatch> {
    let architecture = drafter
        .string(ARCHITECTURE_KEY)?
        .ok_or(DrafterMismatch::Missing("drafter's", ARCHITECTURE_KEY))?;
    if architecture == BLOCK_DRAFTER_ARCHITECTURE {
        return Ok(DrafterKind::Block);
    }
    if PREDICTION_HEADS.contains(&architecture) {
        return Err(DrafterMismatch::PredictionHead(architecture.to_string()));
    }
    let is_pooled = drafter
        .u32(&format!("{architecture}.pooling_type"))?
        .is_some_and(|pooling| pooling != 0);
    if is_pooled || ENCODER_DECODERS.contains(&architecture) {
        return Err(DrafterMismatch::GeneratesNoText(architecture.to_string()));
    }
    let shape = ModelShape::from_header(drafter)?;
    if !shape.has_memory {
        return Err(DrafterMismatch::GeneratesNoText(architecture.to_string()));
    }
    if shape.has_recurrent_layers() {
        return Err(DrafterMismatch::Recurrent(architecture.to_string()));
    }
    check_vocabularies(target, drafter)?;
    Ok(DrafterKind::Ordinary(Box::new(shape)))
}

fn check_vocabularies(target: &GgufHeader, drafter: &GgufHeader) -> Result<(), DrafterMismatch> {
    let target_kind = tokenizer_kind(target, "model's")?;
    let drafter_kind = tokenizer_kind(drafter, "drafter's")?;
    if target_kind != drafter_kind {
        return Err(DrafterMismatch::TokenizerKind {
            target: target_kind.to_string(),
            drafter: drafter_kind.to_string(),
        });
    }
    let target_tokens = tokens(target, "model's")?;
    let drafter_tokens = tokens(drafter, "drafter's")?;
    let first_that_differs = target_tokens
        .iter()
        .zip(drafter_tokens)
        .position(|(of_target, of_drafter)| of_target != of_drafter);
    match first_that_differs {
        Some(id) => Err(DrafterMismatch::Token {
            id,
            target: target_tokens[id].clone(),
            drafter: drafter_tokens[id].clone(),
        }),
        None => Ok(()),
    }
}

/// The files spell a token as their kind of tokenizer does, so texts of two
/// kinds cannot be compared.
fn tokenizer_kind<'header>(
    header: &'header GgufHeader,
    whose: &'static str,
) -> Result<&'header str, DrafterMismatch> {
    header
        .string(TOKENIZER_KEY)?
        .ok_or(DrafterMismatch::Missing(whose, TOKENIZER_KEY))
}

fn tokens<'header>(
    header: &'header GgufHeader,
    whose: &'static str,
) -> Result<&'header [String], DrafterMismatch> {
    match header.get(TOKENS_KEY) {
        Some(MetadataValue::Array(MetadataArray::String(tokens))) => Ok(tokens),
        _ => Err(DrafterMismatch::Missing(whose, TOKENS_KEY)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::small_model_file::Value;
    use crate::small_models::{header_with, headers, NORMAL_TOKEN};

    fn with_tokens(further: &[(&str, i32)]) -> GgufHeader {
        header_with(further, Vec::new())
    }

    fn refusal(target: &GgufHeader, drafter: &GgufHeader) -> String {
        drafter_kind(target, drafter)
            .expect_err("the pair does not fit")
            .to_string()
    }

    #[test]
    fn a_smaller_model_with_the_same_tokens_fits() {
        let short = with_tokens(&[("aa", NORMAL_TOKEN)]);
        let long = with_tokens(&[("aa", NORMAL_TOKEN), ("bb", NORMAL_TOKEN)]);
        for (target, drafter) in [(&short, &short), (&short, &long), (&long, &short)] {
            let kind = drafter_kind(target, drafter).expect("the pair fits");
            assert!(matches!(kind, DrafterKind::Ordinary(_)), "{kind:?}");
        }
        let window = headers().window;
        assert!(drafter_kind(&headers().dense, &window).is_ok());
    }

    #[test]
    fn the_first_token_that_differs_is_named_with_both_texts() {
        let target = with_tokens(&[("aa", NORMAL_TOKEN), ("bb", NORMAL_TOKEN)]);
        let drafter = with_tokens(&[("ab", NORMAL_TOKEN), ("ba", NORMAL_TOKEN)]);
        let first = with_tokens(&[])
            .get(TOKENS_KEY)
            .map(|tokens| match tokens {
                MetadataValue::Array(MetadataArray::String(tokens)) => tokens.len(),
                other => panic!("{other:?}"),
            })
            .expect("tokens");
        assert_eq!(
            refusal(&target, &drafter),
            format!("token {first} is \"ab\" in its vocabulary and \"aa\" in the model's")
        );
    }

    #[test]
    fn a_tokenizer_of_another_kind_is_refused() {
        let other = crate::small_models::header_with_tokenizer("gpt2");
        let refused = refusal(&with_tokens(&[]), &other);
        assert!(
            refused.contains("\"gpt2\"") && refused.contains("\"llama\""),
            "{refused}"
        );
    }

    #[test]
    fn a_model_that_cannot_be_cut_back_or_writes_no_text_is_refused_by_name() {
        let target = headers().dense;
        let recurrent = refusal(&target, &headers().hybrid);
        assert!(recurrent.contains("lfm2"), "{recurrent}");
        let embeds = header_with(
            &[],
            vec![("qwen3.pooling_type".to_string(), Value::Unsigned(3))],
        );
        let refused = refusal(&target, &embeds);
        assert!(
            refused.contains("qwen3") && refused.contains("generate text"),
            "{refused}"
        );
    }

    /// The runtime makes no context for them on their own.
    #[test]
    fn a_head_that_needs_what_the_target_computed_is_refused_by_name() {
        for architecture in PREDICTION_HEADS {
            let head = crate::small_models::header_of_architecture(architecture);
            let refused = refusal(&headers().dense, &head);
            assert!(refused.contains(architecture), "{refused}");
        }
    }

    #[test]
    fn a_block_drafter_is_known_by_its_architecture() {
        let drafter = crate::small_models::block_drafter_header();
        let kind = drafter_kind(&headers().dense, &drafter).expect("the pair fits");
        assert_eq!(kind, DrafterKind::Block);
    }
}

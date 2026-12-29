//! Whether a file can draft for a model, read from both files' headers
//! before either is loaded (specs/0174, DRM-10 and DRM-12).

use anet_gguf::{GgufError, GgufHeader, MetadataArray, MetadataValue};

use crate::errors::MemoryError;
use crate::measure::{MeasuredModel, WeightsPlace};
use crate::memory::shape::BLOCK_DRAFTER;
use crate::memory::{HeaderFacts, ModelShape};

const BLOCK: &str = "block";
const ORDINARY: &str = "ordinary";
const ARCHITECTURE_KEY: &str = "general.architecture";
const TOKENIZER_KEY: &str = "tokenizer.ggml.model";
const TOKENS_KEY: &str = "tokenizer.ggml.tokens";
/// These draft from what the target computed and cannot read a text alone.
const PREDICTION_HEADS: [&str; 2] = ["eagle3", "gemma4-assistant"];
/// These read a text with an encoder first and answer from what it gave.
const ENCODER_DECODERS: [&str; 2] = ["t5", "t5encoder"];

/// How a drafter comes to its tokens.
#[derive(Debug, Clone, PartialEq)]
pub enum DrafterKind {
    /// It works from what the target computed and drafts a block at once.
    Block(Box<BlockDrafterShape>),
    /// It is a small language model that reads the text itself.
    Ordinary(Box<ModelShape>),
}

impl DrafterKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Block(_) => BLOCK,
            Self::Ordinary(_) => ORDINARY,
        }
    }

    /// The tokens of a block, or `None` for a drafter that drafts one token
    /// after another.
    pub fn block_size(&self) -> Option<u32> {
        match self {
            Self::Block(blocks) => Some(blocks.block_size),
            Self::Ordinary(_) => None,
        }
    }

    pub(crate) fn measured_model(&self) -> &MeasuredModel {
        match self {
            Self::Block(blocks) => &blocks.model,
            Self::Ordinary(shape) => shape.measured_model(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BlockDrafterShape {
    pub facts: HeaderFacts,
    /// It can only be measured beside the model it drafts for.
    pub(crate) model: MeasuredModel,
    /// The most tokens the drafter proposes in one pass.
    pub block_size: u32,
    /// Whether the drafter predicts from the committed token at position 0
    /// of its block rather than from the positions after it.
    pub anchor_first: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum DrafterMismatch {
    #[error("its header is not usable: {0}")]
    Header(#[from] GgufError),
    #[error("its memory cannot be planned: {0}")]
    Memory(#[from] MemoryError),
    #[error("the {0} file names no {1}")]
    Missing(&'static str, &'static str),
    #[error("its block size is not a positive number")]
    BlockSize,
    #[error("it reads features {drafter} wide, the model's are {target}")]
    FeatureWidth { target: u32, drafter: u32 },
    #[error("its vocabulary has {drafter} tokens, the model's {target}")]
    VocabularySize { target: u32, drafter: u32 },
    #[error("it names no layers of the model to read")]
    NoTargetLayers,
    #[error("it reads layer {layer} of the model, which has {layers}")]
    TargetLayer { layer: i64, layers: u32 },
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
/// draft for the model with the header `target`, wherever either is loaded.
pub fn drafter_kind(
    target: &GgufHeader,
    drafter: &GgufHeader,
) -> Result<DrafterKind, DrafterMismatch> {
    drafter_kind_on(target, drafter, WeightsPlace::Cpu { repack: true })
}

/// The same for a drafter whose weights go to `place`.
pub(crate) fn drafter_kind_on(
    target: &GgufHeader,
    drafter: &GgufHeader,
    place: WeightsPlace,
) -> Result<DrafterKind, DrafterMismatch> {
    if is_block_drafter(drafter)? {
        let blocks = block_drafter(drafter, place)?;
        check_block_target(target, drafter, &blocks.facts)?;
        return Ok(DrafterKind::Block(Box::new(blocks)));
    }
    check_generates_text(drafter)?;
    check_vocabularies(target, drafter)?;
    ordinary_drafter(drafter, place)
}

/// The kind of a drafter as its own header tells it, or why it drafts for no
/// model.
pub(crate) fn kind_of_file(
    drafter: &GgufHeader,
    place: WeightsPlace,
) -> Result<DrafterKind, DrafterMismatch> {
    if is_block_drafter(drafter)? {
        return block_drafter(drafter, place).map(|blocks| DrafterKind::Block(Box::new(blocks)));
    }
    check_generates_text(drafter)?;
    ordinary_drafter(drafter, place)
}

/// What a drafter's header alone says of its kind, and the tokens of a
/// block.
pub(crate) fn kind_by_name(
    drafter: &GgufHeader,
) -> Result<(&'static str, Option<u32>), DrafterMismatch> {
    Ok(if is_block_drafter(drafter)? {
        (BLOCK, drafter.u32("dflash.block_size")?)
    } else {
        (ORDINARY, None)
    })
}

fn architecture_of(drafter: &GgufHeader) -> Result<&str, DrafterMismatch> {
    drafter
        .string(ARCHITECTURE_KEY)?
        .ok_or(DrafterMismatch::Missing("drafter's", ARCHITECTURE_KEY))
}

fn is_block_drafter(drafter: &GgufHeader) -> Result<bool, DrafterMismatch> {
    Ok(architecture_of(drafter)? == BLOCK_DRAFTER)
}

/// Refuses by the header alone a file that reads no text or writes none.
fn check_generates_text(drafter: &GgufHeader) -> Result<(), DrafterMismatch> {
    let architecture = architecture_of(drafter)?;
    if PREDICTION_HEADS.contains(&architecture) {
        return Err(DrafterMismatch::PredictionHead(architecture.to_string()));
    }
    let is_pooled = drafter
        .u32(&format!("{architecture}.pooling_type"))?
        .is_some_and(|pooling| pooling != 0);
    if is_pooled || ENCODER_DECODERS.contains(&architecture) {
        return Err(DrafterMismatch::GeneratesNoText(architecture.to_string()));
    }
    Ok(())
}

/// A small language model, by what the runtime makes of it.
fn ordinary_drafter(
    drafter: &GgufHeader,
    place: WeightsPlace,
) -> Result<DrafterKind, DrafterMismatch> {
    let shape = ModelShape::of(drafter, place)?;
    if !shape.has_memory() {
        return Err(DrafterMismatch::GeneratesNoText(shape.facts.architecture));
    }
    if shape.has_recurrent_layers() {
        return Err(DrafterMismatch::Recurrent(shape.facts.architecture));
    }
    Ok(DrafterKind::Ordinary(Box::new(shape)))
}

fn block_drafter(
    drafter: &GgufHeader,
    place: WeightsPlace,
) -> Result<BlockDrafterShape, DrafterMismatch> {
    let block_size = drafter
        .u32("dflash.block_size")?
        .filter(|block_size| *block_size > 0)
        .ok_or(DrafterMismatch::BlockSize)?;
    Ok(BlockDrafterShape {
        facts: HeaderFacts::of(drafter)?,
        model: MeasuredModel {
            files: drafter.files.clone(),
            place,
        },
        block_size,
        anchor_first: drafter.bool("dflash.sample_from_anchor")?.unwrap_or(false),
    })
}

/// A block drafter reads what `target` computed in the layers it names and
/// uses its token tables (specs/0146, BDS-4).
fn check_block_target(
    target: &GgufHeader,
    drafter: &GgufHeader,
    shape: &HeaderFacts,
) -> Result<(), DrafterMismatch> {
    let target_shape = HeaderFacts::of(target)?;
    if shape.n_embd != target_shape.n_embd {
        return Err(DrafterMismatch::FeatureWidth {
            target: target_shape.n_embd,
            drafter: shape.n_embd,
        });
    }
    if shape.n_vocab != target_shape.n_vocab {
        return Err(DrafterMismatch::VocabularySize {
            target: target_shape.n_vocab,
            drafter: shape.n_vocab,
        });
    }
    let target_layers = match drafter.get("dflash.target_layers") {
        Some(MetadataValue::Array(MetadataArray::I32(layers))) => {
            layers.iter().map(|layer| i64::from(*layer)).collect()
        }
        Some(MetadataValue::Array(MetadataArray::U32(layers))) => {
            layers.iter().map(|layer| i64::from(*layer)).collect()
        }
        _ => Vec::new(),
    };
    if target_layers.is_empty() {
        return Err(DrafterMismatch::NoTargetLayers);
    }
    let readable = 0..i64::from(target_shape.n_layer);
    match target_layers.iter().find(|layer| !readable.contains(layer)) {
        Some(layer) => Err(DrafterMismatch::TargetLayer {
            layer: *layer,
            layers: target_shape.n_layer,
        }),
        None => Ok(()),
    }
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
        assert_eq!(kind.block_size(), Some(crate::small_models::SMALL_BLOCK));
        assert_eq!(kind.as_str(), "block");
    }

    /// BDS-4: the runtime aborts the process on some of these, so they are
    /// found in the header.
    #[test]
    fn a_block_drafter_that_does_not_fit_its_model_is_refused_by_name() {
        use anet_gguf::{MetadataArray, MetadataValue};

        let target = &headers().dense;
        let drafter = crate::small_models::block_drafter_header();
        let changed = |key: &str, value: MetadataValue| {
            let mut changed = drafter.clone();
            changed.metadata.insert(key.to_string(), value);
            refusal(target, &changed)
        };
        let layers = |layers: &[i32]| MetadataValue::Array(MetadataArray::I32(layers.to_vec()));
        for (key, value, reason) in [
            ("dflash.block_size", MetadataValue::U32(0), "block size"),
            (
                "dflash.embedding_length",
                MetadataValue::U32(128),
                "128 wide",
            ),
            ("dflash.target_layers", layers(&[]), "names no layers"),
            ("dflash.target_layers", layers(&[1, 99]), "layer 99"),
            ("dflash.target_layers", layers(&[-1]), "layer -1"),
        ] {
            let refused = changed(key, value);
            assert!(refused.contains(reason), "{key}: {refused}");
        }
        let longer = with_tokens(&[("aa", NORMAL_TOKEN)]);
        let refused = refusal(&longer, &drafter);
        assert!(refused.contains("its vocabulary has"), "{refused}");
    }
}

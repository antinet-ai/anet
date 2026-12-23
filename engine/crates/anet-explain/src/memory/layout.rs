//! What about a context decides its memory, and what one step computes in
//! it (specs/0022, MEM-4 and MEM-5; specs/0173, KVC-1).

use std::num::NonZeroU32;

use super::{CachePrecision, ModelShape};
use crate::errors::MemoryError;
use crate::llm::FlashAttention;

/// Architectures whose every attention the runtime computes in one
/// operation where flash attention is on, so a step stores no score for
/// each head and cell. Each was read in the runtime's source and its
/// compute buffer compared with [`compute_bound`] (specs/0173, KVC-1); one
/// that is not named here keeps the room for its scores. T5 adds a position
/// bias to the scores, Grok's flash attention is off, and DeepSeek 4 has a
/// softmax of its own, so none of them belongs here.
const STORES_NO_ATTENTION_SCORES: &[&str] = &[
    "gemma3",
    "gpt-oss",
    "granite",
    "granitemoe",
    "lfm2",
    "lfm2moe",
    "llama",
    "phi3",
    "qwen2",
    "qwen3",
    "qwen35",
    "qwen3vl",
];

/// Whether every attention of the architecture goes through the runtime's
/// flash attention where that is on.
pub(super) fn stores_no_attention_scores(architecture: &str) -> bool {
    STORES_NO_ATTENTION_SCORES.contains(&architecture)
}

/// The cells a sliding-window layer of a context holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowCells {
    /// As many as every other layer.
    WholeContext,
    /// The window of each sequence and one micro-batch (specs/0173, KVC-3).
    WindowOnly,
}

/// How a context is made, as far as its memory depends on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextLayout {
    pub tokens: u32,
    pub micro_batch: u32,
    /// The sequences that share the cells of the context.
    pub sequences: NonZeroU32,
    pub window_cells: WindowCells,
    pub flash_attention: FlashAttention,
    /// How the attention cells are stored.
    pub precision: CachePrecision,
}

impl ContextLayout {
    /// A chat context of `tokens` cells shared by `sequences` sequences, in
    /// full precision.
    pub fn chat(tokens: u32, sequences: NonZeroU32, flash_attention: FlashAttention) -> Self {
        Self {
            tokens,
            micro_batch: super::runtime_ubatch(tokens),
            sequences,
            window_cells: WindowCells::WindowOnly,
            flash_attention,
            precision: CachePrecision::Full,
        }
    }

    pub fn with_precision(self, precision: CachePrecision) -> Self {
        Self { precision, ..self }
    }
}

/// A bound on the runtime's compute buffer in bytes: for each token of a
/// micro-batch the scores of the vocabulary, the intermediate values of the
/// layers, and what attention needs for each cell.
pub(super) fn compute_bound(
    shape: &ModelShape,
    layout: &ContextLayout,
) -> Result<u64, MemoryError> {
    let floats_per_token = u64::from(shape.n_vocab)
        + 32 * u64::from(shape.n_embd)
        + u64::from(layout.tokens) * attention_floats_per_cell(shape, layout.flash_attention);
    u64::from(layout.micro_batch)
        .checked_mul(4 * floats_per_token)
        .ok_or(MemoryError::SizeOverflow)
}

/// The attention masks, and the score of each head where the runtime stores
/// them. A model with sliding-window layers has two masks, of two bytes for
/// each cell with flash attention and of four without. On a GPU, where the
/// runtime alone chooses flash attention, it fills them in host memory and
/// copies them to the device.
fn attention_floats_per_cell(shape: &ModelShape, flash_attention: FlashAttention) -> u64 {
    let heads = u64::from(shape.n_head_max());
    let masks = match flash_attention {
        FlashAttention::On => 1,
        FlashAttention::ChosenByRuntime => 2,
        FlashAttention::Off => return heads + 4,
    };
    if stores_no_attention_scores(&shape.architecture) {
        masks
    } else {
        heads.max(masks)
    }
}

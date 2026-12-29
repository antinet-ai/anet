//! How a context is made, in the terms its memory depends on (specs/0191,
//! MSR-1). The runtime's parameters come from here for a real context and
//! for a measured one, so that both are the same.

use std::num::NonZeroU32;

use anet_lm::context::params::{LmContextParams, LmPoolingType};
use serde::{Deserialize, Serialize};

use super::precision::cell_type;
use super::CachePrecision;
use crate::llm::FlashAttention;

/// The cells a sliding-window layer of a context holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WindowCells {
    /// As many as every other layer.
    WholeContext,
    /// The window of each sequence and one micro-batch (specs/0173, KVC-3).
    WindowOnly,
}

/// What a context is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Purpose {
    Chat,
    /// One vector for each input, pooled as the model says.
    Embedding,
    /// One score for each input, from the model's classification head.
    Ranking,
    /// Drafts for the context it is made beside, a block of this many
    /// tokens at a time.
    BlockDrafts {
        block_size: u32,
        /// Whether a block starts with the last token that was kept.
        anchor_first: bool,
    },
}

/// How a context is made, as far as its memory depends on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContextLayout {
    pub purpose: Purpose,
    pub tokens: u32,
    /// The most tokens one step is given.
    pub batch: u32,
    pub micro_batch: u32,
    /// The sequences that share the cells of the context.
    pub sequences: NonZeroU32,
    pub window_cells: WindowCells,
    pub flash_attention: FlashAttention,
    /// How the attention cells are stored.
    pub precision: CachePrecision,
    /// The tokens whose recurrent state is kept so that they can be taken
    /// back (specs/0146, BDS-1).
    pub rollback_tokens: u32,
    /// The most rows of scores one step asks for.
    pub output_rows: u32,
}

impl ContextLayout {
    /// A chat context of `tokens` cells shared by `sequences` sequences, in
    /// full precision and without drafts.
    pub fn chat(tokens: u32, sequences: NonZeroU32, flash_attention: FlashAttention) -> Self {
        Self {
            purpose: Purpose::Chat,
            tokens,
            batch: tokens,
            micro_batch: super::runtime_ubatch(tokens),
            sequences,
            window_cells: WindowCells::WindowOnly,
            flash_attention,
            precision: CachePrecision::Full,
            rollback_tokens: 0,
            output_rows: sequences.get(),
        }
    }

    pub fn with_precision(self, precision: CachePrecision) -> Self {
        Self { precision, ..self }
    }

    /// With room to check up to `draft_tokens` drafted tokens of every
    /// sequence in one step, of which `rollback_tokens` can be taken back
    /// where the model keeps a state for that.
    pub fn with_drafts(self, draft_tokens: u32, rollback_tokens: u32) -> Self {
        Self {
            rollback_tokens,
            output_rows: self
                .sequences
                .get()
                .saturating_mul(draft_tokens.saturating_add(1)),
            ..self
        }
    }

    pub(crate) fn parameters(&self, threads: i32, on_gpu: bool) -> LmContextParams {
        let cells = cell_type(self.precision);
        let parameters = LmContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.tokens))
            .with_n_batch(self.batch)
            .with_n_ubatch(self.micro_batch)
            .with_n_seq_max(self.sequences.get())
            .with_kv_unified(self.sequences.get() > 1)
            .with_swa_full(self.window_cells == WindowCells::WholeContext)
            .with_flash_attention_policy(self.flash_attention.policy())
            .with_type_k(cells)
            .with_type_v(cells)
            .with_n_rs_seq(self.rollback_tokens)
            .with_n_threads(threads)
            .with_n_threads_batch(threads)
            .with_op_offload(on_gpu);
        match self.purpose {
            Purpose::Chat => parameters.with_kv_unified(true),
            Purpose::Embedding => parameters
                .with_embeddings(true)
                .with_pooling_type(LmPoolingType::Unspecified),
            Purpose::Ranking => parameters
                .with_embeddings(true)
                .with_pooling_type(LmPoolingType::Rank),
            Purpose::BlockDrafts { block_size, .. } => parameters
                .with_kv_unified(true)
                .with_n_outputs_max_per_seq(block_size.saturating_add(1)),
        }
    }
}

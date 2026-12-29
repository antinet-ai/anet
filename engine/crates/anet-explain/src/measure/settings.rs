//! How a context is made, in the terms its memory depends on. The runtime's
//! parameters come from here for a real context and for a measured one, so
//! that both are the same (specs/0191, MSR-1).

use std::num::NonZeroU32;

use anet_lm::context::params::{KvCacheType, LmContextParams, LmPoolingType};
use serde::{Deserialize, Serialize};

use crate::llm::FlashAttention;
use crate::memory::CachePrecision;

/// What a context is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Purpose {
    Chat,
    /// One vector for each input, pooled as the model says.
    Embedding,
    /// One score for each input, from the model's classification head.
    Ranking,
    /// Drafts for the context it is made beside, a block of this many tokens
    /// at a time.
    BlockDrafts {
        block_size: u32,
        /// Whether a block starts with the last token that was kept.
        anchor_first: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContextSettings {
    pub purpose: Purpose,
    pub tokens: u32,
    pub batch: u32,
    pub micro_batch: u32,
    /// The sequences that share the cells of the context.
    pub sequences: NonZeroU32,
    /// Whether a layer that attends to a window keeps the cells of the whole
    /// context.
    pub keeps_whole_context: bool,
    pub flash_attention: FlashAttention,
    pub precision: CachePrecision,
    /// The tokens whose recurrent state is kept so that they can be taken
    /// back.
    pub rollback_tokens: u32,
    /// The most rows of scores one step asks for.
    pub output_rows: u32,
    pub threads: u32,
    pub on_gpu: bool,
}

impl ContextSettings {
    pub(crate) fn parameters(&self) -> LmContextParams {
        let threads = i32::try_from(self.threads).unwrap_or(i32::MAX);
        let parameters = LmContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.tokens))
            .with_n_batch(self.batch)
            .with_n_ubatch(self.micro_batch)
            .with_n_seq_max(self.sequences.get())
            .with_kv_unified(self.sequences.get() > 1)
            .with_swa_full(self.keeps_whole_context)
            .with_flash_attention_policy(self.flash_attention.policy())
            .with_type_k(self.cells())
            .with_type_v(self.cells())
            .with_n_rs_seq(self.rollback_tokens)
            .with_n_threads(threads)
            .with_n_threads_batch(threads)
            .with_op_offload(self.on_gpu);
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

    pub(crate) fn cells(&self) -> KvCacheType {
        crate::memory::precision::cell_type(self.precision)
    }
}

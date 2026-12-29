//! The context a model is served with and what it takes, from one place for
//! the load, the listing and the check of a pulled model (specs/0160,
//! POL-6).

use super::{CachePrecision, ContextLayout, ContextMemory, ModelShape, Purpose, WindowCells};
use crate::embed::EMBEDDING_SEQUENCES;
use crate::errors::MemoryError;
use std::num::NonZeroU32;

/// What a context is opened for, which decides its micro-batch and so its
/// memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextUse {
    /// A chat context in which this many requests may be computed at once,
    /// completions on a sequence of their own not counted (specs/0063;
    /// specs/0172, FIM-30).
    Chat {
        sequences: NonZeroU32,
        precision: CachePrecision,
        /// The most tokens drafted ahead of an answer, 0 for none.
        draft_tokens: u32,
    },
    /// A context that answers with one vector or score for each input.
    Embedding,
}

/// The context a model is loaded to serve: the site's size in tokens and
/// its use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServingContext {
    pub tokens: u32,
    pub context_use: ContextUse,
}

impl ServingContext {
    /// The same context with its attention cells kept at `precision`; a
    /// pooled context has no choice.
    pub fn with_precision(self, precision: CachePrecision) -> Self {
        let context_use = match self.context_use {
            ContextUse::Chat {
                sequences,
                draft_tokens,
                ..
            } => ContextUse::Chat {
                sequences,
                precision,
                draft_tokens,
            },
            ContextUse::Embedding => ContextUse::Embedding,
        };
        Self {
            context_use,
            ..self
        }
    }
}

/// A context and what it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedContext {
    pub tokens: u32,
    pub micro_batch: u32,
    pub memory: ContextMemory,
}

impl ServingContext {
    /// How the context is made that a model of `shape` gets when it is
    /// asked to serve this.
    pub fn layout(&self, shape: &ModelShape) -> ContextLayout {
        match self.context_use {
            ContextUse::Chat {
                sequences,
                precision,
                draft_tokens,
            } => ContextLayout::chat(
                self.tokens,
                shape.context_sequences(sequences),
                shape.place().flash_attention(),
            )
            .with_precision(precision)
            .with_drafts(draft_tokens, shape.rollback_tokens(draft_tokens)),
            ContextUse::Embedding => pooled_layout(shape, self.tokens, Purpose::Embedding),
        }
    }
}

/// Pooled, non-causal attention cannot span two micro-batches (the runtime
/// refuses a sequence longer than one), so the micro-batch is the context.
/// A pooled model never gets a context beyond its own.
pub(crate) fn pooled_layout(shape: &ModelShape, tokens: u32, purpose: Purpose) -> ContextLayout {
    let tokens = tokens.min(shape.context_length);
    ContextLayout {
        purpose,
        tokens,
        batch: tokens,
        micro_batch: tokens,
        sequences: EMBEDDING_SEQUENCES,
        window_cells: WindowCells::WholeContext,
        flash_attention: shape.place().flash_attention(),
        precision: CachePrecision::Full,
        rollback_tokens: 0,
        output_rows: tokens.max(EMBEDDING_SEQUENCES.get()),
    }
}

/// The context a model of `shape` gets when it is asked to serve `serving`.
pub fn plan_serving_context(
    shape: &ModelShape,
    serving: ServingContext,
) -> Result<PlannedContext, MemoryError> {
    let plans = plan_serving_contexts(shape, &[serving])?;
    Ok(plans[0])
}

/// The same for several, asked for together. A file with a classification
/// head may be loaded for vectors or for scores, so the larger of the two
/// contexts is planned for it.
pub fn plan_serving_contexts(
    shape: &ModelShape,
    servings: &[ServingContext],
) -> Result<Vec<PlannedContext>, MemoryError> {
    let layouts: Vec<ContextLayout> = servings
        .iter()
        .map(|serving| serving.layout(shape))
        .collect();
    let ranking: Vec<ContextLayout> = layouts
        .iter()
        .filter(|layout| shape.has_scoring_head && layout.purpose == Purpose::Embedding)
        .map(|layout| ContextLayout {
            purpose: Purpose::Ranking,
            ..*layout
        })
        .collect();
    let mut asked = layouts.clone();
    asked.extend(&ranking);
    let memories = shape.context_memories(&asked)?;
    let (for_vectors, for_scores) = memories.split_at(layouts.len());
    let mut for_scores = for_scores.iter();
    Ok(layouts
        .iter()
        .zip(for_vectors)
        .map(|(layout, memory)| {
            let scores = if layout.purpose == Purpose::Embedding {
                for_scores.next()
            } else {
                None
            };
            PlannedContext {
                tokens: layout.tokens,
                micro_batch: layout.micro_batch,
                memory: match scores {
                    Some(scores) if scores.total() > memory.total() => *scores,
                    _ => *memory,
                },
            }
        })
        .collect())
}

#[cfg(test)]
#[path = "serving_tests.rs"]
mod tests;

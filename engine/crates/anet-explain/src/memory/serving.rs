//! The context a model is served with and what it takes, from one place for
//! the load, the listing and the check of a pulled model (specs/0160,
//! POL-6).

use super::{
    context_memory, CachePrecision, ContextLayout, ContextMemory, ModelShape, WindowCells,
};
use crate::embed::EMBEDDING_SEQUENCES;
use crate::errors::MemoryError;
use crate::llm::FlashAttention;
use std::num::NonZeroU32;

/// Architectures whose pooled graph computes no score for the words of the
/// vocabulary: the encoders, which have no output matrix, and the decoders
/// whose graph in the runtime leaves it out of a pooled context (POL-2).
const POOLED_WITHOUT_VOCABULARY: &[&str] = &[
    "bert",
    "jina-bert-v2",
    "jina-bert-v3",
    "nomic-bert",
    "nomic-bert-moe",
    "neo-bert",
    "eurobert",
    "modern-bert",
    "gemma-embedding",
    "qwen3",
];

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
            ContextUse::Chat { sequences, .. } => ContextUse::Chat {
                sequences,
                precision,
            },
            ContextUse::Embedding => ContextUse::Embedding,
        };
        Self {
            context_use,
            ..self
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedContext {
    pub tokens: u32,
    pub micro_batch: u32,
    pub memory: ContextMemory,
}

/// The context a model of `shape` gets when it is asked to serve `serving`.
pub fn plan_serving_context(
    shape: &ModelShape,
    serving: ServingContext,
    flash_attention: FlashAttention,
) -> Result<PlannedContext, MemoryError> {
    match serving.context_use {
        ContextUse::Chat {
            sequences,
            precision,
        } => {
            let layout = ContextLayout::chat(
                serving.tokens,
                shape.context_sequences(sequences),
                flash_attention,
            )
            .with_precision(precision);
            Ok(PlannedContext {
                tokens: layout.tokens,
                micro_batch: layout.micro_batch,
                memory: context_memory(shape, &layout)?,
            })
        }
        // Pooled, non-causal attention cannot span two micro-batches (the
        // runtime refuses a sequence longer than one), so the micro-batch
        // is the context.
        ContextUse::Embedding => {
            let tokens = serving.tokens.min(shape.context_length);
            Ok(PlannedContext {
                tokens,
                micro_batch: tokens,
                memory: pooled_context_memory(shape, tokens, flash_attention)?,
            })
        }
    }
}

/// POL-3: the memory of a pooled context of `n_ctx` tokens.
fn pooled_context_memory(
    shape: &ModelShape,
    n_ctx: u32,
    flash_attention: FlashAttention,
) -> Result<ContextMemory, MemoryError> {
    let caches = context_memory(
        shape,
        &ContextLayout {
            tokens: n_ctx,
            micro_batch: n_ctx,
            sequences: EMBEDDING_SEQUENCES,
            window_cells: WindowCells::WholeContext,
            flash_attention,
            precision: CachePrecision::Full,
        },
    )?;
    let tokens = u64::from(n_ctx);
    let width = u64::from(shape.n_embd);
    let vocabulary = if POOLED_WITHOUT_VOCABULARY.contains(&shape.architecture.as_str()) {
        0
    } else {
        u64::from(shape.n_vocab)
    };
    let attention = match flash_attention {
        FlashAttention::On => tokens,
        FlashAttention::ChosenByRuntime | FlashAttention::Off => tokens
            .checked_mul(u64::from(shape.n_head_max()))
            .ok_or(MemoryError::SizeOverflow)?,
    };
    let compute = width
        .checked_mul(32)
        .and_then(|hidden| hidden.checked_add(vocabulary))
        .and_then(|floats| floats.checked_add(attention))
        .and_then(|floats| floats.checked_mul(tokens))
        .and_then(|floats| floats.checked_mul(4))
        .ok_or(MemoryError::SizeOverflow)?;
    let rows = tokens.max(u64::from(EMBEDDING_SEQUENCES.get()));
    Ok(ContextMemory {
        kv: caches.kv,
        recurrent: caches.recurrent,
        compute,
        output: width
            .checked_mul(rows)
            .and_then(|floats| floats.checked_mul(4))
            .ok_or(MemoryError::SizeOverflow)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoder(architecture: &str) -> ModelShape {
        ModelShape {
            architecture: architecture.to_string(),
            context_length: 8194,
            n_layer: 24,
            n_embd: 1024,
            n_vocab: 250_002,
            n_head: vec![16; 24],
            n_head_kv: vec![16; 24],
            n_ff: vec![4096; 24],
            head_k_full: 64,
            head_v_full: 64,
            head_k_swa: 64,
            head_v_swa: 64,
            n_swa: 0,
            swa_layers: vec![false; 24],
            kv_layers_from_start: None,
            mla: false,
            key_index: vec![0; 24],
            recurrent_layers: vec![false; 24],
            n_embd_r: 0,
            n_embd_s: 0,
            has_memory: false,
            kv_on_recurrent_layers: false,
            holds_infill_marks: false,
        }
    }

    fn pooled(shape: &ModelShape, tokens: u32, flash_attention: FlashAttention) -> PlannedContext {
        let serving = ServingContext {
            tokens,
            context_use: ContextUse::Embedding,
        };
        plan_serving_context(shape, serving, flash_attention).unwrap()
    }

    /// POL-3: no term of a pooled encoder grows with the vocabulary, and on
    /// the CPU none with the attention heads.
    #[test]
    fn a_pooled_context_counts_no_vocabulary() {
        let planned = pooled(&encoder("bert"), 4096, FlashAttention::On);
        assert_eq!(planned.memory.compute, 4096 * 4 * (32 * 1024 + 4096));
        assert_eq!(planned.memory.output, 4096 * 4 * 1024);
        assert_eq!((planned.memory.kv, planned.memory.recurrent), (0, 0));

        let chosen = pooled(&encoder("bert"), 4096, FlashAttention::ChosenByRuntime);
        assert_eq!(chosen.memory.compute, 4096 * 4 * (32 * 1024 + 16 * 4096));
    }

    /// POL-3: an architecture not shown to leave the scores out keeps the
    /// room for them.
    #[test]
    fn an_unlisted_architecture_keeps_the_vocabulary_term() {
        let planned = pooled(&encoder("llama"), 4096, FlashAttention::On);
        assert_eq!(
            planned.memory.compute,
            4096 * 4 * (250_002 + 32 * 1024 + 4096)
        );
    }

    /// POL-6: a pooled model never gets a context beyond its own.
    #[test]
    fn a_pooled_context_is_at_most_the_models_own() {
        let mut shape = encoder("bert");
        shape.context_length = 512;
        let planned = pooled(&shape, 4096, FlashAttention::On);
        assert_eq!((planned.tokens, planned.micro_batch), (512, 512));
        assert_eq!(planned, pooled(&shape, 512, FlashAttention::On));
    }

    /// specs/0172, FIM-30: a model that holds infill marks has one sequence
    /// more, which its sliding-window layers hold cells for.
    #[test]
    fn a_model_with_infill_marks_is_planned_with_one_sequence_more() {
        let two = NonZeroU32::new(2).unwrap();
        let plan = |shape: &ModelShape| {
            let serving = ServingContext {
                tokens: 4096,
                context_use: ContextUse::Chat {
                    sequences: two,
                    precision: CachePrecision::Full,
                },
            };
            plan_serving_context(shape, serving, FlashAttention::On)
                .unwrap()
                .memory
        };
        let shape = ModelShape {
            has_memory: true,
            n_swa: 512,
            swa_layers: vec![true; 24],
            ..encoder("llama")
        };
        let marked = ModelShape {
            holds_infill_marks: true,
            ..shape.clone()
        };
        assert_eq!(marked.context_sequences(two).get(), 3);
        let window_cells = 512 * 2 * 16 * 64 * 2 * 24;
        assert_eq!(plan(&marked).kv - plan(&shape).kv, window_cells);
    }

    /// A chat context is planned as before.
    #[test]
    fn a_chat_context_keeps_its_own_micro_batch() {
        let shape = encoder("llama");
        let sequences = NonZeroU32::MIN;
        let serving = ServingContext {
            tokens: 4096,
            context_use: ContextUse::Chat {
                sequences,
                precision: CachePrecision::Full,
            },
        };
        let planned = plan_serving_context(&shape, serving, FlashAttention::On).unwrap();
        assert_eq!((planned.tokens, planned.micro_batch), (4096, 512));
        assert_eq!(
            planned.memory,
            context_memory(
                &shape,
                &ContextLayout::chat(4096, sequences, FlashAttention::On)
            )
            .unwrap()
        );
    }
}

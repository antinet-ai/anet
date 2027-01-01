//! What planning a load needs to know about a model: what its header
//! states for every architecture alike, and what the runtime makes of it,
//! which is asked of the runtime itself (specs/0191, MSR-1 and MSR-15).

use std::num::NonZeroU32;

use anet_gguf::GgufHeader;

use super::{ContextLayout, ContextMemory, ModelMemory};
use crate::context_facts::KeptStates;
use crate::errors::MemoryError;
use crate::infill::holds_infill_marks;
use crate::llm::FlashAttention;
use crate::measure::{
    measured, CellStorage, ContextPair, MeasureError, MeasuredContext, MeasuredModel,
    WeightsMemory, WeightsPlace, Which,
};
use crate::rank::RankHead;

/// The ways of keeping earlier states for which a sequence cut back was
/// compared with one that never read the tokens, on a small model of every
/// architecture that keeps them so, and found equal (specs/0192, FAM-9;
/// `anet-families`, `tests/computed.rs`). A model whose context keeps its
/// states another way drafts nothing.
const RESTORES_ITS_STATE_EXACTLY: &[KeptStates] = &[KeptStates::Copies, KeptStates::ReadAgain];

/// It works beside a model and is no model to load alone.
pub(crate) const BLOCK_DRAFTER: &str = "dflash";

/// The context by which the runtime is asked what kinds of layers a model
/// has, which do not depend on its length.
const PROBE_TOKENS: u32 = 512;
/// The probe asks for an earlier state, so that the runtime says whether
/// the model keeps any and how.
const PROBE_KEPT_STATES: u32 = 1;

/// What a header states under the same keys for every architecture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderFacts {
    pub architecture: String,
    /// The longest context the model was trained for.
    pub context_length: u32,
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_vocab: u32,
    /// Whether the vocabulary holds the marks of an infill format, so its
    /// contexts have a sequence for completions (specs/0172, FIM-30).
    pub holds_infill_marks: bool,
    /// Whether the file can score a text against another one.
    pub has_scoring_head: bool,
}

impl HeaderFacts {
    pub fn of(header: &GgufHeader) -> Result<Self, MemoryError> {
        let architecture = header
            .string("general.architecture")?
            .ok_or_else(|| MemoryError::MissingMetadata("general.architecture".to_string()))?
            .to_string();
        let required = |name: &str| -> Result<u32, MemoryError> {
            let key = format!("{architecture}.{name}");
            header.u32(&key)?.ok_or(MemoryError::MissingMetadata(key))
        };
        let n_vocab = match header.array_len("tokenizer.ggml.tokens")? {
            Some(tokens) => u32::try_from(tokens).map_err(|_| {
                MemoryError::InvalidArchitecture(format!("{tokens} tokens do not fit a u32"))
            })?,
            None => required("vocab_size")?,
        };
        Ok(Self {
            context_length: required("context_length")?,
            n_layer: required("block_count")?,
            n_embd: required("embedding_length")?,
            n_vocab,
            holds_infill_marks: holds_infill_marks(header),
            has_scoring_head: RankHead::of(header)?.is_reranker(),
            architecture,
        })
    }
}

/// A model whose weights go to one place, as its header and the runtime
/// describe it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelShape {
    pub facts: HeaderFacts,
    model: MeasuredModel,
    /// The weights as the header lists them, once each.
    tensors: TensorBytes,
    weights: WeightsMemory,
    probe: MeasuredContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TensorBytes {
    all: u64,
    largest: u64,
}

impl std::ops::Deref for ModelShape {
    type Target = HeaderFacts;

    fn deref(&self) -> &HeaderFacts {
        &self.facts
    }
}

impl ModelShape {
    /// Asks the runtime about the model with `header`, whose weights go to
    /// `place`.
    pub fn of(header: &GgufHeader, place: WeightsPlace) -> Result<Self, MemoryError> {
        let facts = HeaderFacts::of(header)?;
        if facts.architecture == BLOCK_DRAFTER {
            return Err(MemoryError::NotAModelOfItsOwn(facts.architecture));
        }
        // The runtime ends its process on some expert layouts it cannot hold
        // (specs/0126, MOE-4), and the reader knows them.
        anet_gguf::experts::expert_layout(header)?;
        let model = MeasuredModel {
            files: header.files.clone(),
            place,
        };
        // They stay with the shape as long as the model is loaded.
        let kept_header_bytes: u64 = header
            .files
            .iter()
            .map(|file| file.bytes().len() as u64)
            .sum();
        let layout = ContextLayout {
            rollback_tokens: PROBE_KEPT_STATES,
            ..ContextLayout::chat(PROBE_TOKENS, NonZeroU32::MIN, place.flash_attention())
        };
        let answer =
            measured(&model, None, &[ContextPair::alone(layout)]).map_err(|error| match error {
                MeasureError::Refused {
                    which: Which::Model,
                    reason,
                } => MemoryError::NotLoadable {
                    architecture: facts.architecture.clone(),
                    reason,
                },
                other => MemoryError::NotMeasured(other),
            })?;
        let mut tensors = TensorBytes { all: 0, largest: 0 };
        for tensor in &header.tensors {
            tensors.all = tensors
                .all
                .checked_add(tensor.bytes)
                .ok_or(MemoryError::SizeOverflow)?;
            tensors.largest = tensors.largest.max(tensor.bytes);
        }
        Ok(Self {
            facts,
            model,
            tensors,
            weights: WeightsMemory {
                beside_buffers: answer
                    .weights
                    .beside_buffers
                    .saturating_add(kept_header_bytes),
                ..answer.weights
            },
            probe: answer.contexts[0].target,
        })
    }

    pub fn place(&self) -> WeightsPlace {
        self.model.place
    }

    pub(crate) fn measured_model(&self) -> &MeasuredModel {
        &self.model
    }

    /// What the weights take where they go.
    pub fn weights(&self) -> WeightsMemory {
        self.weights
    }

    /// What a load on the processor holds of the weights.
    pub fn model_memory(&self) -> ModelMemory {
        ModelMemory {
            weights: self.tensors.all,
            in_buffers: self.weights.sides.host,
            repacked: self.weights.repacked,
            largest_tensor: self.tensors.largest,
            beside_buffers: self.weights.beside_buffers,
        }
    }

    /// What contexts made as `layouts` say take, asked for together.
    pub fn context_memories(
        &self,
        layouts: &[ContextLayout],
    ) -> Result<Vec<ContextMemory>, MemoryError> {
        let pairs: Vec<ContextPair> = layouts.iter().copied().map(ContextPair::alone).collect();
        let answer = measured(&self.model, None, &pairs)?;
        Ok(answer
            .contexts
            .iter()
            .map(|pair| ContextMemory::from(&pair.target))
            .collect())
    }

    /// Whether any of the last tokens a sequence read can be cut out of the
    /// model's memory again, as the runtime says of the memory it makes
    /// for the model (specs/0192, FAM-9). Where they cannot, a conversation
    /// goes on at its end only.
    pub fn cuts_tokens(&self) -> bool {
        self.probe.cuts_tokens
    }

    /// How a context of the model takes tokens back where they cannot be
    /// cut out.
    pub fn kept_states(&self) -> KeptStates {
        self.probe.kept_states
    }

    /// Whether a cut back through the earlier states a context of this
    /// model keeps leaves it as if the tokens had never been read.
    pub fn recurrent_rollback_is_exact(&self) -> bool {
        !self.cuts_tokens() && RESTORES_ITS_STATE_EXACTLY.contains(&self.kept_states())
    }

    /// The same model in a runtime that keeps no earlier states for it.
    #[cfg(test)]
    pub(crate) fn keeping_no_states(mut self) -> Self {
        self.probe.kept_states = KeptStates::None;
        self
    }

    /// Whether drafted tokens it read can be taken back.
    pub(crate) fn takes_drafts_back(&self) -> bool {
        self.cuts_tokens() || self.recurrent_rollback_is_exact()
    }

    /// The tokens whose state a context keeps to take back drafts of up to
    /// `draft_tokens`.
    pub(crate) fn rollback_tokens(&self, draft_tokens: u32) -> u32 {
        if self.recurrent_rollback_is_exact() {
            draft_tokens
        } else {
            0
        }
    }

    /// The sequences of a chat context in which `ordinary` requests may be
    /// computed at once: one more where completions have their own.
    pub fn context_sequences(&self, ordinary: NonZeroU32) -> NonZeroU32 {
        if self.holds_infill_marks {
            ordinary.saturating_add(1)
        } else {
            ordinary
        }
    }

    /// Whether the model holds any cache at all; an encoder does not.
    pub fn has_memory(&self) -> bool {
        self.probe.all_caches() > 0
    }

    pub fn has_recurrent_layers(&self) -> bool {
        self.probe.state.total() > 0
    }

    pub fn has_window_layers(&self) -> bool {
        self.window_tokens() > 0
    }

    /// The window of the layers that keep only its cells, and 0 where no
    /// layer does.
    pub fn window_tokens(&self) -> u32 {
        self.probe.window_tokens
    }

    pub(crate) fn cells(&self) -> CellStorage {
        self.probe.cells
    }

    /// How a context made as `layout` says stores its cells.
    pub(crate) fn cells_of(&self, layout: &ContextLayout) -> Result<CellStorage, MemoryError> {
        let answer = measured(&self.model, None, &[ContextPair::alone(*layout)])?;
        Ok(answer.contexts[0].target.cells)
    }
}

impl WeightsPlace {
    /// The same device with every weight on it.
    pub(crate) fn without_split(self) -> Self {
        match self {
            Self::Cpu { .. } => self,
            Self::Gpu { device_index, .. } => Self::Gpu {
                device_index,
                host_expert_layers: 0,
            },
        }
    }

    pub(crate) fn flash_attention(self) -> FlashAttention {
        match self {
            Self::Cpu { .. } => FlashAttention::On,
            Self::Gpu { .. } => FlashAttention::ChosenByRuntime,
        }
    }
}

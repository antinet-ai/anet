//! What is asked of a measurement and what it answers (specs/0191). Both
//! cross to the process that measures, so they hold no handle and no path.

use serde::{Deserialize, Serialize};

use anet_gguf::HeaderFile;

use crate::context_facts::KeptStates;
use crate::memory::ContextLayout;

/// Where a model's weights go.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightsPlace {
    Cpu {
        repack: bool,
    },
    Gpu {
        device_index: usize,
        /// The experts of the first layers that stay in host memory.
        host_expert_layers: u32,
    },
}

/// A model by the headers of its files, one per split part in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeasuredModel {
    pub files: Vec<HeaderFile>,
    pub place: WeightsPlace,
}

/// A context, and the one a drafter has beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContextPair {
    pub target: ContextLayout,
    /// Only where the question names a drafter.
    pub drafter: Option<ContextLayout>,
}

impl ContextPair {
    pub fn alone(target: ContextLayout) -> Self {
        Self {
            target,
            drafter: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Question {
    pub model: MeasuredModel,
    pub drafter: Option<MeasuredModel>,
    pub contexts: Vec<ContextPair>,
    /// The most threads a step is computed with.
    pub threads: u32,
}

/// Bytes by where they lie.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sides {
    pub host: u64,
    pub card: u64,
}

impl Sides {
    pub fn total(&self) -> u64 {
        self.host.saturating_add(self.card)
    }

    pub(super) fn add(&mut self, in_host_memory: bool, bytes: u64) {
        let side = if in_host_memory {
            &mut self.host
        } else {
            &mut self.card
        };
        *side = side.saturating_add(bytes);
    }
}

/// What the weights of a model take in the runtime's buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightsMemory {
    pub sides: Sides,
    /// The part of the host's side that the processor's kernels keep in an
    /// arrangement of their own.
    pub repacked: u64,
    /// What the runtime holds for the model beside its buffers: the
    /// vocabulary above all.
    pub beside_buffers: u64,
}

/// How the attention cells of a context are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellStorage {
    /// The context has no attention cells.
    None,
    /// Keys and values, rotated before they are stored or not.
    KeysAndValues { rotated: bool },
    /// Latent attention stores no values.
    KeysOnly,
    /// The caches differ, or are of a kind the runtime does not describe.
    Undescribed,
}

/// What one context takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasuredContext {
    /// Everything kept for the sequences but the recurrent states.
    pub cache: Sides,
    /// The recurrent states, those kept to take tokens back included.
    pub state: Sides,
    /// The largest of the graphs the context plans.
    pub compute: Sides,
    /// In host memory, for the rows a step may ask for.
    pub output: u64,
    /// What the processor's back ends keep to compute in.
    pub work: u64,
    /// What the runtime holds for the context beside these: its plan of the
    /// graphs above all.
    pub beside_buffers: u64,
    /// The window of the layers that keep only its cells, and 0 where no
    /// layer does.
    pub window_tokens: u32,
    pub cells: CellStorage,
    pub flash_attention: bool,
    /// Whether any of the last tokens a sequence read can be cut out of
    /// the context's memory again (specs/0192, FAM-9).
    pub cuts_tokens: bool,
    /// How tokens are taken back where they cannot be cut out.
    pub kept_states: KeptStates,
}

impl MeasuredContext {
    /// Every cache, recurrent states included.
    pub fn all_caches(&self) -> u64 {
        self.cache.total().saturating_add(self.state.total())
    }

    pub fn total(&self) -> u64 {
        [self.cache, self.state, self.compute]
            .iter()
            .map(Sides::total)
            .fold(self.in_host_beside_the_sides(), u64::saturating_add)
    }

    fn in_host_beside_the_sides(&self) -> u64 {
        self.output
            .saturating_add(self.work)
            .saturating_add(self.beside_buffers)
    }

    /// What lies in the memory of a card.
    pub fn on_card(&self) -> u64 {
        self.cache
            .card
            .saturating_add(self.state.card)
            .saturating_add(self.compute.card)
    }
}

/// A context and the drafter's beside it. The two compute in the same
/// buffers, which the target's figure holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasuredPair {
    pub target: MeasuredContext,
    pub drafter: Option<MeasuredContext>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Measurement {
    pub weights: WeightsMemory,
    pub drafter_weights: Option<WeightsMemory>,
    /// One for each pair asked for, in order.
    pub contexts: Vec<MeasuredPair>,
}

/// Why there is no measurement.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum MeasureError {
    #[error("the runtime refused the {which}: {reason}")]
    Refused { which: Which, reason: String },
    #[error("no context was asked for")]
    NoContext,
    #[error("a drafter's context was asked for without a drafter")]
    NoDrafter,
    #[error("the engine's memory has no room to measure it now: {reason}")]
    NoRoom { needed_bytes: u64, reason: String },
    /// Only for a caller that asked for what is known.
    #[error("it is not measured yet")]
    NotYet,
    #[error("the measuring process could not be used: {0}")]
    Process(String),
    #[error("the measuring process ended without an answer: {0}")]
    Ended(String),
    #[error("the measurement took longer than {0} seconds")]
    TookTooLong(u64),
    #[error("the measurement held more than {0} bytes")]
    HeldTooMuch(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Which {
    Model,
    Context,
    Drafter,
    DrafterContext,
}

impl std::fmt::Display for Which {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Model => "model",
            Self::Context => "model's context",
            Self::Drafter => "drafter",
            Self::DrafterContext => "drafter's context",
        })
    }
}

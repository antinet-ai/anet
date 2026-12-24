//! What a load reserves of the engine's budget, from the same figures for
//! the load itself and for a listing that opens no model (specs/0028,
//! WRK-4; specs/0173, KVC-9).

use super::{plan_serving_context, ContextUse, ModelKind, ModelMemory, ModelShape, ServingContext};
use crate::errors::MemoryError;
use crate::llm::FlashAttention;
use crate::shared_steps::recurrent_snapshot_bytes;

/// Reserved for the projector's encoder buffers beside its weights, until
/// the specs/0026 records set a per-family figure.
const PROJECTOR_ENCODER_ALLOWANCE: u64 = 256 << 20;

/// A projector's weights twice, its file and the CPU plan, with its encoder
/// buffers (specs/0022, MEM-6; specs/0026, VIS-1).
pub fn projector_reservation(tensor_bytes: u64) -> u64 {
    tensor_bytes
        .saturating_mul(2)
        .saturating_add(PROJECTOR_ENCODER_ALLOWANCE)
}

/// How a CPU load reads a model's weight files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFiles {
    InPlace,
    /// From sealed copies in memory, `bytes` together.
    SealedCopies {
        bytes: u64,
    },
    /// Through a stream that verifies each chunk and holds `stream_bytes`
    /// (specs/0137, CVL-4).
    VerifiedChunks {
        stream_bytes: u64,
    },
}

/// What the weights of a CPU load hold of the budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuWeights {
    /// Whether the runtime maps the files; otherwise it reads them into its
    /// own buffers and they can be let go after the load.
    pub use_mmap: bool,
    pub loading_bytes: u64,
    pub held_bytes: u64,
}

impl CpuWeights {
    pub fn of(estimate: &ModelMemory, files: WeightFiles) -> Self {
        let held_bytes = estimate.kept_reservation();
        let beside_reading = match files {
            // Read once into the runtime's buffers, never mapped, and
            // nothing of the files stays but one chunk and the digest list
            // while they load.
            WeightFiles::VerifiedChunks { stream_bytes } => stream_bytes,
            WeightFiles::SealedCopies { bytes } if estimate.repack > 0 => bytes,
            WeightFiles::InPlace if estimate.repack > 0 => 0,
            WeightFiles::SealedCopies { .. } | WeightFiles::InPlace => {
                return Self {
                    use_mmap: true,
                    loading_bytes: held_bytes,
                    held_bytes,
                };
            }
        };
        Self {
            use_mmap: false,
            loading_bytes: held_bytes
                .saturating_add(estimate.largest_repacked)
                .saturating_add(beside_reading),
            held_bytes,
        }
    }
}

/// What loading the files and opening one context will reserve from the
/// budget at most, read from the headers alone, so a process that does not
/// load the model can hold the same bytes (specs/0028, WRK-4). An embedding
/// context is capped by the model's own context, so it may reserve less.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadReservation {
    pub model_bytes: u64,
    /// What stays of `model_bytes` once the files are let go.
    pub kept_model_bytes: u64,
    pub context_bytes: u64,
    /// The key-value state of one whole context.
    pub state_bytes: u64,
    /// What the context keeps for each token a draft may take back.
    pub rollback_token_bytes: u64,
}

impl LoadReservation {
    pub fn of(
        shape: &ModelShape,
        model_bytes: u64,
        kept_model_bytes: u64,
        serving: ServingContext,
        flash_attention: FlashAttention,
    ) -> Result<Self, MemoryError> {
        let rollback_token_bytes = match serving.context_use {
            ContextUse::Chat { sequences, .. } if shape.recurrent_rollback_is_exact() => {
                recurrent_snapshot_bytes(shape, shape.context_sequences(sequences).get(), 1)
            }
            _ => 0,
        };
        let context = plan_serving_context(shape, serving, flash_attention)?;
        Ok(Self {
            model_bytes,
            kept_model_bytes,
            context_bytes: context.memory.reservation(),
            state_bytes: context.memory.kv,
            rollback_token_bytes,
        })
    }

    /// With a context whose drafts take back up to `draft_tokens` tokens
    /// (specs/0146, BDS-1).
    pub fn with_drafts(mut self, draft_tokens: u32) -> Self {
        let kept = self
            .rollback_token_bytes
            .saturating_mul(u64::from(draft_tokens));
        self.context_bytes = self.context_bytes.saturating_add(kept);
        self
    }

    pub fn total(&self) -> u64 {
        self.model_bytes.saturating_add(self.context_bytes)
    }

    /// What the loaded model and its context keep.
    pub fn kept(&self) -> u64 {
        self.kept_model_bytes.saturating_add(self.context_bytes)
    }

    /// The most a load holds at once when it lets the files go before it
    /// opens the context, with `beside_context` bytes reserved after it.
    pub fn peak(&self, beside_context: u64) -> u64 {
        self.kept()
            .saturating_add(beside_context)
            .max(self.model_bytes)
    }
}

/// A model on the CPU as its header and the way its files are read describe
/// it: what the listing, the check of a pulled model and the load decide
/// the precision of its cache from.
#[derive(Clone, Debug)]
pub struct CpuLoad {
    pub shape: ModelShape,
    pub has_experts: bool,
    pub has_drafter: bool,
    pub weights: CpuWeights,
    /// What the projector's tensors take, where the bundle has one.
    pub projector_tensor_bytes: Option<u64>,
}

impl CpuLoad {
    pub fn kind(&self) -> ModelKind {
        ModelKind::of(&self.shape, self.has_experts)
    }

    pub fn reservation(&self, serving: ServingContext) -> Result<LoadReservation, MemoryError> {
        let projector = self.projector_tensor_bytes.map_or(0, projector_reservation);
        LoadReservation::of(
            &self.shape,
            self.weights.loading_bytes.saturating_add(projector),
            self.weights.held_bytes.saturating_add(projector),
            serving,
            FlashAttention::On,
        )
    }
}

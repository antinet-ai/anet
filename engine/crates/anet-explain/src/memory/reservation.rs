//! What a load reserves of the engine's budget, from the same figures for
//! the load itself and for a listing that opens no model (specs/0028,
//! WRK-4; specs/0173, KVC-9).

use super::{
    plan_serving_contexts, ModelKind, ModelMemory, ModelShape, PlannedContext, ServingContext,
};
use crate::errors::{MemoryError, ProjectorError};
use crate::measure::{projector_beside, ProjectorMemory, ProjectorProblem};
use crate::memory::with_margin;
use crate::projector_header::ProjectorHeader;
use anet_gguf::{GgufHeader, HeaderFile};

/// Reserved for the projector's encoder buffers beside its weights, until
/// the specs/0026 records set a per-family figure.
const PROJECTOR_ENCODER_ALLOWANCE: u64 = 256 << 20;

/// A projector's weights twice, its file and the CPU plan, with its encoder
/// buffers (specs/0022, MEM-6; specs/0026, VIS-1).
pub fn projector_formula(tensor_bytes: u64) -> u64 {
    tensor_bytes
        .saturating_mul(2)
        .saturating_add(PROJECTOR_ENCODER_ALLOWANCE)
}

/// What a projector reserves: the formula, or what the runtime says it
/// takes where that is more (specs/0205, PJM-1).
fn at_least_measured(tensor_bytes: u64, measured: &ProjectorMemory) -> u64 {
    projector_formula(tensor_bytes).max(with_margin(measured.total()))
}

/// What the projector reserves beside the model, both by their headers, or
/// why this release cannot open it there (specs/0203, PRJ-1).
pub fn projector_reservation(
    model: &GgufHeader,
    projector: &GgufHeader,
) -> Result<u64, ProjectorError> {
    // The list of names first, which starts no process (PRJ-11).
    let named = ProjectorHeader::of(projector)?;
    let [file]: &[HeaderFile; 1] = projector
        .files
        .as_slice()
        .try_into()
        .map_err(|_| ProjectorError::NotOneFile)?;
    let measured = projector_beside(&model.files, file).map_err(|problem| match problem {
        ProjectorProblem::DoesNotOpen(reason) => ProjectorError::DoesNotOpen {
            projector_type: named.projector_type.clone(),
            reason,
        },
        ProjectorProblem::NotJudged(error) => ProjectorError::NotJudged(error),
    })?;
    Ok(at_least_measured(named.tensor_bytes, &measured))
}

/// The same for a listing. A stored projector that does not open is listed
/// by the formula: its load is refused, and whoever removes the model needs
/// to see it (specs/0205, PJM-3).
pub fn stored_projector_reservation(
    model: &GgufHeader,
    projector: &GgufHeader,
) -> Result<u64, MemoryError> {
    match projector_reservation(model, projector) {
        Ok(bytes) => Ok(bytes),
        Err(ProjectorError::NotJudged(error)) => Err(MemoryError::NotMeasured(error)),
        Err(_) => Ok(projector_formula(
            projector
                .tensors
                .iter()
                .fold(0, |total, tensor| total.saturating_add(tensor.bytes)),
        )),
    }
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
            WeightFiles::SealedCopies { bytes } if estimate.reads_the_files() => bytes,
            WeightFiles::InPlace if estimate.reads_the_files() => 0,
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
                .saturating_add(estimate.largest_tensor)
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
}

impl LoadReservation {
    pub fn of(model_bytes: u64, kept_model_bytes: u64, context: &PlannedContext) -> Self {
        Self {
            model_bytes,
            kept_model_bytes,
            context_bytes: context.memory.reservation(),
            state_bytes: context.memory.kv,
        }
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
    pub weights: CpuWeights,
    /// What the projector reserves, where the bundle has one.
    pub projector_bytes: Option<u64>,
}

impl CpuLoad {
    pub fn kind(&self) -> ModelKind {
        ModelKind::of(&self.shape, self.has_experts)
    }

    pub fn reservation(&self, serving: ServingContext) -> Result<LoadReservation, MemoryError> {
        let reservations = self.reservations(&[serving])?;
        Ok(reservations[0])
    }

    /// The same for several contexts, measured together.
    pub fn reservations(
        &self,
        servings: &[ServingContext],
    ) -> Result<Vec<LoadReservation>, MemoryError> {
        let projector = self.projector_bytes.unwrap_or(0);
        let loading_bytes = self.weights.loading_bytes.saturating_add(projector);
        let held_bytes = self.weights.held_bytes.saturating_add(projector);
        Ok(plan_serving_contexts(&self.shape, servings)?
            .iter()
            .map(|context| LoadReservation::of(loading_bytes, held_bytes, context))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    /// specs/0205, PJM-1, with the two published projectors that take more
    /// than the formula says, and one that takes less.
    #[test]
    fn a_projector_reserves_what_the_runtime_says_where_the_formula_is_less() {
        for (tensors, compute, is_more) in [(774, 1_227, true), (198, 553, true), (629, 248, false)]
        {
            let measured = ProjectorMemory {
                weights: tensors * MIB,
                compute: compute * MIB,
                output: 0,
            };
            let reserved = at_least_measured(tensors * MIB, &measured);
            assert!(reserved >= measured.total());
            assert_eq!(reserved > projector_formula(tensors * MIB), is_more);
        }
    }
}

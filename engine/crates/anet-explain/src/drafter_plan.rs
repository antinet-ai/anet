//! What a model's drafter takes of the memory, planned from the headers
//! before anything is loaded, and why one is left out (specs/0174, DRM-23
//! to DRM-25, DRM-27 and DRM-39).

use std::num::NonZeroU32;

use anet_gguf::GgufHeader;
use anet_trust::VerifiedDrafter;

use crate::drafter_fit::{drafter_kind, kind_of_file, DrafterKind};
use crate::engine_loop::EngineSettings;
use crate::errors::{BudgetError, InitWorkerError, LoadModelError, MemoryError};
use crate::llm::{self, FlashAttention, Placement, PlannedDevice};
use crate::memory::{
    self, CachePrecision, ContextLayout, ContextMemory, ModelShape, RepackCpu, WeightFiles,
    WindowCells,
};
use crate::shared_steps::recurrent_snapshot_bytes;

/// The runtime gives a context a multiple of this many cells.
pub(crate) const CONTEXT_CELLS_STEP: u32 = 256;

/// Small, so an ordinary drafter's buffers stay small beside the target's.
const ORDINARY_MICRO_BATCH: u32 = 128;

/// Why a drafter in the bundle was not loaded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DrafterLeftOut {
    #[error("the site drafts no tokens")]
    DraftingIsOff,
    #[error("the model's cache is in eight-bit cells")]
    EightBitCells,
    #[error("models run in worker processes")]
    WorkerProcesses,
    /// DRM-4
    #[error("the model cannot take back a refused draft")]
    DraftsCannotBeTakenBack,
    #[error("it needs {needed_bytes} bytes and {free_bytes} are free beside the model")]
    NoRoom { needed_bytes: u64, free_bytes: u64 },
    #[error("it could not be started: {0}")]
    NotStarted(String),
}

impl DrafterLeftOut {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DraftingIsOff => "drafting_is_off",
            Self::EightBitCells => "eight_bit_cells",
            Self::WorkerProcesses => "worker_processes",
            Self::DraftsCannotBeTakenBack => "drafts_cannot_be_taken_back",
            Self::NoRoom { .. } => "no_room",
            Self::NotStarted(_) => "not_started",
        }
    }

    fn for_budget(refusal: &BudgetError) -> Self {
        match refusal {
            BudgetError::MemoryExceeded {
                requested,
                reserved,
                limit,
                ..
            } => Self::NoRoom {
                needed_bytes: *requested,
                free_bytes: limit.saturating_sub(*reserved),
            },
            other => Self::NotStarted(other.to_string()),
        }
    }
}

impl From<InitWorkerError> for DrafterLeftOut {
    fn from(error: InitWorkerError) -> Self {
        match error {
            InitWorkerError::Budget(refusal) | InitWorkerError::FlashAttentionOff(refusal) => {
                Self::for_budget(&refusal)
            }
            InitWorkerError::Memory(refusal) => refusal.into(),
            other => Self::NotStarted(other.to_string()),
        }
    }
}

impl From<LoadModelError> for DrafterLeftOut {
    fn from(error: LoadModelError) -> Self {
        match error {
            LoadModelError::Budget(refusal) => Self::for_budget(&refusal),
            other => Self::NotStarted(other.to_string()),
        }
    }
}

impl From<MemoryError> for DrafterLeftOut {
    fn from(error: MemoryError) -> Self {
        match error {
            MemoryError::InsufficientMemory {
                required_bytes,
                available_bytes,
                ..
            } => Self::NoRoom {
                needed_bytes: required_bytes,
                free_bytes: available_bytes,
            },
            other => Self::NotStarted(other.to_string()),
        }
    }
}

/// What a drafter depends on of the model it drafts for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DraftedModel {
    pub sequences: NonZeroU32,
    pub takes_drafts_back: bool,
    /// What the model keeps for each token of a draft it may take back.
    pub snapshot_token_bytes: u64,
    pub cache_precision: CachePrecision,
}

impl DraftedModel {
    /// A model served with `sequences` ordinary sequences.
    pub fn of(shape: &ModelShape, sequences: NonZeroU32, cache_precision: CachePrecision) -> Self {
        let sequences = shape.context_sequences(sequences);
        let snapshot_token_bytes = if shape.recurrent_rollback_is_exact() {
            recurrent_snapshot_bytes(shape, sequences.get(), 1)
        } else {
            0
        };
        Self {
            sequences,
            takes_drafts_back: shape.takes_drafts_back(),
            snapshot_token_bytes,
            cache_precision,
        }
    }
}

/// The target's context and what the site wants of a drafter beside it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DrafterSetting {
    pub(crate) target: DraftedModel,
    pub(crate) target_cells: u32,
    /// The most tokens drafted ahead; 0 where the site drafts none.
    pub(crate) longest_draft: u32,
    pub(crate) placement: Placement,
}

impl DrafterSetting {
    pub(crate) fn of(target: &ModelShape, settings: &EngineSettings, placement: Placement) -> Self {
        let precision = settings.cache.precision;
        Self {
            target: DraftedModel::of(target, settings.sequence_count, precision),
            target_cells: settings.context_cells,
            longest_draft: settings.max_draft_tokens,
            placement,
        }
    }

    /// Why no drafter of any size is loaded, if there is a reason (DRM-4,
    /// DRM-27 and DRM-39).
    pub(crate) fn rules_out_a_drafter(&self) -> Option<DrafterLeftOut> {
        if self.longest_draft == 0 {
            Some(DrafterLeftOut::DraftingIsOff)
        } else if self.target.cache_precision == CachePrecision::EightBit {
            Some(DrafterLeftOut::EightBitCells)
        } else if !self.target.takes_drafts_back {
            Some(DrafterLeftOut::DraftsCannotBeTakenBack)
        } else {
            None
        }
    }

    /// The layout of the drafter's context. Its window layers keep every
    /// cell, so refused drafts can be cut without losing any that is still
    /// attended to. The drafts lie behind what the target holds, so a full
    /// target still leaves room for them. The runtime rounds the cells of
    /// both contexts up, and what it takes has to be reserved.
    pub(crate) fn layout(&self, kind: &DrafterKind) -> Result<ContextLayout, InitWorkerError> {
        let out_of_range =
            || InitWorkerError::Drafter("its context would be out of range".to_string());
        let longest_draft = match kind {
            DrafterKind::Block(blocks) => blocks.block_size,
            DrafterKind::Ordinary(_) => self.longest_draft,
        };
        let drafts = longest_draft
            .checked_mul(self.target.sequences.get())
            .ok_or_else(out_of_range)?;
        let cells = self
            .target_cells
            .checked_next_multiple_of(CONTEXT_CELLS_STEP)
            .and_then(|cells| cells.checked_add(drafts))
            .and_then(|cells| cells.checked_next_multiple_of(CONTEXT_CELLS_STEP))
            .ok_or_else(out_of_range)?;
        let micro_batch = match kind {
            DrafterKind::Block(_) => memory::runtime_ubatch(self.target_cells).max(drafts),
            DrafterKind::Ordinary(_) => ORDINARY_MICRO_BATCH,
        };
        Ok(ContextLayout {
            micro_batch,
            window_cells: WindowCells::WholeContext,
            ..ContextLayout::chat(
                cells,
                self.target.sequences,
                FlashAttention::for_placement(self.placement),
            )
        })
    }
}

/// Where a drafter runs, which is where its target runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DrafterDevice {
    Cpu { repack: bool },
    Gpu { device_index: usize },
}

impl From<PlannedDevice> for DrafterDevice {
    fn from(device: PlannedDevice) -> Self {
        match device {
            PlannedDevice::Cpu { repack } => Self::Cpu { repack },
            PlannedDevice::Gpu { device_index, .. } => Self::Gpu { device_index },
        }
    }
}

impl DrafterDevice {
    pub(crate) fn placement(self) -> Placement {
        match self {
            Self::Cpu { .. } => Placement::Cpu,
            Self::Gpu { device_index } => Placement::Gpu { device_index },
        }
    }
}

/// The machine a drafter's weights are planned for.
#[derive(Debug, Clone, Copy)]
pub enum WeightsOn<'cpu> {
    Cpu { cpu: &'cpu RepackCpu, repack: bool },
    Gpu { shares_host_memory: bool },
}

/// What the weights of a drafter take.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DrafterWeights {
    /// While its file is read.
    pub(crate) loading_bytes: u64,
    /// Once its file is let go.
    pub(crate) held_bytes: u64,
    /// The tensors themselves, which a GPU holds.
    tensor_bytes: u64,
}

impl DrafterWeights {
    /// An ordinary drafter is a whole model and is planned as the target
    /// is. A block drafter works with the target's own token tables and
    /// holds no more than its file. Both are read into memory and never
    /// mapped, so the file, where it is a copy in memory, or what checks it
    /// is held beside the weights only while they load.
    fn of(
        kind: &DrafterKind,
        header: &GgufHeader,
        file_bytes: u64,
        reading: WeightFiles,
        weights_on: WeightsOn<'_>,
    ) -> Result<Self, MemoryError> {
        let beside_the_weights = match reading {
            WeightFiles::VerifiedChunks { stream_bytes } => stream_bytes,
            WeightFiles::SealedCopies { bytes } => bytes,
            WeightFiles::InPlace => 0,
        };
        let largest_tensor = header.tensors.iter().map(|tensor| tensor.bytes).max();
        let (held_bytes, largest_being_repacked) = match (kind, weights_on) {
            (DrafterKind::Block(_), WeightsOn::Cpu { repack, .. }) => {
                let largest = if repack {
                    largest_tensor.unwrap_or(0)
                } else {
                    0
                };
                (file_bytes, largest)
            }
            (DrafterKind::Ordinary(_), WeightsOn::Cpu { cpu, repack }) => {
                let estimate = memory::model_memory(header, cpu, repack)?;
                (estimate.kept_reservation(), estimate.largest_repacked)
            }
            (_, WeightsOn::Gpu { shares_host_memory }) => {
                let bytes = memory::gpu_model_reservation(file_bytes, shares_host_memory);
                (bytes, 0)
            }
        };
        Ok(Self {
            loading_bytes: held_bytes
                .saturating_add(largest_being_repacked)
                .saturating_add(beside_the_weights),
            held_bytes,
            tensor_bytes: header
                .tensors
                .iter()
                .fold(0, |total, tensor| total.saturating_add(tensor.bytes)),
        })
    }
}

/// A drafter as its header describes it beside its target's.
#[derive(Debug)]
pub(crate) struct DrafterPlan {
    pub(crate) kind: DrafterKind,
    pub(crate) weights: DrafterWeights,
    pub(crate) device: DrafterDevice,
}

impl DrafterPlan {
    /// Refuses a file that cannot draft for the model with the header
    /// `target` (DRM-10 to DRM-12, DRM-32).
    pub(crate) fn of(
        target: &GgufHeader,
        file: &VerifiedDrafter,
        device: DrafterDevice,
    ) -> Result<Self, LoadModelError> {
        let header = llm::read_drafter_header(file)?;
        let kind = drafter_kind(target, &header)?;
        let reading = match llm::verified_chunk_stream_bytes_of(file) {
            Some(stream_bytes) => WeightFiles::VerifiedChunks { stream_bytes },
            None if file.is_sealed_in_memory() => WeightFiles::SealedCopies {
                bytes: file.bytes(),
            },
            None => WeightFiles::InPlace,
        };
        let cpu = RepackCpu::of_build();
        let weights_on = match device {
            DrafterDevice::Cpu { repack } => WeightsOn::Cpu { cpu: &cpu, repack },
            DrafterDevice::Gpu { .. } => WeightsOn::Gpu {
                shares_host_memory: memory::gpu_card()?.facts.shares_host_memory,
            },
        };
        let weights = DrafterWeights::of(&kind, &header, file.bytes(), reading, weights_on)?;
        Ok(Self {
            kind,
            weights,
            device,
        })
    }

    /// The most the drafter reserves of the budget beside its target, or why
    /// none is loaded there.
    pub(crate) fn needed_bytes(&self, setting: &DrafterSetting) -> Result<u64, DrafterLeftOut> {
        needed_bytes(&self.kind, &self.weights, setting)
    }

    /// Whether the drafter fits beside its target, whose context and prefix
    /// store reserve `not_yet_reserved` bytes of the `free_bytes` the budget
    /// has left.
    pub(crate) fn check_room(
        &self,
        setting: &DrafterSetting,
        free_bytes: u64,
        not_yet_reserved: u64,
    ) -> Result<(), DrafterLeftOut> {
        room_for(
            self.needed_bytes(setting)?,
            free_bytes.saturating_sub(not_yet_reserved),
        )
    }

    /// Whether the card the target already lies on has room for the
    /// drafter's weights, cache and buffers.
    pub(crate) fn check_card(&self, setting: &DrafterSetting) -> Result<(), DrafterLeftOut> {
        let placement = self.device.placement();
        if placement == Placement::Cpu {
            return Ok(());
        }
        let context_bytes = context_memory(&self.kind, setting)?.reservation();
        room_for(
            self.weights.tensor_bytes.saturating_add(context_bytes),
            memory::free_on(placement)?,
        )
    }
}

fn context_memory(
    kind: &DrafterKind,
    setting: &DrafterSetting,
) -> Result<ContextMemory, DrafterLeftOut> {
    Ok(memory::context_memory(
        kind.shape(),
        &setting.layout(kind)?,
    )?)
}

fn needed_bytes(
    kind: &DrafterKind,
    weights: &DrafterWeights,
    setting: &DrafterSetting,
) -> Result<u64, DrafterLeftOut> {
    if let Some(reason) = setting.rules_out_a_drafter() {
        return Err(reason);
    }
    let held = weights
        .held_bytes
        .saturating_add(context_memory(kind, setting)?.reservation())
        .saturating_add(further_snapshot_bytes(kind, setting));
    Ok(held.max(weights.loading_bytes))
}

/// What a recurrent target keeps to take back a whole block, beyond what it
/// keeps for the site's own drafts.
fn further_snapshot_bytes(kind: &DrafterKind, setting: &DrafterSetting) -> u64 {
    let further_tokens = kind
        .block_size()
        .unwrap_or(0)
        .saturating_sub(setting.longest_draft);
    setting
        .target
        .snapshot_token_bytes
        .saturating_mul(u64::from(further_tokens))
}

/// Where a drafter that has not been fetched yet would be loaded (DRM-20,
/// DRM-22 and DRM-24).
#[derive(Debug, Clone, Copy)]
pub struct DrafterPlace<'cpu> {
    pub target: DraftedModel,
    pub context_tokens: u32,
    /// The most tokens drafted ahead; 0 where the site drafts none.
    pub longest_draft: u32,
    pub weights_on: WeightsOn<'cpu>,
    /// What the target with its prefix store leaves of the budget.
    pub free_bytes: u64,
}

impl DrafterPlace<'_> {
    fn setting(&self) -> DrafterSetting {
        DrafterSetting {
            target: self.target,
            target_cells: self.context_tokens,
            longest_draft: self.longest_draft,
            placement: match self.weights_on {
                WeightsOn::Cpu { .. } => Placement::Cpu,
                // Which card it is changes none of the figures.
                WeightsOn::Gpu { .. } => Placement::Gpu { device_index: 0 },
            },
        }
    }

    /// Why no drafter would be loaded, whichever it is.
    pub fn rules_out_a_drafter(&self) -> Option<DrafterLeftOut> {
        self.setting().rules_out_a_drafter()
    }

    /// Whether the drafter with `header`, whose file has `file_bytes` and is
    /// read as `reading` says, would be loaded. Whether it knows the
    /// target's tokens is for the import to find out.
    pub fn check(
        &self,
        header: &GgufHeader,
        file_bytes: u64,
        reading: WeightFiles,
    ) -> Result<(), DrafterLeftOut> {
        let kind = kind_of_file(header)
            .map_err(|mismatch| DrafterLeftOut::NotStarted(mismatch.to_string()))?;
        let weights = DrafterWeights::of(&kind, header, file_bytes, reading, self.weights_on)?;
        let needed_bytes = needed_bytes(&kind, &weights, &self.setting())?;
        room_for(needed_bytes, self.free_bytes)
    }
}

fn room_for(needed_bytes: u64, free_bytes: u64) -> Result<(), DrafterLeftOut> {
    if needed_bytes > free_bytes {
        return Err(DrafterLeftOut::NoRoom {
            needed_bytes,
            free_bytes,
        });
    }
    Ok(())
}

/// A drafter's verified file and what its header says.
#[derive(Debug)]
pub(crate) struct PlannedDrafter {
    pub(crate) file: VerifiedDrafter,
    pub(crate) plan: DrafterPlan,
}

#[cfg(test)]
#[path = "drafter_plan_tests.rs"]
mod tests;

//! What a model's drafter takes of the memory, planned from the headers
//! before anything is loaded, and why one is left out (specs/0174, DRM-23
//! to DRM-25, DRM-27 and DRM-39).

use std::num::NonZeroU32;

use anet_gguf::GgufHeader;
use anet_trust::VerifiedDrafter;

use crate::drafter_fit::{drafter_kind, DrafterKind};
use crate::engine_loop::EngineSettings;
use crate::errors::{BudgetError, InitWorkerError, LoadModelError, MemoryError};
use crate::llm::{self, ComputeDevice, FlashAttention, ModelFiles, Placement, PlannedDevice};
use crate::memory::{self, CachePrecision, ContextLayout, ContextMemory, ModelShape, WindowCells};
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
        Self::NotStarted(error.to_string())
    }
}

/// The target's context and what the site wants of a drafter beside it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DrafterSetting {
    pub(crate) target_cells: u32,
    pub(crate) target_micro_batch: u32,
    pub(crate) target_precision: CachePrecision,
    pub(crate) sequences: NonZeroU32,
    /// The most tokens drafted ahead; 0 where the site drafts none.
    pub(crate) longest_draft: u32,
    pub(crate) placement: Placement,
}

impl DrafterSetting {
    pub(crate) fn of(target: &ModelShape, settings: &EngineSettings, placement: Placement) -> Self {
        Self {
            target_cells: settings.context_cells,
            target_micro_batch: memory::runtime_ubatch(settings.context_cells),
            target_precision: settings.cache.precision,
            sequences: target.context_sequences(settings.sequence_count),
            longest_draft: settings.max_draft_tokens,
            placement,
        }
    }

    /// Why no drafter of any size is loaded, if there is a reason (DRM-27
    /// and DRM-39).
    pub(crate) fn rules_out_a_drafter(&self) -> Option<DrafterLeftOut> {
        if self.longest_draft == 0 {
            Some(DrafterLeftOut::DraftingIsOff)
        } else if self.target_precision == CachePrecision::EightBit {
            Some(DrafterLeftOut::EightBitCells)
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
            .checked_mul(self.sequences.get())
            .ok_or_else(out_of_range)?;
        let cells = self
            .target_cells
            .checked_next_multiple_of(CONTEXT_CELLS_STEP)
            .and_then(|cells| cells.checked_add(drafts))
            .and_then(|cells| cells.checked_next_multiple_of(CONTEXT_CELLS_STEP))
            .ok_or_else(out_of_range)?;
        let micro_batch = match kind {
            DrafterKind::Block(_) => self.target_micro_batch.max(drafts),
            DrafterKind::Ordinary(_) => ORDINARY_MICRO_BATCH,
        };
        Ok(ContextLayout {
            micro_batch,
            window_cells: WindowCells::WholeContext,
            ..ContextLayout::chat(
                cells,
                self.sequences,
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
    pub(crate) fn of(device: ComputeDevice) -> Result<Self, MemoryError> {
        Ok(match device {
            ComputeDevice::Cpu { repack } => Self::Cpu { repack },
            ComputeDevice::Gpu { .. } => Self::Gpu {
                device_index: memory::gpu_card()?.device_index,
            },
        })
    }

    pub(crate) fn placement(self) -> Placement {
        match self {
            Self::Cpu { .. } => Placement::Cpu,
            Self::Gpu { device_index } => Placement::Gpu { device_index },
        }
    }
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
        file: &VerifiedDrafter,
        device: DrafterDevice,
    ) -> Result<Self, LoadModelError> {
        let beside_the_weights = match llm::verified_chunk_stream_bytes_of(file) {
            Some(stream_bytes) => stream_bytes,
            None if file.is_sealed_in_memory() => file.bytes(),
            None => 0,
        };
        let largest_tensor = header.tensors.iter().map(|tensor| tensor.bytes).max();
        let (held_bytes, largest_being_repacked) = match (kind, device) {
            (DrafterKind::Block(_), DrafterDevice::Cpu { repack }) => {
                let largest = if repack {
                    largest_tensor.unwrap_or(0)
                } else {
                    0
                };
                (file.bytes(), largest)
            }
            (DrafterKind::Ordinary(_), DrafterDevice::Cpu { repack }) => {
                let cpu = memory::RepackCpu::of_build();
                let estimate = memory::model_memory(header, &cpu, repack)?;
                (estimate.kept_reservation(), estimate.largest_repacked)
            }
            (_, DrafterDevice::Gpu { .. }) => {
                let card = memory::gpu_card()?.facts;
                let bytes = memory::gpu_model_reservation(file.bytes(), card.shares_host_memory);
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
        let weights = DrafterWeights::of(&kind, &header, file, device)?;
        Ok(Self {
            kind,
            weights,
            device,
        })
    }

    fn context_memory(&self, setting: &DrafterSetting) -> Result<ContextMemory, DrafterLeftOut> {
        let layout = setting.layout(&self.kind)?;
        Ok(memory::context_memory(self.kind.shape(), &layout)?)
    }

    /// The most the drafter reserves of the budget beside a target of the
    /// shape `target`, or why none is loaded there.
    pub(crate) fn needed_bytes(
        &self,
        target: &ModelShape,
        setting: &DrafterSetting,
    ) -> Result<u64, DrafterLeftOut> {
        if let Some(reason) = setting.rules_out_a_drafter() {
            return Err(reason);
        }
        let held = self
            .weights
            .held_bytes
            .saturating_add(self.context_memory(setting)?.reservation())
            .saturating_add(self.further_snapshot_bytes(target, setting));
        Ok(held.max(self.weights.loading_bytes))
    }

    /// What a recurrent target keeps to take back a whole block, beyond
    /// what it keeps for the site's own drafts.
    fn further_snapshot_bytes(&self, target: &ModelShape, setting: &DrafterSetting) -> u64 {
        if !target.recurrent_rollback_is_exact() {
            return 0;
        }
        let block_size = self.kind.block_size().unwrap_or(0);
        recurrent_snapshot_bytes(
            target,
            setting.sequences.get(),
            block_size.saturating_sub(setting.longest_draft),
        )
    }

    /// Whether the drafter fits beside `target`, whose context and prefix
    /// store reserve `not_yet_reserved` bytes of the `free_bytes` the budget
    /// has left.
    pub(crate) fn check_room(
        &self,
        target: &ModelShape,
        setting: &DrafterSetting,
        free_bytes: u64,
        not_yet_reserved: u64,
    ) -> Result<(), DrafterLeftOut> {
        let needed_bytes = self.needed_bytes(target, setting)?;
        room_for(needed_bytes, free_bytes.saturating_sub(not_yet_reserved))
    }

    /// Whether the card the target already lies on has room for the
    /// drafter's weights, cache and buffers.
    pub(crate) fn check_card(&self, setting: &DrafterSetting) -> Result<(), DrafterLeftOut> {
        let placement = self.device.placement();
        if placement == Placement::Cpu {
            return Ok(());
        }
        let context_bytes = self.context_memory(setting)?.reservation();
        room_for(
            self.weights.tensor_bytes.saturating_add(context_bytes),
            memory::free_on(placement)?,
        )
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

/// What the bundle's drafter reserves beside a chat model loaded from
/// `files` with `settings`, read from the headers alone, or why the site
/// loads none; `None` for a bundle without one. Refuses a file that cannot
/// draft for the model.
pub fn drafter_needs(
    files: &dyn ModelFiles,
    device: ComputeDevice,
    settings: &EngineSettings,
) -> Result<Option<Result<u64, DrafterLeftOut>>, LoadModelError> {
    let Some(file) = files.drafter() else {
        return Ok(None);
    };
    let target = llm::read_header(files)?;
    let device = DrafterDevice::of(device)?;
    let plan = DrafterPlan::of(&target, file, device)?;
    let shape = ModelShape::from_header(&target)?;
    let setting = DrafterSetting::of(&shape, settings, device.placement());
    Ok(Some(plan.needed_bytes(&shape, &setting)))
}

#[cfg(test)]
#[path = "drafter_plan_tests.rs"]
mod tests;

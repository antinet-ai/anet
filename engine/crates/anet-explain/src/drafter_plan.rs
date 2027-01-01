//! What a model's drafter takes of the memory, planned from the headers
//! before anything is loaded, and why one is left out (specs/0174, DRM-23
//! to DRM-25, DRM-27 and DRM-39).

use std::num::NonZeroU32;

use anet_gguf::GgufHeader;
use anet_trust::VerifiedDrafter;

use crate::drafter_fit::{drafter_kind_on, kind_of_file, DrafterKind};
use crate::engine_loop::EngineSettings;
use crate::errors::{BudgetError, InitWorkerError, LoadModelError, MemoryError};
use crate::llm::{self, FlashAttention, Placement, PlannedDevice};
use crate::measure::{measured, ContextPair, MeasuredPair, WeightsMemory, WeightsPlace};
use crate::memory::{
    self, with_margin, CachePrecision, ContextLayout, ContextMemory, ModelShape, Purpose,
    ServingContext, WeightFiles, WindowCells,
};

/// The runtime gives a context a multiple of this many cells.
pub(crate) const CONTEXT_CELLS_STEP: u32 = 256;

/// Small, so an ordinary drafter's buffers stay small beside the target's.
const ORDINARY_MICRO_BATCH: u32 = 128;

/// The most tokens an ordinary drafter is handed in one call.
pub(crate) const ORDINARY_BATCH: u32 = 512;

/// A context just long enough to measure a drafter's weights beside it.
const PROBE_TOKENS: u32 = 512;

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
            InitWorkerError::Budget(refusal) => Self::for_budget(&refusal),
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

/// What a drafter depends on of the model it drafts for, as the listing
/// states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DraftedModel {
    pub sequences: NonZeroU32,
    pub takes_drafts_back: bool,
    /// What the model keeps for each token of a draft it may take back.
    pub snapshot_token_bytes: u64,
    pub cache_precision: CachePrecision,
}

impl DraftedModel {
    /// A model of `shape` in the context `serving` asks for.
    pub fn of(shape: &ModelShape, serving: ServingContext) -> Result<Self, MemoryError> {
        let layout = serving.layout(shape);
        let snapshot_token_bytes = if layout.rollback_tokens > 0 {
            // What the context holds more than one that takes nothing back.
            let without = ContextLayout {
                rollback_tokens: 0,
                ..layout
            };
            let memories = shape.context_memories(&[layout, without])?;
            // Some kinds of memory keep their states among the cells.
            let kept = |memory: &ContextMemory| memory.kv.saturating_add(memory.recurrent);
            kept(&memories[0]).saturating_sub(kept(&memories[1]))
                / u64::from(layout.rollback_tokens)
        } else {
            0
        };
        Ok(Self {
            sequences: layout.sequences,
            takes_drafts_back: shape.takes_drafts_back(),
            snapshot_token_bytes,
            cache_precision: layout.precision,
        })
    }
}

/// The target's context and what the site wants of a drafter beside it.
#[derive(Debug, Clone)]
pub(crate) struct DrafterSetting {
    target: ModelShape,
    /// The target's context as it is made where no drafter is loaded.
    target_layout: ContextLayout,
    /// The most tokens drafted ahead; 0 where the site drafts none.
    pub(crate) longest_draft: u32,
    pub(crate) placement: Placement,
}

impl DrafterSetting {
    pub(crate) fn of(target: &ModelShape, settings: &EngineSettings, placement: Placement) -> Self {
        let layout = ContextLayout::chat(
            settings.context_cells,
            target.context_sequences(settings.sequence_count),
            FlashAttention::for_placement(placement),
        )
        .with_precision(settings.cache.precision)
        .with_drafts(
            settings.max_draft_tokens,
            target.rollback_tokens(settings.max_draft_tokens),
        );
        Self {
            target: target.clone(),
            target_layout: layout,
            longest_draft: settings.max_draft_tokens,
            placement,
        }
    }

    /// Why no drafter of any size is loaded, if there is a reason (DRM-4,
    /// DRM-27 and DRM-39).
    pub(crate) fn rules_out_a_drafter(&self) -> Option<DrafterLeftOut> {
        rules_out_a_drafter(
            self.longest_draft,
            self.target_layout.precision,
            self.target.takes_drafts_back(),
        )
    }

    /// The target's context beside a drafter whose blocks hold `block_size`
    /// tokens: it has to check a whole block in one step and take it back.
    pub(crate) fn target_layout(&self, block_size: Option<u32>) -> ContextLayout {
        let drafts = self.longest_draft.max(block_size.unwrap_or(0));
        self.target_layout
            .with_drafts(drafts, self.target.rollback_tokens(drafts))
    }

    /// The layout of the drafter's context. Its window layers keep every
    /// cell, so refused drafts can be cut without losing any that is still
    /// attended to. The drafts lie behind what the target holds, so a full
    /// target still leaves room for them.
    pub(crate) fn layout(&self, kind: &DrafterKind) -> Result<ContextLayout, InitWorkerError> {
        let out_of_range =
            || InitWorkerError::Drafter("its context would be out of range".to_string());
        let target = &self.target_layout;
        let longest_draft = kind.block_size().unwrap_or(self.longest_draft);
        let drafts = longest_draft
            .checked_mul(target.sequences.get())
            .ok_or_else(out_of_range)?;
        let cells = target
            .tokens
            .checked_next_multiple_of(CONTEXT_CELLS_STEP)
            .and_then(|cells| cells.checked_add(drafts))
            .and_then(|cells| cells.checked_next_multiple_of(CONTEXT_CELLS_STEP))
            .ok_or_else(out_of_range)?;
        let context = ContextLayout {
            window_cells: WindowCells::WholeContext,
            ..ContextLayout::chat(
                cells,
                target.sequences,
                FlashAttention::for_placement(self.placement),
            )
        };
        Ok(match kind {
            DrafterKind::Block(blocks) => ContextLayout {
                purpose: Purpose::BlockDrafts {
                    block_size: blocks.block_size,
                    anchor_first: blocks.anchor_first,
                },
                micro_batch: memory::runtime_ubatch(target.tokens).max(drafts),
                output_rows: drafts.saturating_add(target.sequences.get()),
                ..context
            },
            DrafterKind::Ordinary(_) => ContextLayout {
                batch: ORDINARY_BATCH,
                micro_batch: ORDINARY_MICRO_BATCH,
                ..context
            },
        })
    }

    /// The two contexts as they stand beside each other.
    fn contexts(&self, kind: &DrafterKind) -> Result<ContextPair, InitWorkerError> {
        Ok(ContextPair {
            target: self.target_layout(kind.block_size()),
            drafter: Some(self.layout(kind)?),
        })
    }

    /// What the drafter's context adds to the target's as it stands beside
    /// it. The two compute in the same buffers, and a target hands a block
    /// drafter whole layers, so both are measured together (specs/0191,
    /// MSR-7).
    pub(crate) fn context_beside_the_target(
        &self,
        kind: &DrafterKind,
    ) -> Result<ContextMemory, InitWorkerError> {
        let contexts = self.contexts(kind)?;
        let alone = memory::context_memory(&self.target, &contexts.target)?;
        let pair = self.measured_pair(kind, contexts)?;
        let target = ContextMemory::from(&pair.target);
        let drafter = pair
            .drafter
            .as_ref()
            .map(ContextMemory::from)
            .ok_or(MemoryError::from(crate::measure::MeasureError::NoDrafter))?;
        let further = |of: fn(&ContextMemory) -> u64| of(&target).saturating_sub(of(&alone));
        Ok(ContextMemory {
            kv: drafter.kv,
            recurrent: drafter.recurrent,
            compute: drafter
                .compute
                .saturating_add(further(|memory| memory.compute)),
            output: drafter
                .output
                .saturating_add(further(|memory| memory.output)),
            beside_buffers: drafter
                .beside_buffers
                .saturating_add(further(|memory| memory.beside_buffers)),
            on_card: drafter
                .on_card
                .saturating_add(further(|memory| memory.on_card)),
        })
    }

    fn measured_pair(
        &self,
        kind: &DrafterKind,
        contexts: ContextPair,
    ) -> Result<MeasuredPair, MemoryError> {
        let answer = measured(
            self.target.measured_model(),
            Some(kind.measured_model()),
            &[contexts],
        )?;
        Ok(answer.contexts[0])
    }

    /// The target's context and what was measured for it beside the drafter.
    pub(crate) fn target_beside(
        &self,
        kind: &DrafterKind,
    ) -> Result<(ContextLayout, ContextMemory), InitWorkerError> {
        let contexts = self.contexts(kind)?;
        let pair = self.measured_pair(kind, contexts)?;
        Ok((contexts.target, ContextMemory::from(&pair.target)))
    }

    /// What the target keeps to check a whole block and take it back, beyond
    /// what it keeps for the site's own drafts. It counts as the drafter's.
    fn further_target_bytes(&self, kind: &DrafterKind) -> Result<u64, DrafterLeftOut> {
        let with_block =
            memory::context_memory(&self.target, &self.target_layout(kind.block_size()))?;
        let without = memory::context_memory(&self.target, &self.target_layout)?;
        Ok(with_block
            .reservation()
            .saturating_sub(without.reservation()))
    }
}

fn rules_out_a_drafter(
    longest_draft: u32,
    precision: CachePrecision,
    takes_drafts_back: bool,
) -> Option<DrafterLeftOut> {
    if longest_draft == 0 {
        Some(DrafterLeftOut::DraftingIsOff)
    } else if precision == CachePrecision::EightBit {
        Some(DrafterLeftOut::EightBitCells)
    } else if !takes_drafts_back {
        Some(DrafterLeftOut::DraftsCannotBeTakenBack)
    } else {
        None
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

impl DrafterDevice {
    fn weights_place(self) -> WeightsPlace {
        match self {
            Self::Cpu { repack } => WeightsPlace::Cpu { repack },
            Self::Gpu { device_index } => WeightsPlace::Gpu {
                device_index,
                host_expert_layers: 0,
            },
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
    /// The part a card holds.
    card_bytes: u64,
}

impl DrafterWeights {
    /// A drafter is read into memory and never mapped, so its file, where it
    /// is a copy in memory, or what checks it is held beside the weights
    /// only while they load, and so is the tensor that is being read.
    fn of(
        weights: WeightsMemory,
        header: &GgufHeader,
        file_bytes: u64,
        reading: WeightFiles,
        shares_host_memory: Option<bool>,
    ) -> Self {
        let beside_the_weights = match reading {
            WeightFiles::VerifiedChunks { stream_bytes } => stream_bytes,
            WeightFiles::SealedCopies { bytes } => bytes,
            WeightFiles::InPlace => 0,
        };
        let largest_tensor = header.tensors.iter().map(|tensor| tensor.bytes).max();
        let (held_bytes, being_read) = match shares_host_memory {
            None => (
                with_margin(weights.sides.host.saturating_add(weights.beside_buffers)),
                largest_tensor.unwrap_or(0),
            ),
            Some(shares_host_memory) => {
                let bytes = memory::gpu_model_reservation(file_bytes, shares_host_memory);
                (bytes, 0)
            }
        };
        Self {
            loading_bytes: held_bytes
                .saturating_add(being_read)
                .saturating_add(beside_the_weights),
            held_bytes,
            card_bytes: weights.sides.card,
        }
    }
}

/// The weights of a drafter, measured beside its target in short contexts:
/// a block drafter has none without one.
fn measured_weights(
    target: &ModelShape,
    kind: &DrafterKind,
) -> Result<WeightsMemory, LoadModelError> {
    if let DrafterKind::Ordinary(shape) = kind {
        return Ok(shape.weights());
    }
    let flash_attention = target.place().flash_attention();
    let block_size = kind.block_size().unwrap_or(1);
    let setting = DrafterSetting {
        target: target.clone(),
        target_layout: ContextLayout::chat(PROBE_TOKENS, NonZeroU32::MIN, flash_attention),
        longest_draft: block_size,
        placement: Placement::from(target.place()),
    };
    let not_planned = |error: InitWorkerError| match error {
        InitWorkerError::Memory(error) => LoadModelError::Memory(error),
        other => LoadModelError::Memory(MemoryError::InvalidArchitecture(other.to_string())),
    };
    let contexts = setting.contexts(kind).map_err(not_planned)?;
    let answer = measured(
        target.measured_model(),
        Some(kind.measured_model()),
        &[contexts],
    )
    .map_err(MemoryError::from)?;
    answer
        .drafter_weights
        .ok_or_else(|| MemoryError::from(crate::measure::MeasureError::NoDrafter).into())
}

/// A drafter as its header describes it beside its target's.
#[derive(Debug)]
pub(crate) struct DrafterPlan {
    pub(crate) kind: DrafterKind,
    pub(crate) weights: DrafterWeights,
    pub(crate) device: DrafterDevice,
}

impl DrafterPlan {
    /// Refuses a file that cannot draft for the model of `target` with the
    /// header `target_header` (DRM-10 to DRM-12, DRM-32).
    pub(crate) fn of(
        target_header: &GgufHeader,
        target: &ModelShape,
        file: &VerifiedDrafter,
        device: DrafterDevice,
    ) -> Result<Self, LoadModelError> {
        let header = llm::read_drafter_header(file)?;
        let kind = drafter_kind_on(target_header, &header, device.weights_place())?;
        let reading = match llm::verified_chunk_stream_bytes_of(file) {
            Some(stream_bytes) => WeightFiles::VerifiedChunks { stream_bytes },
            None if file.is_sealed_in_memory() => WeightFiles::SealedCopies {
                bytes: file.bytes(),
            },
            None => WeightFiles::InPlace,
        };
        let shares_host_memory = match device {
            DrafterDevice::Cpu { .. } => None,
            DrafterDevice::Gpu { .. } => Some(memory::gpu_card()?.facts.shares_host_memory),
        };
        let weights = measured_weights(target, &kind)?;
        Ok(Self {
            weights: DrafterWeights::of(
                weights,
                &header,
                file.bytes(),
                reading,
                shares_host_memory,
            ),
            kind,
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
        let context = setting.context_beside_the_target(&self.kind)?;
        room_for(
            with_margin(self.weights.card_bytes.saturating_add(context.on_card)),
            memory::free_on(placement)?,
        )
    }
}

fn needed_bytes(
    kind: &DrafterKind,
    weights: &DrafterWeights,
    setting: &DrafterSetting,
) -> Result<u64, DrafterLeftOut> {
    if let Some(reason) = setting.rules_out_a_drafter() {
        return Err(reason);
    }
    let context_bytes = setting.context_beside_the_target(kind)?.reservation();
    Ok(weights
        .held_bytes
        .saturating_add(context_bytes)
        .max(weights.loading_bytes)
        .saturating_add(setting.further_target_bytes(kind)?))
}

/// Where a drafter that has not been stored yet would be loaded (DRM-20,
/// DRM-22 and DRM-24).
#[derive(Debug, Clone)]
pub struct DrafterPlace<'model> {
    pub target: &'model ModelShape,
    /// The target's context, with the drafts the site wants.
    pub serving: ServingContext,
    pub longest_draft: u32,
    /// Whether a card that holds the weights shares the host's memory; none
    /// where they stay with the processor.
    pub shares_host_memory: Option<bool>,
    /// What the target with its prefix store leaves of the budget.
    pub free_bytes: u64,
}

impl DrafterPlace<'_> {
    fn setting(&self) -> DrafterSetting {
        DrafterSetting {
            target: self.target.clone(),
            target_layout: self.serving.layout(self.target),
            longest_draft: self.longest_draft,
            placement: Placement::from(self.target.place()),
        }
    }

    /// Has the pair measured, so that [`Self::check`] and a load find the
    /// figures.
    pub fn measure(&self, header: &GgufHeader) -> Result<(), LoadModelError> {
        let kind = kind_of_file(header, self.target.place().without_split())?;
        measured_weights(self.target, &kind)?;
        let setting = self.setting();
        if setting.rules_out_a_drafter().is_some() {
            return Ok(());
        }
        match setting.context_beside_the_target(&kind) {
            Err(InitWorkerError::Memory(error)) => Err(error.into()),
            // What else keeps a drafter out, `check` names.
            _ => Ok(()),
        }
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
        let kind = kind_of_file(header, self.target.place().without_split())
            .map_err(|mismatch| DrafterLeftOut::NotStarted(mismatch.to_string()))?;
        let weights = DrafterWeights::of(
            measured_weights(self.target, &kind)?,
            header,
            file_bytes,
            reading,
            self.shares_host_memory,
        );
        let needed_bytes = needed_bytes(&kind, &weights, &self.setting())?;
        room_for(needed_bytes, self.free_bytes)
    }
}

/// Why no drafter would be loaded beside `target`, whichever it is.
pub fn no_drafter_beside(target: &DraftedModel, longest_draft: u32) -> Option<DrafterLeftOut> {
    rules_out_a_drafter(
        longest_draft,
        target.cache_precision,
        target.takes_drafts_back,
    )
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

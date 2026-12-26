//! The drafter beside a language model. A block drafter (specs/0146) runs
//! on the runtime's own speculative driver, which reads the target's layer
//! inputs after every step and proposes a block of next tokens for each
//! answering sequence in one pass. An ordinary one (specs/0174, DRM-7) is a
//! small language model, see [`crate::ordinary_drafter`].

use std::num::NonZeroU32;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use anet_engine::DrafterFacts;
use anet_lm::batch::LmBatch;
use anet_lm::context::params::LmContextParams;
use anet_lm::context::LmContext;
use anet_lm::model::params::LmModelParams;
use anet_lm::model::LmModel;
use anet_lm_sys as runtime;
use anet_trust::Sha256Digest;

use crate::budget::{EngineBudget, MemoryReservation};
use crate::drafter_fit::DrafterKind;
use crate::drafter_guard::{DraftRequest, Drafter};
use crate::errors::{InitWorkerError, LoadModelError, SharedStepError};
use crate::llm::{Model, LM_BACKEND};
use crate::memory::ModelShape;
use crate::ordinary_drafter::{OrdinaryDrafter, OrdinaryDrafterSettings};

/// The runtime gives a context a multiple of this many cells.
pub(crate) const CONTEXT_CELLS_STEP: u32 = 256;

/// Reserved for the drafter context's compute buffers beside its cache.
const DRAFTER_COMPUTE_ALLOWANCE: u64 = 192 << 20;

/// A drafter's weights, loaded beside the target they draft for.
#[derive(Debug)]
pub struct DrafterModel {
    model: LmModel,
    digest: Sha256Digest,
    drafting: Drafting,
    // Dropped after the weights, so the bytes go back once they are free.
    _memory: MemoryReservation,
}

#[derive(Debug)]
enum Drafting {
    Blocks(Blocks),
    /// With what its header says of its cache.
    TokenByToken(Box<ModelShape>),
}

#[derive(Debug, Clone, Copy)]
struct Blocks {
    /// The most tokens the drafter proposes in one pass.
    size: u32,
    /// Whether the drafter predicts from the committed token at position 0
    /// of its block (DSpark) rather than from the positions after it.
    anchor_first: bool,
}

impl DrafterModel {
    /// Loads the drafter file of a verified bundle, whose header said it is
    /// of `kind`, reserves `weight_bytes` for it, and checks a block drafter
    /// against its target (specs/0146, BDS-4).
    pub(crate) fn load(
        path: &std::path::Path,
        digest: Sha256Digest,
        kind: DrafterKind,
        weight_bytes: u64,
        target: &LmModel,
        params: &LmModelParams,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadModelError> {
        let memory = budget.reserve(weight_bytes, "The drafter")?;
        let model = LmModel::load_from_file(&LM_BACKEND, path, params).map_err(|error| {
            LoadModelError::DrafterRefused(format!("the runtime could not load it: {error}"))
        })?;
        let drafting = match kind {
            DrafterKind::Block => Drafting::Blocks(blocks_for(&model, target)?),
            DrafterKind::Ordinary(shape) => Drafting::TokenByToken(shape),
        };
        Ok(Self {
            model,
            digest,
            drafting,
            _memory: memory,
        })
    }

    pub fn digest(&self) -> Sha256Digest {
        self.digest
    }

    /// The tokens of a block, or `None` for a drafter that drafts one token
    /// after another.
    pub fn block_size(&self) -> Option<u32> {
        match &self.drafting {
            Drafting::Blocks(blocks) => Some(blocks.size),
            Drafting::TokenByToken(_) => None,
        }
    }

    /// The drafter's context beside `target`, which must outlive it. `None`
    /// for one that drafts token by token where none are wanted.
    pub(crate) fn start(
        self: &Arc<Self>,
        target: &LmContext<'_>,
        beside: &Beside<'_>,
    ) -> Result<Option<RunningDrafter>, InitWorkerError> {
        // SAFETY: the weights stay where they are while an `Arc` holds them.
        // The context made from this reference goes into a `RunningDrafter`
        // beside such an `Arc`, which drops the context first and hands out
        // no reference to the weights.
        let weights: &'static Self = unsafe { &*Arc::as_ptr(self) };
        let context = weights.start_context(target, beside)?;
        Ok(context.map(|context| RunningDrafter {
            context,
            _weights: Some(Arc::clone(self)),
        }))
    }

    fn start_context(
        &'static self,
        target: &LmContext<'_>,
        beside: &Beside<'_>,
    ) -> Result<Option<Box<dyn Drafter>>, InitWorkerError> {
        match &self.drafting {
            Drafting::Blocks(blocks) => {
                let drafter = BlockDrafter::new(self, *blocks, target, beside)?;
                Ok(Some(Box::new(drafter)))
            }
            Drafting::TokenByToken(_) if beside.longest_draft == 0 => Ok(None),
            Drafting::TokenByToken(shape) => {
                let settings = OrdinaryDrafterSettings {
                    target_cells: target.n_ctx(),
                    sequence_count: beside.sequence_count,
                    longest_draft: beside.longest_draft,
                    placement: beside.model.placement,
                    n_threads: beside.model.n_threads,
                    target_vocabulary: beside.model.language_model.n_vocab(),
                };
                let budget = beside.model.budget();
                let drafter = OrdinaryDrafter::new(&self.model, shape, &settings, budget)?;
                Ok(Some(Box::new(drafter)))
            }
        }
    }

    /// What is known of its speed beside `target` before its first pass.
    pub(crate) fn facts(&self, target: &Model) -> DrafterFacts {
        DrafterFacts {
            weight_ratio: self.model.size() as f64 / target.language_model.size() as f64,
            drafts_whole_blocks: self.block_size().is_some(),
        }
    }

    /// The bytes a drafter context of `context_cells` cells for
    /// `sequence_count` sequences reserves: every layer's keys and values
    /// in F16 for every cell, and the compute buffers.
    fn context_bytes(&self, context_cells: u32) -> u64 {
        let head_size =
            u64::from(self.model.n_embd().unsigned_abs()) / u64::from(self.model.n_head());
        let per_cell_per_layer = 2 * u64::from(self.model.n_head_kv()) * head_size * 2;
        u64::from(self.model.n_layer()) * u64::from(context_cells) * per_cell_per_layer
            + DRAFTER_COMPUTE_ALLOWANCE
    }
}

/// What the file says of a block drafter's blocks, once it is found to read
/// what `target` computes.
fn blocks_for(model: &LmModel, target: &LmModel) -> Result<Blocks, LoadModelError> {
    let block_size = model
        .meta_val_str("dflash.block_size")
        .map_err(|error| LoadModelError::DrafterRefused(format!("no block size: {error}")))?
        .parse::<u32>()
        .ok()
        .filter(|block_size| *block_size > 0)
        .ok_or_else(|| {
            LoadModelError::DrafterRefused("its block size is not a positive number".to_string())
        })?;
    let anchor_first = model
        .meta_val_str("dflash.sample_from_anchor")
        .is_ok_and(|value| value == "true");

    if model.n_embd() != target.n_embd() {
        return Err(LoadModelError::DrafterRefused(format!(
            "it reads features {} wide, the model's are {}",
            model.n_embd(),
            target.n_embd()
        )));
    }
    if model.n_vocab() != target.n_vocab() {
        return Err(LoadModelError::DrafterRefused(format!(
            "its vocabulary has {} tokens, the model's {}",
            model.n_vocab(),
            target.n_vocab()
        )));
    }
    let target_layers = target_layers_of(model);
    if target_layers.is_empty() {
        return Err(LoadModelError::DrafterRefused(
            "it names no target layers".to_string(),
        ));
    }
    if let Some(layer) = target_layers
        .iter()
        .find(|layer| u32::try_from(**layer).map_or(true, |layer| layer >= target.n_layer()))
    {
        return Err(LoadModelError::DrafterRefused(format!(
            "it reads layer {layer}, the model has {}",
            target.n_layer()
        )));
    }

    Ok(Blocks {
        size: block_size,
        anchor_first,
    })
}

fn target_layers_of(model: &LmModel) -> Vec<i32> {
    // SAFETY: the model is alive; a null output asks only for the count.
    let count = unsafe {
        runtime::lm_ext_model_target_layer_ids(model.as_ptr(), std::ptr::null_mut(), 0)
    };
    let mut layers = vec![0i32; count];
    // SAFETY: `layers` holds `count` elements.
    unsafe {
        runtime::lm_ext_model_target_layer_ids(model.as_ptr(), layers.as_mut_ptr(), count);
    }
    layers
}

/// Where a model keeps its drafter's weights until they are freed. The
/// clones share one place, so whoever frees the drafter frees the weights.
#[derive(Debug, Clone, Default)]
pub(crate) struct DrafterSlot(Arc<Mutex<Option<Arc<DrafterModel>>>>);

impl DrafterSlot {
    pub(crate) fn holding(drafter: Option<DrafterModel>) -> Self {
        Self(Arc::new(Mutex::new(drafter.map(Arc::new))))
    }

    pub(crate) fn get(&self) -> Option<Arc<DrafterModel>> {
        self.lock().clone()
    }

    pub(crate) fn free(&self) {
        self.lock().take();
    }

    fn lock(&self) -> MutexGuard<'_, Option<Arc<DrafterModel>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A drafter's context with the weights it reads.
pub(crate) struct RunningDrafter {
    // Fields drop in order: the context reads the weights.
    context: Box<dyn Drafter>,
    _weights: Option<Arc<DrafterModel>>,
}

impl RunningDrafter {
    #[cfg(test)]
    pub(crate) fn without_weights(context: Box<dyn Drafter>) -> Self {
        Self {
            context,
            _weights: None,
        }
    }
}

impl std::ops::Deref for RunningDrafter {
    type Target = dyn Drafter;

    fn deref(&self) -> &Self::Target {
        self.context.as_ref()
    }
}

impl std::ops::DerefMut for RunningDrafter {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.context.as_mut()
    }
}

/// What a drafter's context is made for.
pub(crate) struct Beside<'target> {
    pub(crate) model: &'target Model,
    pub(crate) sequence_count: NonZeroU32,
    /// The most tokens a drafter that drafts token by token proposes.
    pub(crate) longest_draft: u32,
}

/// A block drafter's context running beside a target context.
pub(crate) struct BlockDrafter<'model> {
    driver: NonNull<runtime::lm_ext_block_drafter>,
    context: LmContext<'model>,
    block_size: u32,
    _memory: MemoryReservation,
}

impl<'model> BlockDrafter<'model> {
    /// Makes the drafter context for `target`, which must outlive it.
    fn new(
        drafter: &'model DrafterModel,
        blocks: Blocks,
        target: &LmContext<'_>,
        beside: &Beside<'_>,
    ) -> Result<Self, InitWorkerError> {
        let sequence_count = beside.sequence_count.get();
        let n_threads = beside.model.n_threads;
        let out_of_range =
            || InitWorkerError::Drafter("its block size is out of range".to_string());
        let block = i32::try_from(blocks.size).map_err(|_| out_of_range())?;
        let draft_batch = blocks
            .size
            .checked_mul(sequence_count)
            .ok_or_else(out_of_range)?;
        // The blocks lie behind what the target holds, so a full target
        // still leaves room for them. The runtime rounds the cells up, and
        // what it takes has to be reserved.
        let context_cells = target
            .n_ctx()
            .checked_add(draft_batch)
            .and_then(|cells| cells.checked_next_multiple_of(CONTEXT_CELLS_STEP))
            .ok_or_else(out_of_range)?;
        let memory = beside.model.budget().reserve(
            drafter.context_bytes(context_cells),
            "The block drafter's context",
        )?;
        // SAFETY: the target context outlives the drafter context, and the
        // engine thread uses both from one thread.
        let parameters = unsafe {
            LmContextParams::default()
                .with_n_ctx(NonZeroU32::new(context_cells))
                .with_n_batch(context_cells.max(draft_batch))
                .with_n_ubatch(target.n_ubatch().max(draft_batch))
                .with_n_seq_max(sequence_count)
                .with_kv_unified(true)
                .with_n_threads(n_threads)
                .with_n_threads_batch(n_threads)
                .with_ctx_other(target.as_ptr())
        };
        let context = drafter.model.new_context(&LM_BACKEND, parameters)?;
        // SAFETY: both contexts are alive and outlive the driver, which is
        // freed first in `Drop`.
        let driver = unsafe {
            runtime::lm_ext_block_drafter_init(
                target.as_ptr(),
                context.as_ptr(),
                sequence_count,
                block,
                blocks.anchor_first,
            )
        };
        let driver = NonNull::new(driver).ok_or(InitWorkerError::Drafter(
            "the runtime refused to start the block drafter".to_string(),
        ))?;
        Ok(Self {
            driver,
            context,
            block_size: blocks.size,
            _memory: memory,
        })
    }
}

impl Drafter for BlockDrafter<'_> {
    /// Feeds the drafter the target's layer inputs for the batch the target
    /// just decoded.
    fn read_target_step(
        &mut self,
        batch: &LmBatch<'_>,
        sequences: &[u32],
    ) -> Result<(), SharedStepError> {
        let sequences = sequences
            .iter()
            .map(|sequence| i32::try_from(*sequence))
            .collect::<Result<Vec<i32>, _>>()
            .map_err(|_| SharedStepError::PositionOutOfRange)?;
        // SAFETY: the driver and the batch are alive for the call, and
        // `sequences` holds as many entries as it is said to.
        let status = unsafe {
            runtime::lm_ext_block_drafter_process(
                self.driver.as_ptr(),
                batch.as_ptr(),
                sequences.as_ptr(),
                sequences.len(),
            )
        };
        // A GPU may still compute when the call returns, which would be
        // counted as time of the next step.
        // SAFETY: the context is alive.
        unsafe { runtime::lm_synchronize(self.context.as_ptr()) };
        status_ok(status, "reading the target's step")
    }

    fn longest_draft(&self) -> u32 {
        self.block_size
    }

    /// Drafts a block for every request in one pass, then drops the block's
    /// cells, so the drafter's cache holds only positions the target read.
    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> Result<Vec<Vec<i32>>, SharedStepError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let mut sequences = Vec::with_capacity(requests.len());
        let mut positions = Vec::with_capacity(requests.len());
        let mut last_tokens = Vec::with_capacity(requests.len());
        for request in requests {
            sequences.push(
                i32::try_from(request.sequence).map_err(|_| SharedStepError::PositionOutOfRange)?,
            );
            positions.push(
                i32::try_from(request.next_position)
                    .map_err(|_| SharedStepError::PositionOutOfRange)?,
            );
            last_tokens.push(request.last_token);
        }
        let block = self.block_size as usize;
        let mut drafted = vec![0i32; requests.len() * block];
        let mut counts = vec![0usize; requests.len()];
        // SAFETY: every array holds `requests.len()` entries and `drafted`
        // holds `requests.len() * block` tokens, as the call requires.
        let status = unsafe {
            runtime::lm_ext_block_drafter_draft(
                self.driver.as_ptr(),
                sequences.as_ptr(),
                positions.as_ptr(),
                last_tokens.as_ptr(),
                requests.len(),
                drafted.as_mut_ptr(),
                counts.as_mut_ptr(),
            )
        };
        status_ok(status, "drafting")?;
        for request in requests {
            self.remove_from(request.sequence, request.next_position)?;
        }
        Ok(drafted
            .chunks(block)
            .zip(counts)
            .map(|(row, count)| row[..count.min(block)].to_vec())
            .collect())
    }

    /// Removes what the drafter holds for `sequence` from `from_position` on.
    fn remove_from(&mut self, sequence: u32, from_position: u32) -> Result<(), SharedStepError> {
        let removed = self
            .context
            .clear_kv_cache_seq(Some(sequence), Some(from_position), None)?;
        if removed {
            Ok(())
        } else {
            Err(SharedStepError::Drafter(format!(
                "its cache of sequence {sequence} could not be cut at {from_position}"
            )))
        }
    }

    /// Makes `to` hold the drafter cells of `from` up to `end_position`.
    fn share_prefix(
        &mut self,
        from: u32,
        to: u32,
        end_position: u32,
    ) -> Result<(), SharedStepError> {
        let from = i32::try_from(from).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let to = i32::try_from(to).map_err(|_| SharedStepError::PositionOutOfRange)?;
        self.context
            .kv_cache_seq_cp(from, to, Some(0), Some(end_position))?;
        Ok(())
    }
}

impl Drop for BlockDrafter<'_> {
    fn drop(&mut self) {
        // SAFETY: the driver was made by `lm_ext_block_drafter_init` and is
        // freed once, before the context it drives.
        unsafe { runtime::lm_ext_block_drafter_free(self.driver.as_ptr()) };
    }
}

fn status_ok(status: runtime::lm_ext_status, doing: &str) -> Result<(), SharedStepError> {
    if status == runtime::LM_EXT_STATUS_OK {
        Ok(())
    } else {
        Err(SharedStepError::Drafter(format!(
            "{doing} failed with status {status}"
        )))
    }
}

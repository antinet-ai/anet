//! The drafter beside a language model. A block drafter (specs/0146) runs
//! on the runtime's own speculative driver, which reads the target's layer
//! inputs after every step and proposes a block of next tokens for each
//! answering sequence in one pass. An ordinary one (specs/0174, DRM-7) is a
//! small language model, see [`crate::ordinary_drafter`].

use std::num::NonZeroU32;
use std::ptr::NonNull;
use std::sync::Arc;

use anet_engine::DrafterFacts;
use anet_lm::batch::LmBatch;
use anet_lm::context::params::LmContextParams;
use anet_lm::context::LmContext;
use anet_lm::model::params::LmModelParams;
use anet_lm::model::LmModel;
use anet_lm_sys as runtime;

use crate::budget::{EngineBudget, MemoryReservation};
use crate::drafter_fit::{BlockDrafterShape, DrafterKind};
use crate::drafter_guard::{DraftRequest, Drafter};
use crate::drafter_plan::{DrafterDevice, DrafterSetting, PlannedDrafter};
use crate::errors::{InitWorkerError, LoadModelError, SharedStepError};
use crate::llm::{self, Model, LM_BACKEND};
use crate::memory::{self, ALL_LAYERS_ON_GPU};
use crate::ordinary_drafter::{OrdinaryDrafter, OrdinaryDrafterSettings};

/// A drafter's weights, loaded beside the target they draft for.
#[derive(Debug)]
pub struct DrafterModel {
    model: LmModel,
    kind: DrafterKind,
    // Dropped after the weights, so the bytes go back once they are free.
    memory: MemoryReservation,
}

impl DrafterModel {
    /// Loads the weights of a verified file. The file is read into memory
    /// and let go.
    pub(crate) fn load(
        planned: PlannedDrafter,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadModelError> {
        let PlannedDrafter { file, plan } = planned;
        let mut memory = budget.reserve(plan.weights.loading_bytes, "The drafter")?;
        let params = match plan.device {
            DrafterDevice::Cpu { repack } => LmModelParams::default()
                .with_devices(&[])?
                .with_n_gpu_layers(0)
                .with_use_extra_bufts(repack)
                .with_use_mmap(false),
            DrafterDevice::Gpu { device_index } => LmModelParams::default()
                .with_devices(&[device_index])?
                .with_n_gpu_layers(ALL_LAYERS_ON_GPU)
                .with_use_mmap(false),
        };
        let model = llm::load_drafter_weights(&file, &params)?;
        drop(file);
        memory.shrink_to(plan.weights.held_bytes)?;
        Ok(Self {
            model,
            kind: plan.kind,
            memory,
        })
    }

    pub(crate) fn block_size(&self) -> Option<u32> {
        self.kind.block_size()
    }

    /// The drafter's context beside `target`'s, which must outlive it.
    pub(crate) fn start(
        self: &Arc<Self>,
        context: &LmContext<'_>,
        target: &Model,
        setting: &DrafterSetting,
    ) -> Result<RunningDrafter, InitWorkerError> {
        // SAFETY: the weights stay where they are while an `Arc` holds them.
        // The context made from this reference goes into a `RunningDrafter`
        // beside such an `Arc`, which drops the context first and hands out
        // no reference to the weights.
        let weights: &'static Self = unsafe { &*Arc::as_ptr(self) };
        let context: Box<dyn Drafter> = match &weights.kind {
            DrafterKind::Block(blocks) => Box::new(BlockDrafter::new(
                weights, blocks, context, target, setting,
            )?),
            DrafterKind::Ordinary(shape) => {
                let settings = OrdinaryDrafterSettings {
                    layout: setting.layout(&weights.kind)?,
                    longest_draft: setting.longest_draft,
                    placement: setting.placement,
                    n_threads: target.n_threads,
                    target_vocabulary: target.language_model.n_vocab(),
                };
                let budget = target.budget();
                Box::new(OrdinaryDrafter::new(
                    &weights.model,
                    shape,
                    &settings,
                    budget,
                )?)
            }
        };
        Ok(RunningDrafter {
            context,
            weights: Some(Arc::clone(self)),
        })
    }

    /// What is known of its speed beside `target` before its first pass.
    pub(crate) fn facts(&self, target: &Model) -> DrafterFacts {
        DrafterFacts {
            weight_ratio: self.model.size() as f64 / target.language_model.size() as f64,
            drafts_whole_blocks: self.block_size().is_some(),
        }
    }
}

/// A drafter's context with the weights it reads.
pub(crate) struct RunningDrafter {
    // Fields drop in order: the context reads the weights.
    context: Box<dyn Drafter>,
    weights: Option<Arc<DrafterModel>>,
}

impl RunningDrafter {
    /// What the budget gets back once it is freed with its weights.
    pub(crate) fn held_bytes(&self) -> u64 {
        let weights_bytes = self
            .weights
            .as_ref()
            .map_or(0, |weights| weights.memory.bytes());
        weights_bytes.saturating_add(self.context.reserved_bytes())
    }

    #[cfg(test)]
    pub(crate) fn without_weights(context: Box<dyn Drafter>) -> Self {
        Self {
            context,
            weights: None,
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

/// A block drafter's context running beside a target context.
pub(crate) struct BlockDrafter<'model> {
    driver: NonNull<runtime::lm_ext_block_drafter>,
    context: LmContext<'model>,
    block_size: u32,
    memory: MemoryReservation,
}

impl<'model> BlockDrafter<'model> {
    /// Makes the drafter context beside the context `target_context`, which
    /// must outlive it.
    fn new(
        drafter: &'model DrafterModel,
        blocks: &BlockDrafterShape,
        target_context: &LmContext<'_>,
        target: &Model,
        setting: &DrafterSetting,
    ) -> Result<Self, InitWorkerError> {
        let layout = setting.layout(&drafter.kind)?;
        let sequence_count = layout.sequences.get();
        let block = i32::try_from(blocks.block_size)
            .map_err(|_| InitWorkerError::Drafter("its block size is out of range".to_string()))?;
        let context_memory = memory::context_memory(&blocks.shape, &layout)?;
        memory::check_cache_fits(&context_memory, layout.tokens, setting.placement)?;
        let memory = target
            .budget()
            .reserve(context_memory.reservation(), "The block drafter's context")?;
        // SAFETY: the target context outlives the drafter context, and the
        // engine thread uses both from one thread.
        let parameters = unsafe {
            LmContextParams::default()
                .with_n_ctx(NonZeroU32::new(layout.tokens))
                .with_n_batch(layout.tokens)
                .with_n_ubatch(layout.micro_batch)
                .with_n_seq_max(sequence_count)
                .with_kv_unified(true)
                .with_n_threads(target.n_threads)
                .with_n_threads_batch(target.n_threads)
                .with_n_outputs_max_per_seq(block.unsigned_abs() + 1)
                .with_ctx_other(target_context.as_ptr())
        };
        let context = drafter.model.new_context(&LM_BACKEND, parameters)?;
        // SAFETY: both contexts are alive and outlive the driver, which is
        // freed first in `Drop`.
        let driver = unsafe {
            runtime::lm_ext_block_drafter_init(
                target_context.as_ptr(),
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
            block_size: blocks.block_size,
            memory,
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

    fn reserved_bytes(&self) -> u64 {
        self.memory.bytes()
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

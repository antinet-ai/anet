//! A block drafter beside a language model (specs/0146): the runtime's own
//! speculative driver reads the target's layer inputs after every step and
//! proposes a block of next tokens for each answering sequence in one pass.

use std::ptr::NonNull;
use std::sync::Arc;

use anet_engine::DrafterFacts;
use anet_lm::batch::LmBatch;
use anet_lm::context::params::LmContextParams;
use anet_lm::context::LmContext;
use anet_lm::model::params::LmModelParams;
use anet_lm::model::LmModel;
use anet_lm_sys as runtime;
use anet_trust::Sha256Digest;

use crate::budget::{EngineBudget, MemoryReservation};
use crate::drafter_guard::{DraftRequest, Drafter};
use crate::errors::{InitWorkerError, LoadModelError, SharedStepError};
use crate::llm::{Model, LM_BACKEND};

/// The runtime gives a context a multiple of this many cells.
const CONTEXT_CELLS_STEP: u32 = 256;
/// The only architecture a drafter file may declare.
const DRAFTER_ARCHITECTURE: &str = "dflash";

/// Reserved for the drafter context's compute buffers beside its cache.
const DRAFTER_COMPUTE_ALLOWANCE: u64 = 192 << 20;

/// A block drafter's weights, loaded beside the target they were trained on.
#[derive(Debug)]
pub struct DrafterModel {
    model: LmModel,
    digest: Sha256Digest,
    /// The most tokens the drafter proposes in one pass.
    block_size: u32,
    /// Whether the drafter predicts from the committed token at position 0
    /// of its block (DSpark) rather than from the positions after it.
    anchor_first: bool,
    // Dropped after the weights, so the bytes go back once they are free.
    _memory: MemoryReservation,
}

impl DrafterModel {
    /// Loads the drafter file of a verified bundle and checks it against
    /// its target (specs/0146, BDS-4).
    pub(crate) fn load(
        path: &std::path::Path,
        digest: Sha256Digest,
        target: &LmModel,
        params: &LmModelParams,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadModelError> {
        let file_bytes = std::fs::metadata(path)
            .map_err(|error| LoadModelError::DrafterRefused(format!("unreadable file: {error}")))?
            .len();
        let memory = budget.reserve(file_bytes, "The block drafter")?;
        let model = LmModel::load_from_file(&LM_BACKEND, path, params).map_err(|error| {
            LoadModelError::DrafterRefused(format!("the runtime could not load it: {error}"))
        })?;

        let architecture = model
            .meta_val_str("general.architecture")
            .map_err(|error| LoadModelError::DrafterRefused(format!("no architecture: {error}")))?;
        if architecture != DRAFTER_ARCHITECTURE {
            return Err(LoadModelError::DrafterRefused(format!(
                "its architecture is {architecture}, not {DRAFTER_ARCHITECTURE}"
            )));
        }
        let block_size = model
            .meta_val_str("dflash.block_size")
            .map_err(|error| LoadModelError::DrafterRefused(format!("no block size: {error}")))?
            .parse::<u32>()
            .ok()
            .filter(|block_size| *block_size > 0)
            .ok_or_else(|| {
                LoadModelError::DrafterRefused(
                    "its block size is not a positive number".to_string(),
                )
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
        let target_layers = target_layers_of(&model);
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

        Ok(Self {
            model,
            digest,
            block_size,
            anchor_first,
            _memory: memory,
        })
    }

    pub fn digest(&self) -> Sha256Digest {
        self.digest
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    /// What is known of its speed beside `target` before its first pass.
    pub(crate) fn facts(&self, target: &Model) -> DrafterFacts {
        DrafterFacts {
            weight_ratio: self.model.size() as f64 / target.language_model.size() as f64,
            drafts_whole_blocks: true,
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

/// A drafter context running beside a target context.
pub(crate) struct BlockDrafter<'model> {
    driver: NonNull<runtime::lm_ext_block_drafter>,
    context: LmContext<'model>,
    block_size: u32,
    _memory: MemoryReservation,
}

impl<'model> BlockDrafter<'model> {
    /// Makes the drafter context for `target`, which must outlive it.
    pub(crate) fn new(
        drafter: &'model DrafterModel,
        target: &LmContext<'_>,
        sequence_count: u32,
        n_threads: i32,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, InitWorkerError> {
        let out_of_range =
            || InitWorkerError::Drafter("its block size is out of range".to_string());
        let block = i32::try_from(drafter.block_size).map_err(|_| out_of_range())?;
        let draft_batch = drafter
            .block_size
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
        let memory = budget.reserve(
            drafter.context_bytes(context_cells),
            "The block drafter's context",
        )?;
        // SAFETY: the target context outlives the drafter context, and the
        // engine thread uses both from one thread.
        let parameters = unsafe {
            LmContextParams::default()
                .with_n_ctx(std::num::NonZeroU32::new(context_cells))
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
                drafter.anchor_first,
            )
        };
        let driver = NonNull::new(driver).ok_or(InitWorkerError::Drafter(
            "the runtime refused to start the block drafter".to_string(),
        ))?;
        Ok(Self {
            driver,
            context,
            block_size: drafter.block_size,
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
    fn draft(&mut self, requests: &[DraftRequest]) -> Result<Vec<Vec<i32>>, SharedStepError> {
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

//! A runtime context that computes several sequences in one step and
//! lets them share the cells of a common prefix (specs/0063, SCH-2, SCH-3
//! and PCH-1). The global inference lock is held for one step at a time.

use std::num::NonZeroU32;
use std::time::Instant;

use anet_lm::context::params::LmContextParams;
use anet_lm::context::session::{LmStateSeqFlags, SeqState};
use anet_lm::context::LmContext;
use anet_lm::batch::LmBatch;
use anet_lm::model::AddBos;
use anet_lm::token::LmToken;

use crate::budget::MemoryReservation;
use crate::context_facts::{ContextFacts, PlannedCache};
use crate::drafter_guard::{DraftRequest, GuardedDrafter, ReadPart};
use crate::drafter_plan::DrafterSetting;
use crate::drafter_slot::DrafterFreed;
use crate::errors::{InitWorkerError, SharedStepError, TokenSelectionError};
use crate::llm::{FlashAttention, Model, Placement, GLOBAL_INFERENCE_LOCK, LM_BACKEND};
use crate::memory::{self, ContextLayout, WindowCells};
use crate::prompt_tokens::MediaChunk;
use crate::token_selection::{LogitsAt, SelectedToken, TokenSelector};

pub use anet_lm::context::params::KvCacheType;

/// The tokens one sequence adds in a step, starting at `first_position` of
/// that sequence.
#[derive(Debug, Clone, Copy)]
pub struct StepEntry<'tokens> {
    pub sequence: u32,
    pub first_position: u32,
    pub tokens: &'tokens [i32],
    pub logits: LogitsWanted,
}

/// After which tokens of an entry the logits are wanted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsWanted {
    None,
    AfterLastToken,
    /// For an entry whose tokens after the first are drafts to verify
    /// (specs/0063, SPD-2).
    AfterEveryToken,
}

/// Where the logits of one entry of the last step are found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogitsRow(i32);

/// How a drafter's reading of what it lacked went.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CatchUp {
    pub(crate) seconds: f64,
    pub(crate) has_failed: bool,
}

/// How long a step took once no other model held it up.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StepSeconds {
    pub(crate) target: f64,
    /// The time the drafter took to read what the step computed.
    pub(crate) feeding: f64,
}

/// What one drafting pass gave, and how long it took.
pub(crate) struct DraftedBlocks {
    /// The tokens for each request, none where the drafter proposes none.
    pub(crate) blocks: Vec<Vec<i32>>,
    pub(crate) seconds: f64,
}

pub struct SharedStepContext<'model> {
    // Declared first so it drops before the target context it reads.
    drafter: Option<GuardedDrafter>,
    ctx: LmContext<'model>,
    batch: LmBatch<'model>,
    model: &'model Model,
    sequence_count: u32,
    facts: ContextFacts,
    // Returned to the budget when the context ends (specs/0004, CAP-4).
    _memory: MemoryReservation,
    /// The attention scores of a context that turned out to store them.
    _scores_memory: Option<MemoryReservation>,
    last_step: StepSeconds,
    #[cfg(test)]
    fixed_step_seconds: Option<f64>,
}

impl<'model> SharedStepContext<'model> {
    pub fn new(
        model: &'model Model,
        context_cells: u32,
        sequence_count: NonZeroU32,
    ) -> Result<Self, InitWorkerError> {
        Self::with_rollback(model, context_cells, sequence_count, 0)
    }

    /// A context that keeps the recurrent state of the last
    /// `rollback_tokens` tokens of each step, or of the drafter's block if
    /// the model carries a drafter and it is longer, so drafts can be cut
    /// back (specs/0146, BDS-1). The runtime keeps none for an
    /// architecture that cannot roll back; [`Self::rollback_tokens`] says
    /// what it kept.
    pub fn with_rollback(
        model: &'model Model,
        context_cells: u32,
        sequence_count: NonZeroU32,
        rollback_tokens: u32,
    ) -> Result<Self, InitWorkerError> {
        let flash_attention = FlashAttention::for_placement(model.placement);
        let layout = ContextLayout::chat(context_cells, sequence_count, flash_attention);
        Self::with_layout(model, &layout, rollback_tokens, flash_attention)
    }

    /// A context planned as `layout` says. The runtime is asked for
    /// `flash_attention`, which a test makes differ from the plan.
    pub(crate) fn with_layout(
        model: &'model Model,
        layout: &ContextLayout,
        rollback_tokens: u32,
        flash_attention: FlashAttention,
    ) -> Result<Self, InitWorkerError> {
        let cells = crate::memory::precision::cell_type(layout.precision);
        Self::with_cells(model, layout, cells, rollback_tokens, flash_attention)
    }

    /// The context a chat gets, with one sequence, cells of any type and any
    /// micro-batch, for the comparison of what they do to the scores
    /// (specs/0173, KVC-13 and KVC-17). No setting or request reaches it.
    pub fn for_comparison(
        model: &'model Model,
        context_cells: u32,
        cells: KvCacheType,
        micro_batch: u32,
    ) -> Result<Self, InitWorkerError> {
        let flash_attention = FlashAttention::for_placement(model.placement);
        let layout = ContextLayout {
            micro_batch,
            ..ContextLayout::chat(context_cells, NonZeroU32::MIN, flash_attention)
        };
        Self::with_cells(model, &layout, cells, 0, flash_attention)
    }

    /// The memory is reserved for the cells of `layout`, which are never
    /// smaller than `cells`.
    fn with_cells(
        model: &'model Model,
        layout: &ContextLayout,
        cells: KvCacheType,
        rollback_tokens: u32,
        flash_attention: FlashAttention,
    ) -> Result<Self, InitWorkerError> {
        let context_cells = layout.tokens;
        let sequence_count = layout.sequences;
        // First, so that neither the context nor any step runs outside
        // the budget's scheduling class (specs/0065, PRI-2).
        model
            .budget
            .enter_compute_class()
            .map_err(InitWorkerError::IdleClass)?;
        if context_cells == 0 {
            return Err(InitWorkerError::ContextSizeZero);
        }
        let trained_context = model.language_model.n_ctx_train();
        if context_cells > trained_context {
            return Err(InitWorkerError::ContextExceedsModel {
                requested: context_cells,
                trained: trained_context,
            });
        }
        let context_memory = memory::context_memory(model.shape(), layout)?;
        memory::check_cache_fits(&context_memory, context_cells, model.placement)?;
        let rollback_tokens = if model.shape().recurrent_rollback_is_exact() {
            let block_size = model.drafter_slot().block_size();
            rollback_tokens.max(block_size.unwrap_or(0))
        } else {
            0
        };
        let snapshot_bytes =
            recurrent_snapshot_bytes(model.shape(), sequence_count.get(), rollback_tokens);
        let memory = model.budget.reserve(
            context_memory.reservation() + snapshot_bytes,
            "shared-step context",
        )?;
        let parameters = LmContextParams::default()
            .with_n_ctx(NonZeroU32::new(layout.tokens))
            .with_n_batch(layout.tokens)
            .with_n_ubatch(layout.micro_batch)
            .with_n_seq_max(sequence_count.get())
            .with_kv_unified(true)
            .with_swa_full(layout.window_cells == WindowCells::WholeContext)
            .with_flash_attention_policy(flash_attention.policy())
            .with_type_k(cells)
            .with_type_v(cells)
            .with_n_threads(model.n_threads)
            .with_n_threads_batch(model.n_threads)
            .with_op_offload(matches!(model.placement, Placement::Gpu { .. }))
            .with_n_rs_seq(rollback_tokens);
        let ctx = model.language_model.new_context(&LM_BACKEND, parameters)?;
        let facts = ContextFacts::of(&ctx);
        if !facts.cells_are(cells) {
            return Err(InitWorkerError::CellsNotAsPlanned {
                planned: cells,
                found: facts,
            });
        }
        let planned = PlannedCache {
            window_tokens: model.shape().window_tokens(),
            bytes: context_memory.cache() + snapshot_bytes,
        };
        if !facts.cache_is(planned) {
            return Err(InitWorkerError::CacheNotAsPlanned {
                planned,
                found: facts,
            });
        }
        let scores_memory = if facts.flash_attention {
            None
        } else {
            reserve_attention_scores(model.shape(), &model.budget, layout, context_memory.compute)?
        };
        let batch = LmBatch::new(ctx.n_ctx() as usize, 1);
        Ok(Self {
            drafter: None,
            ctx,
            batch,
            model,
            sequence_count: sequence_count.get(),
            facts,
            _memory: memory,
            _scores_memory: scores_memory,
            last_step: StepSeconds::default(),
            #[cfg(test)]
            fixed_step_seconds: None,
        })
    }

    /// The runtime's context, for tests that read or change its cells.
    #[cfg(test)]
    pub(crate) fn raw(&self) -> *mut anet_lm_sys::lm_context {
        self.ctx.as_ptr()
    }

    /// How the runtime made the context.
    pub fn facts(&self) -> ContextFacts {
        self.facts
    }

    pub fn sequence_count(&self) -> u32 {
        self.sequence_count
    }

    pub fn context_cells(&self) -> u32 {
        self.ctx.n_ctx()
    }

    /// The most tokens the runtime computes at once; a larger step is
    /// computed in pieces of this size.
    pub fn micro_batch_tokens(&self) -> u32 {
        self.ctx.n_ubatch()
    }

    pub fn vocabulary_size(&self) -> i32 {
        self.model.language_model.n_vocab()
    }

    /// The tokens of `text` as the model reads plain text, with its
    /// beginning-of-sequence token where the model uses one.
    pub fn tokens_of_text(&self, text: &str) -> Result<Vec<i32>, SharedStepError> {
        let tokens = self
            .model
            .language_model
            .str_to_token(text, AddBos::Always)?;
        Ok(tokens.into_iter().map(|token| token.0).collect())
    }

    /// Computes every entry in one step and returns, entry by entry, where
    /// the logits it wanted are, in the order of its tokens.
    pub fn run_step(
        &mut self,
        entries: &[StepEntry<'_>],
    ) -> Result<Vec<Vec<LogitsRow>>, SharedStepError> {
        self.batch.clear();
        let mut rows = Vec::with_capacity(entries.len());
        let mut tokens_in_batch: i32 = 0;
        for entry in entries {
            if entry.sequence >= self.sequence_count {
                return Err(SharedStepError::UnknownSequence {
                    sequence: entry.sequence,
                    sequence_count: self.sequence_count,
                });
            }
            if entry.tokens.is_empty() {
                return Err(SharedStepError::EmptyEntry {
                    sequence: entry.sequence,
                });
            }
            let sequence =
                i32::try_from(entry.sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
            let first_position = i32::try_from(entry.first_position)
                .map_err(|_| SharedStepError::PositionOutOfRange)?;
            let last_index = entry.tokens.len() - 1;
            let mut entry_rows = Vec::new();
            for (index, token) in entry.tokens.iter().enumerate() {
                let offset =
                    i32::try_from(index).map_err(|_| SharedStepError::PositionOutOfRange)?;
                let is_logits_token = match entry.logits {
                    LogitsWanted::None => false,
                    LogitsWanted::AfterLastToken => index == last_index,
                    LogitsWanted::AfterEveryToken => true,
                };
                self.batch.add(
                    LmToken::new(*token),
                    first_position + offset,
                    &[sequence],
                    is_logits_token,
                )?;
                if is_logits_token {
                    entry_rows.push(LogitsRow(tokens_in_batch));
                }
                tokens_in_batch += 1;
            }
            rows.push(entry_rows);
        }
        let step_lock = GLOBAL_INFERENCE_LOCK
            .lock()
            .map_err(|_| SharedStepError::LockPoisoned)?;
        let started_at = Instant::now();
        self.ctx.decode(&mut self.batch)?;
        let is_read_next =
            self.has_drafter() || rows.iter().any(|entry_rows| !entry_rows.is_empty());
        if is_read_next {
            // A GPU may still compute when the call returns, and the scores
            // are read next in any case. A drafter waits for the target too,
            // which must not count as the drafter's time.
            // SAFETY: the context is alive.
            unsafe { anet_lm_sys::lm_synchronize(self.ctx.as_ptr()) };
        }
        let target = started_at.elapsed().as_secs_f64();
        if let Some(drafter) = &mut self.drafter {
            let sequences: Vec<u32> = entries.iter().map(|entry| entry.sequence).collect();
            drafter.read_target_step(&self.batch, &sequences);
        }
        self.last_step = StepSeconds {
            target: self.last_step.target + target,
            feeding: self.last_step.feeding + started_at.elapsed().as_secs_f64() - target,
        };
        drop(step_lock);
        Ok(rows)
    }

    /// Starts the count of the time of one engine step, which may run the
    /// context several times.
    pub(crate) fn begin_step_clock(&mut self) {
        self.last_step = StepSeconds::default();
    }

    /// `seconds`, or none where a test takes every step to last as long.
    pub(crate) fn as_measured(&self, seconds: f64) -> f64 {
        #[cfg(test)]
        if self.fixed_step_seconds.is_some() {
            return 0.0;
        }
        seconds
    }

    /// The time of the last engine step, without the wait for another model.
    pub(crate) fn last_step_seconds(&self) -> StepSeconds {
        #[cfg(test)]
        if let Some(target) = self.fixed_step_seconds {
            return StepSeconds {
                target,
                feeding: 0.0,
            };
        }
        self.last_step
    }

    /// Takes every step to last `seconds`, and drafting to take no time, so
    /// a test does not depend on how busy the machine is.
    #[cfg(test)]
    pub(crate) fn take_steps_to_last(&mut self, seconds: f64) {
        self.fixed_step_seconds = Some(seconds);
    }

    /// Computes the tokens of a step one by one from here on, so that a
    /// test gets the same scores however many tokens a step reads.
    #[cfg(test)]
    pub(crate) fn compute_one_token_at_a_time(&mut self) {
        // A block drafter reads the context this frees, and a model with
        // recurrent layers needs the snapshots the new one does not keep.
        let drafter = self.model.drafter();
        assert!(drafter.is_none_or(|drafter| drafter.block_size().is_none()));
        assert_eq!(self.rollback_tokens(), 0);
        let one_by_one =
            Self::for_comparison(self.model, self.context_cells(), KvCacheType::F16, 1)
                .expect("the context of the test");
        self.ctx = one_by_one.ctx;
        self.facts = one_by_one.facts;
    }

    /// The rows of the last step that scores were asked for.
    #[cfg(test)]
    pub(crate) fn rows_of_last_step(&self) -> Vec<LogitsRow> {
        // SAFETY: the batch is alive and holds a flag for each of its
        // `n_tokens` tokens.
        let wanted = unsafe {
            let raw = &*self.batch.as_ptr();
            std::slice::from_raw_parts(raw.logits, raw.n_tokens.unsigned_abs() as usize)
        };
        (0..)
            .zip(wanted)
            .filter(|(_, is_wanted)| **is_wanted != 0)
            .map(|(index, _)| LogitsRow(index))
            .collect()
    }

    /// The tokens a sequence can be cut back by after a step, which the
    /// runtime kept recurrent-state snapshots for; 0 for a model without
    /// recurrent layers, which can be cut anywhere, and for one whose
    /// architecture keeps no snapshots.
    pub fn rollback_tokens(&self) -> u32 {
        // SAFETY: the context is alive.
        unsafe { anet_lm_sys::lm_n_rs_seq(self.ctx.as_ptr()) }
    }

    /// The most tokens the model's drafter drafts for the answer `sequence`
    /// computes, 0 where it may not draft (specs/0174, DRM-5).
    pub(crate) fn longest_draft_for(&self, sequence: u32) -> u32 {
        self.drafter
            .as_ref()
            .map_or(0, |drafter| drafter.longest_draft_for(sequence))
    }

    #[cfg(test)]
    pub(crate) fn drafter_drafts_for(&self, sequence: u32) -> bool {
        self.longest_draft_for(sequence) > 0
    }

    /// Starts the model's drafter beside the context, once everything the
    /// model itself needs is reserved (specs/0174, DRM-23 and DRM-24).
    pub(crate) fn start_drafter(
        &mut self,
        setting: &DrafterSetting,
    ) -> Result<(), InitWorkerError> {
        let slot = self.model.drafter_slot();
        self.drafter = slot
            .start(self.model, &self.ctx, setting)?
            .map(|drafter| GuardedDrafter::new(drafter, slot.clone(), self.sequence_count));
        Ok(())
    }

    /// Whether the model has a drafter that was not freed.
    pub(crate) fn has_drafter(&self) -> bool {
        self.drafter.as_ref().is_some_and(GuardedDrafter::is_loaded)
    }

    /// Frees the drafter and its weights until the model is loaded again.
    pub(crate) fn give_up_drafter(&mut self, reason: DrafterFreed) {
        if let Some(drafter) = &mut self.drafter {
            drafter.give_up(reason);
        }
    }

    /// Whether the drafter failed for the answer `sequence` computes.
    pub(crate) fn drafter_failed_for(&self, sequence: u32) -> bool {
        self.drafter
            .as_ref()
            .is_some_and(|drafter| drafter.failed_for(sequence))
    }

    /// Tells the drafter that `sequence` is given to an answer, for which
    /// it may have failed before a suspension.
    pub(crate) fn begin_answer(&mut self, sequence: u32, drafter_has_failed: bool) {
        if let Some(drafter) = &mut self.drafter {
            drafter.begin_answer(sequence, drafter_has_failed);
        }
    }

    /// Tells the drafter that the answer has left `sequence`.
    pub(crate) fn end_answer(&mut self, sequence: u32) {
        if let Some(drafter) = &mut self.drafter {
            drafter.end_answer(sequence);
        }
    }

    #[cfg(test)]
    pub(crate) fn replace_drafter(&mut self, drafter: Box<dyn crate::drafter_guard::Drafter>) {
        let drafter = crate::drafter::RunningDrafter::without_weights(drafter);
        let weights = crate::drafter_slot::DrafterSlot::default();
        self.drafter = Some(GuardedDrafter::new(drafter, weights, self.sequence_count));
    }

    /// The model's drafter's tokens for each request, from one pass
    /// (specs/0146, BDS-5); none where it has nothing to propose.
    pub(crate) fn draft_blocks(
        &mut self,
        requests: &[DraftRequest<'_>],
    ) -> Result<DraftedBlocks, SharedStepError> {
        let Some(drafter) = &mut self.drafter else {
            return Err(SharedStepError::Drafter(
                "the model carries no drafter".to_string(),
            ));
        };
        let step_lock = GLOBAL_INFERENCE_LOCK
            .lock()
            .map_err(|_| SharedStepError::LockPoisoned)?;
        let started_at = Instant::now();
        let blocks = drafter.draft(requests);
        let seconds = started_at.elapsed().as_secs_f64();
        drop(step_lock);
        Ok(DraftedBlocks {
            blocks,
            seconds: self.as_measured(seconds),
        })
    }

    /// The tokens of `text` the drafter has to read before it can draft for
    /// `sequence`, or `None` where it may not draft for it.
    pub(crate) fn unread_by_the_drafter(&mut self, sequence: u32, text: &[i32]) -> Option<u32> {
        self.drafter.as_mut()?.unread(sequence, text)
    }

    /// The tokens a text of `tokens` tokens can grow by while the drafter
    /// still drafts for it.
    pub(crate) fn drafter_room_after(&self, tokens: usize) -> u32 {
        self.drafter
            .as_ref()
            .map_or(0, |drafter| drafter.room_after(tokens))
    }

    /// Lets the drafter read parts of texts it has not read (specs/0174,
    /// DRM-9).
    pub(crate) fn catch_up_drafter(
        &mut self,
        parts: &[ReadPart<'_>],
    ) -> Result<CatchUp, SharedStepError> {
        let Some(drafter) = &mut self.drafter else {
            return Ok(CatchUp {
                seconds: 0.0,
                has_failed: true,
            });
        };
        let step_lock = GLOBAL_INFERENCE_LOCK
            .lock()
            .map_err(|_| SharedStepError::LockPoisoned)?;
        let started_at = Instant::now();
        let has_read = drafter.catch_up(parts);
        let seconds = started_at.elapsed().as_secs_f64();
        drop(step_lock);
        Ok(CatchUp {
            seconds: self.as_measured(seconds),
            has_failed: !has_read,
        })
    }

    /// The logits of an entry of the last step.
    pub fn logits(&self, row: LogitsRow) -> &[f32] {
        self.ctx.get_logits_ith(row.0)
    }

    pub(crate) fn model(&self) -> &'model Model {
        self.model
    }

    /// Chooses a token from the logits of an entry of the last step.
    pub(crate) fn select_token(
        &self,
        token_selector: &mut TokenSelector,
        row: LogitsRow,
    ) -> Result<SelectedToken, TokenSelectionError> {
        // Every score is looked at without an early end, which the compiler
        // turns into vector instructions.
        let holds_a_fault = self
            .logits(row)
            .iter()
            .fold(false, |found, score| found | score.is_nan());
        if holds_a_fault {
            return Err(TokenSelectionError::ScoresAreNotNumbers);
        }
        token_selector.select(&self.ctx, LogitsAt::Row(row.0))
    }

    /// Evaluates a media chunk into `sequence` from `first_position`, in
    /// steps of its own, and returns the position after it.
    pub(crate) fn read_media(
        &mut self,
        sequence: u32,
        first_position: u32,
        media: &MediaChunk,
    ) -> Result<u32, SharedStepError> {
        let (projector, _) = self
            .model
            .projector_context()
            .ok_or(SharedStepError::MediaWithoutProjector)?;
        let read_sequence = sequence;
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let first_position =
            i32::try_from(first_position).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let micro_batch =
            i32::try_from(self.ctx.n_ubatch()).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let step_lock = GLOBAL_INFERENCE_LOCK
            .lock()
            .map_err(|_| SharedStepError::LockPoisoned)?;
        let position_after = media.chunk().eval_single(
            projector,
            &self.ctx,
            first_position,
            sequence,
            micro_batch,
            false,
        )?;
        drop(step_lock);
        if let Some(drafter) = &mut self.drafter {
            drafter.cannot_follow(read_sequence, "it reads a medium");
        }
        u32::try_from(position_after).map_err(|_| SharedStepError::PositionOutOfRange)
    }

    /// Makes `to` hold the same cells as `from` up to `end_position`,
    /// without computing or copying them. Refused on a model with
    /// sliding-window layers: the runtime frees a cell outside its
    /// sequence's window only where one sequence holds it, so shared cells
    /// could fill the window layers (specs/0173, KVC-5).
    pub fn share_prefix(
        &mut self,
        from: u32,
        to: u32,
        end_position: u32,
    ) -> Result<(), SharedStepError> {
        if self.model.shape().has_window_layers() {
            return Err(SharedStepError::WindowCellsNotShared);
        }
        let source = i32::try_from(from).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let destination = i32::try_from(to).map_err(|_| SharedStepError::PositionOutOfRange)?;
        self.ctx
            .kv_cache_seq_cp(source, destination, Some(0), Some(end_position))?;
        if let Some(drafter) = &mut self.drafter {
            drafter.share_prefix(from, to, end_position);
        }
        Ok(())
    }

    /// The bytes `save_sequence` would copy for `sequence`.
    pub fn sequence_state_bytes(&self, sequence: u32) -> Result<u64, SharedStepError> {
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let bytes = self
            .ctx
            .state_seq_get_size_ext(sequence, LmStateSeqFlags::empty());
        Ok(bytes as u64)
    }

    /// Copies everything `sequence` holds out of the context (specs/0065,
    /// HPS-1).
    pub fn save_sequence(&self, sequence: u32) -> Result<SeqState, SharedStepError> {
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        Ok(self
            .ctx
            .state_seq_get(sequence, LmStateSeqFlags::empty())?)
    }

    /// As [`Self::save_sequence`], into `state`'s buffer, which keeps its
    /// allocation where it is large enough (specs/0077, EFM-13).
    pub fn save_sequence_into(
        &self,
        sequence: u32,
        state: &mut SeqState,
    ) -> Result<(), SharedStepError> {
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        self.ctx
            .state_seq_get_into(sequence, LmStateSeqFlags::empty(), state)?;
        Ok(())
    }

    /// The bytes `save_rewind_point_into` would copy for `sequence`.
    pub fn rewind_point_bytes(&self, sequence: u32) -> Result<u64, SharedStepError> {
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let bytes = self
            .ctx
            .state_seq_get_size_ext(sequence, LmStateSeqFlags::PARTIAL_ONLY);
        Ok(bytes as u64)
    }

    /// Copies out of the context the part of what `sequence` holds that
    /// cannot be cut at a position: the recurrent state, or the cells of
    /// the sliding-window layers (specs/0129, RPR-2). Put back over a
    /// later state of the same sequence with [`Self::restore_sequence`],
    /// it lets the sequence be cut after the position it was saved at.
    pub fn save_rewind_point_into(
        &self,
        sequence: u32,
        state: &mut SeqState,
    ) -> Result<(), SharedStepError> {
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        self.ctx
            .state_seq_get_into(sequence, LmStateSeqFlags::PARTIAL_ONLY, state)?;
        Ok(())
    }

    /// Puts a state `save_sequence` or `save_rewind_point_into` gave into
    /// `sequence`. A whole state replaces what the sequence holds; a
    /// rewind point replaces only the part it holds.
    pub fn restore_sequence(
        &mut self,
        state: &SeqState,
        sequence: u32,
    ) -> Result<(), SharedStepError> {
        if let Some(drafter) = &mut self.drafter {
            // The drafter read none of a restored sequence's positions.
            drafter.remove_from(sequence, 0);
        }
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        self.ctx.state_seq_set(state, sequence)?;
        Ok(())
    }

    /// Whether `sequence` still holds every cell that a token read at
    /// `position` attends to (specs/0063, PCH-5; specs/0173, KVC-5).
    ///
    /// The sliding-window layers hold little more than the window of each
    /// sequence. New tokens are written over cells that one sequence holds
    /// outside its window, and every earlier position of that sequence
    /// then leaves those layers. Continuing at a sequence's end is exact;
    /// continuing from a cut is exact only where the window before the cut
    /// was kept. A recurrent state is not asked about here:
    /// [`Self::remove_from`] refuses a cut it cannot follow.
    pub fn can_continue_at(&self, sequence: u32, position: u32) -> Result<bool, SharedStepError> {
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        // SAFETY: the context is alive, and the call only reads it.
        let first_position_held =
            unsafe { anet_lm_sys::lm_ext_attn_pos_min(self.ctx.as_ptr(), sequence) };
        let Ok(first_position_held) = u32::try_from(first_position_held) else {
            return Ok(false);
        };
        // The token at `position` is itself the last of its window.
        let earlier_in_window = self.model.shape().n_swa.saturating_sub(1);
        Ok(first_position_held <= position.saturating_sub(earlier_in_window))
    }

    /// Removes what `sequence` holds from `from_position` on.
    pub fn remove_from(
        &mut self,
        sequence: u32,
        from_position: u32,
    ) -> Result<(), SharedStepError> {
        let removed = self
            .ctx
            .clear_kv_cache_seq(Some(sequence), Some(from_position), None)?;
        if removed {
            if let Some(drafter) = &mut self.drafter {
                drafter.remove_from(sequence, from_position);
            }
            Ok(())
        } else {
            Err(SharedStepError::CannotCutSequence {
                sequence,
                from_position,
            })
        }
    }
}

/// Reserves what a context without flash attention stores beyond the
/// `planned_compute` bytes it was planned with, before its first step
/// (specs/0173, KVC-2). None where it was planned with the scores.
pub(crate) fn reserve_attention_scores(
    shape: &memory::ModelShape,
    budget: &std::sync::Arc<crate::budget::EngineBudget>,
    layout: &ContextLayout,
    planned_compute: u64,
) -> Result<Option<MemoryReservation>, InitWorkerError> {
    let with_scores = ContextLayout {
        flash_attention: FlashAttention::Off,
        ..*layout
    };
    let further_bytes = memory::context_memory(shape, &with_scores)?
        .compute
        .saturating_sub(planned_compute);
    if further_bytes == 0 {
        return Ok(None);
    }
    budget
        .reserve(
            memory::with_margin(further_bytes),
            "the attention scores of the context",
        )
        .map(Some)
        .map_err(InitWorkerError::FlashAttentionOff)
}

/// What a context made as `layout` says reserves of the budget with
/// `rollback_tokens` tokens that can be taken back (specs/0146, BDS-1).
pub(crate) fn context_reservation(
    shape: &memory::ModelShape,
    layout: &ContextLayout,
    rollback_tokens: u32,
) -> Result<u64, crate::errors::MemoryError> {
    let snapshot_bytes = if shape.recurrent_rollback_is_exact() {
        recurrent_snapshot_bytes(shape, layout.sequences.get(), rollback_tokens)
    } else {
        0
    };
    Ok(memory::context_memory(shape, layout)?
        .reservation()
        .saturating_add(snapshot_bytes))
}

/// The bytes the runtime keeps beside each recurrent layer's state for
/// `rollback_tokens` snapshots of every sequence (specs/0146, BDS-1).
pub(crate) fn recurrent_snapshot_bytes(
    shape: &memory::ModelShape,
    sequence_count: u32,
    rollback_tokens: u32,
) -> u64 {
    let recurrent_layers = (0..shape.n_layer)
        .filter(|layer| shape.is_recurrent(*layer))
        .count() as u64;
    let state_floats = shape.n_embd_r + shape.n_embd_s;
    recurrent_layers * state_floats * 4 * u64::from(sequence_count) * u64::from(rollback_tokens)
}

#[cfg(test)]
#[path = "constrained_answer_tests.rs"]
mod constrained_answer_tests;

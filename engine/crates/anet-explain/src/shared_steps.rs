//! A llama.cpp context that computes several sequences in one step and
//! lets them share the cells of a common prefix (specs/0063, SCH-2, SCH-3
//! and PCH-1). The global inference lock is held for one step at a time.

use std::num::NonZeroU32;

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::session::{LlamaStateSeqFlags, SeqState};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::AddBos;
use llama_cpp_2::token::LlamaToken;

use crate::budget::MemoryReservation;
use crate::errors::{InitWorkerError, SharedStepError, TokenSelectionError};
use crate::llm::{FlashAttention, Model, Placement, GLOBAL_INFERENCE_LOCK, LLAMA_BACKEND};
use crate::memory;
use crate::token_selection::{LogitsAt, SelectedToken, TokenSelector};
use crate::tokenizer::MediaChunk;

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

pub struct SharedStepContext<'model> {
    ctx: LlamaContext<'model>,
    batch: LlamaBatch<'model>,
    model: &'model Model,
    sequence_count: u32,
    // Returned to the budget when the context ends (specs/0004, CAP-4).
    _memory: MemoryReservation,
}

impl<'model> SharedStepContext<'model> {
    pub fn new(
        model: &'model Model,
        context_cells: u32,
        sequence_count: NonZeroU32,
    ) -> Result<Self, InitWorkerError> {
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
        let micro_batch = memory::runtime_ubatch(context_cells);
        let (plan, context_memory) = memory::plan_shared_context(
            context_cells,
            micro_batch,
            sequence_count,
            model.placement,
            model.shape(),
        )?;
        let memory = model
            .budget
            .reserve(context_memory.reservation(), "shared-step context")?;
        let parameters = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(plan.n_ctx))
            .with_n_batch(plan.n_ctx)
            .with_n_ubatch(plan.n_ubatch)
            .with_n_seq_max(sequence_count.get())
            .with_kv_unified(true)
            .with_flash_attention_policy(FlashAttention::for_placement(model.placement).policy())
            .with_n_threads(model.n_threads)
            .with_n_threads_batch(model.n_threads)
            .with_op_offload(matches!(model.placement, Placement::Gpu { .. }));
        let ctx = model
            .language_model
            .new_context(&LLAMA_BACKEND, parameters)?;
        let batch = LlamaBatch::new(ctx.n_ctx() as usize, 1);
        Ok(Self {
            ctx,
            batch,
            model,
            sequence_count: sequence_count.get(),
            _memory: memory,
        })
    }

    pub fn sequence_count(&self) -> u32 {
        self.sequence_count
    }

    pub fn context_cells(&self) -> u32 {
        self.ctx.n_ctx()
    }

    /// The most tokens llama.cpp computes at once; a larger step is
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
                    LlamaToken::new(*token),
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
        self.ctx.decode(&mut self.batch)?;
        drop(step_lock);
        Ok(rows)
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
        u32::try_from(position_after).map_err(|_| SharedStepError::PositionOutOfRange)
    }

    /// Makes `to` hold the same cells as `from` up to `end_position`,
    /// without computing or copying them.
    pub fn share_prefix(
        &mut self,
        from: u32,
        to: u32,
        end_position: u32,
    ) -> Result<(), SharedStepError> {
        let from = i32::try_from(from).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let to = i32::try_from(to).map_err(|_| SharedStepError::PositionOutOfRange)?;
        self.ctx
            .kv_cache_seq_cp(from, to, Some(0), Some(end_position))?;
        Ok(())
    }

    /// The bytes `save_sequence` would copy for `sequence`.
    pub fn sequence_state_bytes(&self, sequence: u32) -> Result<u64, SharedStepError> {
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let bytes = self
            .ctx
            .state_seq_get_size_ext(sequence, LlamaStateSeqFlags::empty());
        Ok(bytes as u64)
    }

    /// Copies everything `sequence` holds out of the context (specs/0065,
    /// HPS-1).
    pub fn save_sequence(&self, sequence: u32) -> Result<SeqState, SharedStepError> {
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        Ok(self
            .ctx
            .state_seq_get(sequence, LlamaStateSeqFlags::empty())?)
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
            .state_seq_get_into(sequence, LlamaStateSeqFlags::empty(), state)?;
        Ok(())
    }

    /// The bytes `save_rewind_point_into` would copy for `sequence`.
    pub fn rewind_point_bytes(&self, sequence: u32) -> Result<u64, SharedStepError> {
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let bytes = self
            .ctx
            .state_seq_get_size_ext(sequence, LlamaStateSeqFlags::PARTIAL_ONLY);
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
            .state_seq_get_into(sequence, LlamaStateSeqFlags::PARTIAL_ONLY, state)?;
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
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        self.ctx.state_seq_set(state, sequence)?;
        Ok(())
    }

    /// Whether `sequence` still holds every cell that a token read at
    /// `position` attends to (specs/0063, PCH-5).
    ///
    /// On a model with sliding-window layers llama.cpp keeps those layers'
    /// cells in a cache of their own and, even with the full window kept,
    /// writes new tokens over cells that only one sequence holds and that
    /// lie outside that sequence's window, then drops every earlier
    /// position of that sequence from that cache. A parked prefix can lose
    /// its early cells that way. Continuing at its end is still exact,
    /// since the window before the end is intact, but continuing from a
    /// cut inside it is not. The bound is the one llama.cpp's own server
    /// uses before it reuses a sequence.
    pub fn can_continue_at(&self, sequence: u32, position: u32) -> Result<bool, SharedStepError> {
        let sequence = i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let first_position_held = self.ctx.kv_cache_seq_pos_min(sequence);
        let Ok(first_position_held) = u32::try_from(first_position_held) else {
            return Ok(false);
        };
        let window = self.model.shape().n_swa;
        Ok(first_position_held <= position.saturating_sub(window))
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
            Ok(())
        } else {
            Err(SharedStepError::CannotCutSequence {
                sequence,
                from_position,
            })
        }
    }
}

#[cfg(test)]
#[path = "constrained_answer_tests.rs"]
mod constrained_answer_tests;

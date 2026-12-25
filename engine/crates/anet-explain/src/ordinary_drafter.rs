//! A small language model that drafts for a larger one (specs/0174, DRM-7).
//! It reads the text itself, so it follows an answer only once it has read
//! all of it.

use std::num::NonZeroU32;

use anet_lm::batch::LmBatch;
use anet_lm::context::params::{KvCacheType, LmContextParams};
use anet_lm::context::LmContext;
use anet_lm::token::LmToken;

use crate::budget::{EngineBudget, MemoryReservation};
use crate::context_facts::ContextFacts;
use crate::drafter::CONTEXT_CELLS_STEP;
use crate::drafter_guard::{DraftRequest, Drafter, ReadPart};
use crate::errors::{InitWorkerError, SharedStepError};
use crate::llm::{FlashAttention, Placement, LM_BACKEND};
use crate::memory::{self, ContextLayout, ModelShape, WindowCells};
use crate::shared_steps::reserve_attention_scores;

/// Small, so its buffers stay small beside the target's.
const MICRO_BATCH: u32 = 128;
/// The most tokens handed to the runtime in one call.
const BATCH: u32 = 512;

/// What a context for an ordinary drafter is made for.
pub(crate) struct OrdinaryDrafterSettings {
    pub(crate) target_cells: u32,
    pub(crate) sequence_count: NonZeroU32,
    pub(crate) longest_draft: u32,
    pub(crate) placement: Placement,
    pub(crate) n_threads: i32,
    /// The tokens of the target, which may be fewer than the drafter's.
    pub(crate) target_vocabulary: i32,
}

impl OrdinaryDrafterSettings {
    /// The context's layout. Its window layers keep every cell, so refused
    /// drafts can be cut without losing any that is still attended to. The
    /// drafts lie behind what the target holds, so a full target still
    /// leaves room for them. The runtime rounds the cells up, and what it
    /// takes has to be reserved.
    pub(crate) fn layout(&self) -> Result<ContextLayout, InitWorkerError> {
        let cells = self
            .longest_draft
            .checked_mul(self.sequence_count.get())
            .and_then(|drafts| drafts.checked_add(self.target_cells))
            .and_then(|cells| cells.checked_next_multiple_of(CONTEXT_CELLS_STEP))
            .ok_or_else(|| {
                InitWorkerError::Drafter("its context would be out of range".to_string())
            })?;
        Ok(ContextLayout {
            micro_batch: MICRO_BATCH,
            window_cells: WindowCells::WholeContext,
            ..ContextLayout::chat(
                cells,
                self.sequence_count,
                FlashAttention::for_placement(self.placement),
            )
        })
    }
}

pub(crate) struct OrdinaryDrafter<'model> {
    context: LmContext<'model>,
    batch: LmBatch<'static>,
    /// The tokens whose cells the context holds, for each sequence.
    held: Vec<Vec<i32>>,
    own_vocabulary: i32,
    target_vocabulary: i32,
    longest_draft: u32,
    trained_length: u32,
    _memory: MemoryReservation,
    _scores_memory: Option<MemoryReservation>,
}

/// A row to draw the next token from.
struct Drafting {
    request: usize,
    row: i32,
}

impl<'model> OrdinaryDrafter<'model> {
    pub(crate) fn new(
        model: &'model anet_lm::model::LmModel,
        shape: &ModelShape,
        settings: &OrdinaryDrafterSettings,
        budget: &std::sync::Arc<EngineBudget>,
    ) -> Result<Self, InitWorkerError> {
        let layout = settings.layout()?;
        let context_memory = memory::context_memory(shape, &layout)?;
        memory::check_cache_fits(&context_memory, layout.tokens, settings.placement)?;
        let memory = budget.reserve(context_memory.reservation(), "The drafter's context")?;
        let parameters = LmContextParams::default()
            .with_n_ctx(NonZeroU32::new(layout.tokens))
            .with_n_batch(BATCH)
            .with_n_ubatch(layout.micro_batch)
            .with_n_seq_max(layout.sequences.get())
            .with_kv_unified(true)
            .with_swa_full(true)
            .with_flash_attention_policy(layout.flash_attention.policy())
            .with_type_k(KvCacheType::F16)
            .with_type_v(KvCacheType::F16)
            .with_n_threads(settings.n_threads)
            .with_n_threads_batch(settings.n_threads)
            .with_op_offload(matches!(settings.placement, Placement::Gpu { .. }));
        let context = model.new_context(&LM_BACKEND, parameters)?;
        let scores_memory = if ContextFacts::of(&context).flash_attention {
            None
        } else {
            reserve_attention_scores(shape, budget, &layout, context_memory.compute)?
        };
        Ok(Self {
            context,
            batch: LmBatch::new(BATCH as usize, 1),
            held: vec![Vec::new(); layout.sequences.get() as usize],
            own_vocabulary: model.n_vocab(),
            target_vocabulary: settings.target_vocabulary,
            longest_draft: settings.longest_draft,
            trained_length: shape.context_length,
            _memory: memory,
            _scores_memory: scores_memory,
        })
    }

    fn held_by(&self, sequence: u32) -> Result<&Vec<i32>, SharedStepError> {
        self.held
            .get(sequence as usize)
            .ok_or(SharedStepError::PositionOutOfRange)
    }

    /// Cuts `sequence` back to what it shares with `text`, its last token
    /// left out so that there is one to read. Returns the tokens it holds.
    fn cut_to(&mut self, sequence: u32, text: &[i32]) -> Result<usize, SharedStepError> {
        let held = self.held_by(sequence)?;
        let shared = shared_tokens(held, text).min(text.len().saturating_sub(1));
        if shared < held.len() {
            self.remove_from(sequence, shared as u32)?;
        }
        Ok(shared)
    }

    fn add(
        &mut self,
        sequence: u32,
        token: i32,
        is_drawn_from: bool,
    ) -> Result<i32, SharedStepError> {
        let row = self.batch.n_tokens();
        let position = i32::try_from(self.held_by(sequence)?.len())
            .map_err(|_| SharedStepError::PositionOutOfRange)?;
        let runtime_sequence =
            i32::try_from(sequence).map_err(|_| SharedStepError::PositionOutOfRange)?;
        self.batch.add(
            LmToken::new(token),
            position,
            &[runtime_sequence],
            is_drawn_from,
        )?;
        self.held[sequence as usize].push(token);
        Ok(row)
    }

    fn compute(&mut self) -> Result<(), SharedStepError> {
        if self.batch.n_tokens() > 0 {
            self.context.decode(&mut self.batch)?;
        }
        Ok(())
    }

    /// Adds `tokens` to what `sequence` holds and computes every full batch.
    fn read(&mut self, sequence: u32, tokens: &[i32]) -> Result<(), SharedStepError> {
        for token in tokens {
            if self.batch.n_tokens().unsigned_abs() == BATCH {
                self.compute()?;
                self.batch.clear();
            }
            self.add(sequence, *token, false)?;
        }
        Ok(())
    }

    /// A GPU may still compute when a call returns, which would be counted
    /// as time of the next step.
    fn wait_for_the_device(&self) {
        // SAFETY: the context is alive.
        unsafe { anet_lm_sys::lm_synchronize(self.context.as_ptr()) };
    }

    fn most_likely_token(&self, row: i32) -> Result<i32, SharedStepError> {
        let scores = self.context.get_logits_ith(row);
        let mut best: Option<(usize, f32)> = None;
        for (token, score) in scores.iter().enumerate() {
            if score.is_nan() {
                return Err(SharedStepError::Drafter(
                    "its scores are not numbers".to_string(),
                ));
            }
            if best.is_none_or(|(_, highest)| *score > highest) {
                best = Some((token, *score));
            }
        }
        best.and_then(|(token, _)| i32::try_from(token).ok())
            .ok_or_else(|| SharedStepError::Drafter("it scored no token".to_string()))
    }
}

fn shared_tokens(held: &[i32], text: &[i32]) -> usize {
    held.iter()
        .zip(text)
        .take_while(|(held, wanted)| held == wanted)
        .count()
}

impl Drafter for OrdinaryDrafter<'_> {
    fn reads_the_text(&self) -> bool {
        true
    }

    fn read_target_step(
        &mut self,
        _batch: &LmBatch<'_>,
        _sequences: &[u32],
    ) -> Result<(), SharedStepError> {
        Ok(())
    }

    fn longest_draft(&self) -> u32 {
        self.longest_draft
    }

    fn longest_text(&self) -> u32 {
        self.trained_length.saturating_sub(self.longest_draft)
    }

    /// Cuts what it holds back to the text first. A refused cut then fails
    /// this answer alone, not every answer of the next pass.
    fn unread(&mut self, sequence: u32, text: &[i32]) -> Result<u32, SharedStepError> {
        // Some architectures look each position up in a table of the length
        // they were trained on, and the runtime ends the process past it.
        if text.len() > self.longest_text() as usize {
            return Err(SharedStepError::DrafterTextTooLong {
                tokens: text.len(),
                trained: self.trained_length,
            });
        }
        let shared = self.cut_to(sequence, text)?;
        let unread = &text[shared..];
        if let Some(token) = unread
            .iter()
            .find(|token| !(0..self.own_vocabulary).contains(token))
        {
            return Err(SharedStepError::DrafterCannotRead { token: *token });
        }
        u32::try_from(unread.len()).map_err(|_| SharedStepError::PositionOutOfRange)
    }

    fn catch_up(&mut self, parts: &[ReadPart<'_>]) -> Result<(), SharedStepError> {
        self.batch.clear();
        for part in parts {
            let shared = self.cut_to(part.sequence, part.text)?;
            let newest = part.text.len().saturating_sub(1);
            let end = newest.min(shared + part.tokens as usize);
            self.read(part.sequence, &part.text[shared..end])?;
        }
        self.compute()?;
        self.wait_for_the_device();
        Ok(())
    }

    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> Result<Vec<Vec<i32>>, SharedStepError> {
        let mut drafts = vec![Vec::new(); requests.len()];
        self.batch.clear();
        let mut drafting = Vec::new();
        // The tokens before each newest one are read first, so that no
        // batch is computed while a row to draw from is still in it.
        let mut newest = Vec::new();
        for request in requests {
            let shared = self.cut_to(request.sequence, request.text)?;
            let Some((last, before)) = request.text.split_last() else {
                return Err(SharedStepError::Drafter("it was given no text".to_string()));
            };
            self.read(request.sequence, &before[shared..])?;
            newest.push(*last);
        }
        if self.batch.n_tokens().unsigned_abs() as usize + requests.len() > BATCH as usize {
            self.compute()?;
            self.batch.clear();
        }
        for (index, (request, last)) in requests.iter().zip(newest).enumerate() {
            let row = self.add(request.sequence, last, true)?;
            drafting.push(Drafting {
                request: index,
                row,
            });
        }
        while !drafting.is_empty() {
            self.compute()?;
            let mut drawn = Vec::with_capacity(drafting.len());
            for position in &drafting {
                drawn.push((position.request, self.most_likely_token(position.row)?));
            }
            self.batch.clear();
            drafting.clear();
            for (index, token) in drawn {
                if token >= self.target_vocabulary {
                    continue;
                }
                drafts[index].push(token);
                let request = &requests[index];
                if (drafts[index].len() as u32) < request.length {
                    let row = self.add(request.sequence, token, true)?;
                    drafting.push(Drafting {
                        request: index,
                        row,
                    });
                }
            }
        }
        Ok(drafts)
    }

    fn remove_from(&mut self, sequence: u32, from_position: u32) -> Result<(), SharedStepError> {
        let removed = self
            .context
            .clear_kv_cache_seq(Some(sequence), Some(from_position), None)?;
        if !removed {
            return Err(SharedStepError::Drafter(format!(
                "its cache of sequence {sequence} could not be cut at {from_position}"
            )));
        }
        if let Some(held) = self.held.get_mut(sequence as usize) {
            held.truncate(from_position as usize);
        }
        Ok(())
    }

    fn share_prefix(
        &mut self,
        from: u32,
        to: u32,
        end_position: u32,
    ) -> Result<(), SharedStepError> {
        let shared: Vec<i32> = self
            .held_by(from)?
            .iter()
            .take(end_position as usize)
            .copied()
            .collect();
        self.remove_from(to, 0)?;
        let runtime_from = i32::try_from(from).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let runtime_to = i32::try_from(to).map_err(|_| SharedStepError::PositionOutOfRange)?;
        let end = u32::try_from(shared.len()).map_err(|_| SharedStepError::PositionOutOfRange)?;
        self.context
            .kv_cache_seq_cp(runtime_from, runtime_to, Some(0), Some(end))?;
        self.held[to as usize] = shared;
        Ok(())
    }
}

#[cfg(test)]
#[path = "ordinary_drafter_tests.rs"]
mod tests;

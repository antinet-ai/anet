//! Keeps a drafter that fails from costing an answer more than its drafts
//! (specs/0174, DRM-5, DRM-6, DRM-11 and DRM-41).

use anet_lm::batch::LmBatch;
use tracing::{info, warn};

use crate::drafter::RunningDrafter;
use crate::drafter_slot::{DrafterFreed, DrafterSlot};
use crate::errors::SharedStepError;

/// A model beside the target that proposes an answer's next tokens.
pub(crate) trait Drafter {
    /// Reads what the target just computed for `sequences`, where the
    /// drafter works from that. The batch may hold others too, which the
    /// drafter must pass over.
    fn read_target_step(
        &mut self,
        batch: &LmBatch<'_>,
        sequences: &[u32],
    ) -> Result<(), SharedStepError>;

    /// The most tokens it proposes for one request.
    fn longest_draft(&self) -> u32;

    /// What its context holds of the engine's budget.
    fn reserved_bytes(&self) -> u64;

    /// The tokens of the longest text it drafts for.
    fn longest_text(&self) -> u32 {
        u32::MAX
    }

    /// The tokens proposed for each request, none where it has no proposal.
    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> Result<Vec<Vec<i32>>, SharedStepError>;

    /// Whether it reads the text itself, and not what the target computed.
    fn reads_the_text(&self) -> bool {
        false
    }

    /// The tokens of `text` it has not read for `sequence`.
    fn unread(&mut self, _sequence: u32, _text: &[i32]) -> Result<u32, SharedStepError> {
        Ok(0)
    }

    /// Reads parts of texts it has not read, without drafting.
    fn catch_up(&mut self, _parts: &[ReadPart<'_>]) -> Result<(), SharedStepError> {
        Ok(())
    }

    /// Removes what the drafter holds of `sequence` from `from_position` on.
    fn remove_from(&mut self, sequence: u32, from_position: u32) -> Result<(), SharedStepError>;

    /// Makes `to` hold what the drafter holds of `from` up to
    /// `end_position`.
    fn share_prefix(
        &mut self,
        from: u32,
        to: u32,
        end_position: u32,
    ) -> Result<(), SharedStepError>;
}

/// One sequence that wants tokens drafted at its next position.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DraftRequest<'text> {
    pub sequence: u32,
    /// The position of `last_token`, which the target has not read yet.
    pub next_position: u32,
    pub last_token: i32,
    /// The prompt and the answer up to `last_token`, by position.
    pub text: &'text [i32],
    /// The most tokens wanted.
    pub length: u32,
}

/// What a drafter that reads the text itself is to read for a sequence.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadPart<'text> {
    pub sequence: u32,
    pub text: &'text [i32],
    /// How many of the tokens it has not read. The newest token is left for
    /// the drafting pass.
    pub tokens: u32,
}

/// The answers in a row whose passes fail before the drafter is given up.
const FAILED_ANSWERS_BEFORE_FREEING: u32 = 3;

/// How the drafter's passes went for the answer a sequence computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Passes {
    None,
    Worked,
    Failed,
}

#[derive(Debug, Clone, Copy)]
struct GuardedSequence {
    passes: Passes,
    /// Whether the drafter still holds cells it refused to clear.
    holds_old_cells: bool,
}

/// A drafter whose errors end here: each is logged and stops the drafting
/// for the answers it hit, and those answers go on.
pub(crate) struct GuardedDrafter {
    /// `None` once it was freed.
    drafter: Option<RunningDrafter>,
    /// Where the model keeps the weights, which go with the drafter.
    weights: DrafterSlot,
    sequences: Vec<GuardedSequence>,
    failed_answers_in_a_row: u32,
}

impl GuardedDrafter {
    pub(crate) fn new(drafter: RunningDrafter, weights: DrafterSlot, sequence_count: u32) -> Self {
        let untouched = GuardedSequence {
            passes: Passes::None,
            holds_old_cells: false,
        };
        Self {
            drafter: Some(drafter),
            weights,
            sequences: vec![untouched; sequence_count as usize],
            failed_answers_in_a_row: 0,
        }
    }

    /// Whether the drafter was not freed.
    pub(crate) fn is_loaded(&self) -> bool {
        self.drafter.is_some()
    }

    /// Whether the drafter may draft for the answer `sequence` computes.
    pub(crate) fn drafts_for(&self, sequence: u32) -> bool {
        self.drafter.is_some()
            && self
                .sequences
                .get(sequence as usize)
                .is_some_and(|state| state.passes != Passes::Failed && !state.holds_old_cells)
    }

    /// The most tokens it drafts for the answer `sequence` computes, 0 where
    /// it may not draft.
    pub(crate) fn longest_draft_for(&self, sequence: u32) -> u32 {
        match &self.drafter {
            Some(drafter) if self.drafts_for(sequence) => drafter.longest_draft(),
            _ => 0,
        }
    }

    /// The tokens a text of `tokens` tokens can grow by before the drafter
    /// stops following it.
    pub(crate) fn room_after(&self, tokens: usize) -> u32 {
        let longest = self
            .drafter
            .as_ref()
            .map_or(0, |drafter| drafter.longest_text());
        longest.saturating_sub(u32::try_from(tokens).unwrap_or(u32::MAX))
    }

    /// Frees the drafter with its weights, for `reason`. Returns whether
    /// there was one.
    pub(crate) fn give_up(&mut self, reason: DrafterFreed) {
        if self.drafter.take().is_some() {
            info!(reason = reason.as_str(), "Freed the drafter");
            self.weights.free(reason);
        }
    }

    pub(crate) fn failed_for(&self, sequence: u32) -> bool {
        self.sequences
            .get(sequence as usize)
            .is_some_and(|state| state.passes == Passes::Failed)
    }

    /// Takes note that `sequence` now computes another answer, or one that
    /// goes on after a suspension. `has_failed` says that the drafter
    /// failed for that answer before.
    pub(crate) fn begin_answer(&mut self, sequence: u32, has_failed: bool) {
        let Some(state) = self.sequences.get_mut(sequence as usize) else {
            return;
        };
        state.passes = if has_failed {
            Passes::Failed
        } else {
            Passes::None
        };
        if state.holds_old_cells {
            self.clear(sequence);
        }
    }

    /// Takes note that the answer has left `sequence`, whose cells were
    /// cleared.
    pub(crate) fn end_answer(&mut self, sequence: u32) {
        let Some(state) = self.sequences.get_mut(sequence as usize) else {
            return;
        };
        if state.passes == Passes::Worked {
            self.failed_answers_in_a_row = 0;
        }
        state.passes = Passes::None;
    }

    /// Ends the drafting for the answer `sequence` computes, which holds
    /// something the drafter cannot read. No pass failed.
    pub(crate) fn cannot_follow(&mut self, sequence: u32, cause: &str) {
        if !self.drafts_for(sequence) {
            return;
        }
        info!(sequence, "The drafter does not follow this answer: {cause}");
        if let Some(state) = self.sequences.get_mut(sequence as usize) {
            state.passes = Passes::Failed;
        }
        self.clear(sequence);
    }

    /// Lets the drafter read what the target computed for `sequences`. One
    /// it no longer drafts for is left out: read in some steps and not in
    /// others, it would leave a gap that fails the step of every answer.
    pub(crate) fn read_target_step(&mut self, batch: &LmBatch<'_>, sequences: &[u32]) {
        let followed: Vec<u32> = sequences
            .iter()
            .copied()
            .filter(|sequence| self.drafts_for(*sequence))
            .collect();
        if followed.is_empty() {
            return;
        }
        let Some(drafter) = &mut self.drafter else {
            return;
        };
        if drafter.reads_the_text() {
            return;
        }
        let read = drafter.read_target_step(batch, &followed);
        self.take_note(&followed, read);
    }

    /// The tokens of `text` the drafter has to read before it can draft for
    /// `sequence`, or `None` where it may not draft for it. A text with an
    /// image, a sound or a token it does not know is one it cannot follow.
    pub(crate) fn unread(&mut self, sequence: u32, text: &[i32]) -> Option<u32> {
        if !self.drafts_for(sequence) {
            return None;
        }
        match self.drafter.as_mut()?.unread(sequence, text) {
            Ok(unread) => Some(unread),
            Err(
                error @ (SharedStepError::DrafterCannotRead { .. }
                | SharedStepError::DrafterTextTooLong { .. }),
            ) => {
                self.cannot_follow(sequence, &error.to_string());
                None
            }
            Err(error) => {
                self.note_failure(&[sequence], &error);
                None
            }
        }
    }

    /// Returns whether the drafter read them.
    pub(crate) fn catch_up(&mut self, parts: &[ReadPart<'_>]) -> bool {
        let Some(drafter) = &mut self.drafter else {
            return false;
        };
        let sequences: Vec<u32> = parts.iter().map(|part| part.sequence).collect();
        let read = drafter.catch_up(parts);
        let has_read = read.is_ok();
        self.take_note(&sequences, read);
        has_read
    }

    /// The drafts of one pass, none for any request where the pass failed.
    pub(crate) fn draft(&mut self, requests: &[DraftRequest<'_>]) -> Vec<Vec<i32>> {
        let nothing = vec![Vec::new(); requests.len()];
        let Some(drafter) = &mut self.drafter else {
            return nothing;
        };
        let sequences: Vec<u32> = requests.iter().map(|request| request.sequence).collect();
        match drafter.draft(requests) {
            Ok(drafts) => {
                self.take_note(&sequences, Ok(()));
                drafts
            }
            Err(error) => {
                self.take_note(&sequences, Err(error));
                nothing
            }
        }
    }

    pub(crate) fn remove_from(&mut self, sequence: u32, from_position: u32) {
        if from_position == 0 {
            self.clear(sequence);
            return;
        }
        let Some(drafter) = &mut self.drafter else {
            return;
        };
        if let Err(error) = drafter.remove_from(sequence, from_position) {
            self.note_failure(&[sequence], &error);
        }
    }

    pub(crate) fn share_prefix(&mut self, from: u32, to: u32, end_position: u32) {
        let Some(drafter) = &mut self.drafter else {
            return;
        };
        if let Err(error) = drafter.share_prefix(from, to, end_position) {
            self.note_failure(&[to], &error);
        }
    }

    /// Empties what the drafter holds of `sequence`. How its passes went
    /// stays known until the next answer begins there.
    fn clear(&mut self, sequence: u32) {
        let Some(drafter) = &mut self.drafter else {
            return;
        };
        let cleared = drafter.remove_from(sequence, 0);
        let Some(state) = self.sequences.get_mut(sequence as usize) else {
            return;
        };
        match cleared {
            Ok(()) => {
                state.holds_old_cells = false;
            }
            Err(error) => {
                state.holds_old_cells = true;
                self.count_failure(&[sequence], &error);
            }
        }
    }

    fn take_note(&mut self, sequences: &[u32], pass: Result<(), SharedStepError>) {
        match pass {
            Ok(()) => {
                for sequence in sequences {
                    if let Some(state) = self.sequences.get_mut(*sequence as usize) {
                        if state.passes == Passes::None {
                            state.passes = Passes::Worked;
                        }
                    }
                }
            }
            Err(error) => self.note_failure(sequences, &error),
        }
    }

    /// Stops the drafting for the answers of `sequences` and empties what
    /// the drafter holds of them.
    fn note_failure(&mut self, sequences: &[u32], error: &SharedStepError) {
        self.count_failure(sequences, error);
        for sequence in sequences {
            let Some(drafter) = &mut self.drafter else {
                return;
            };
            let cleared = drafter.remove_from(*sequence, 0);
            if let Some(state) = self.sequences.get_mut(*sequence as usize) {
                state.holds_old_cells = cleared.is_err();
            }
            if let Err(error) = cleared {
                warn!(sequence, "The drafter could not be cleared: {error}");
            }
        }
    }

    fn count_failure(&mut self, sequences: &[u32], error: &SharedStepError) {
        let mut is_new = false;
        for sequence in sequences {
            if let Some(state) = self.sequences.get_mut(*sequence as usize) {
                is_new |= state.passes != Passes::Failed;
                state.passes = Passes::Failed;
            }
        }
        warn!(
            ?sequences,
            "The drafter failed, and these answers go on without it: {error}"
        );
        if !is_new {
            return;
        }
        self.failed_answers_in_a_row += 1;
        if self.failed_answers_in_a_row >= FAILED_ANSWERS_BEFORE_FREEING {
            warn!("The drafter failed for {FAILED_ANSWERS_BEFORE_FREEING} answers in a row and is freed until the model is loaded again");
            self.give_up(DrafterFreed::FailedRepeatedly);
        }
    }
}

#[cfg(test)]
#[path = "drafter_guard_tests.rs"]
mod tests;

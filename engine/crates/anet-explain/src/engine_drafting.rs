//! What a step drafts for its answers and what the engine learns from it
//! (specs/0174, DRM-8, DRM-9, DRM-13 to DRM-18, DRM-42 and DRM-48 to
//! DRM-51).

use std::time::Instant;

use anet_engine::{
    AnswerEnding, DraftCaller, DraftChance, DraftSource, DraftedStep, DraftedTurn, DrafterReading,
    PlannedDraft, ReadingChance, RequestId,
};
use anet_lm::token::LmToken;
use tracing::{info, warn};

use super::{EntryRead, RunEntry};
use crate::drafter_guard::{DraftRequest, ReadPart};
use crate::drafter_slot::DrafterFreed;
use crate::drafting_report::DraftingReport;
use crate::engine_request::ActiveRequest;
use crate::engine_thread::EngineThread;
use crate::errors::SharedStepError;

/// A drafter that reads the text itself reads this many tokens more than the
/// longest draft as a part of its pass, and any more before it (DRM-42).
const READ_IN_THE_PASS_BEYOND_A_DRAFT: u32 = 2;

/// What was drafted for an answer in one step.
pub(super) struct AnswerDraft {
    /// The most tokens the step's plan and the answer's rules leave room
    /// for.
    most: u32,
    planned: PlannedDraft,
    proposed: Vec<i32>,
    judging_seconds: f64,
}

impl AnswerDraft {
    pub(super) fn none_yet(most: u32) -> Self {
        Self {
            most,
            planned: PlannedDraft::NONE,
            proposed: Vec::new(),
            judging_seconds: 0.0,
        }
    }

    pub(super) fn is_from_the_drafter(&self) -> bool {
        self.planned.source == Some(DraftSource::Drafter)
    }

    /// What the tuner learns of the turn. The first token left out before
    /// the target read it is a miss, unless the model then chose it.
    fn turn(&self, request: RequestId, drafted: u32, read: &EntryRead) -> DraftedTurn {
        let first_left_out = self.proposed.get(drafted as usize).copied();
        let was_right = read.accepted_drafts == drafted
            && first_left_out.is_some()
            && first_left_out == read.last_choice;
        DraftedTurn {
            request,
            planned: self.planned,
            proposed: if was_right {
                drafted
            } else {
                self.proposed.len() as u32
            },
            drafted,
            accepted: read.accepted_drafts,
            judging_seconds: self.judging_seconds,
        }
    }
}

/// How far the drafter is behind an answer.
struct Behind {
    unread: u32,
    longest_draft: u32,
}

impl Behind {
    fn is_too_far_to_draft(&self) -> bool {
        self.unread > self.longest_draft + READ_IN_THE_PASS_BEYOND_A_DRAFT
    }
}

impl EngineThread<'_> {
    pub(in crate::engine_thread) fn add_active(&mut self, id: RequestId, request: ActiveRequest) {
        self.draft_tuner.begin_answer(
            id,
            DraftCaller {
                principal: request.owner.clone(),
                completes_text: self.completions.contains(&id),
            },
        );
        self.active.insert(id, request);
    }

    pub(in crate::engine_thread) fn remove_active(
        &mut self,
        id: RequestId,
        ending: AnswerEnding,
    ) -> Option<ActiveRequest> {
        self.draft_tuner.end_answer(id, ending);
        let request = self.active.remove(&id)?;
        self.finished_drafts.add(request.drafts);
        let refused_calls = request.token_selector.refused_calls();
        if refused_calls > 0 {
            info!(
                request = id.0,
                refused_calls, "An answer without tools tried to call one"
            );
        }
        self.report_drafting();
        Some(request)
    }

    /// Adds to each answer's entry the tokens drafted for it, all chosen
    /// together. Returns the seconds of the drafter's pass.
    pub(super) fn add_drafts(
        &mut self,
        entries: &mut [RunEntry],
        reads_a_prompt: bool,
        most_drafter_reading: u32,
    ) -> Result<f64, SharedStepError> {
        self.let_the_drafter_catch_up(entries, most_drafter_reading)?;
        let mut chances = Vec::new();
        let mut copies = Vec::new();
        for entry in entries.iter() {
            let Some(draft) = &entry.draft else {
                continue;
            };
            let copy = match self.active.get(&entry.request) {
                Some(request) => request.draft(draft.most),
                None => Vec::new(),
            };
            let from_drafter = match self.behind_the_answer(entry) {
                Some(behind) if !behind.is_too_far_to_draft() => {
                    draft.most.min(behind.longest_draft)
                }
                _ => 0,
            };
            chances.push(DraftChance {
                request: entry.request,
                from_context: copy.len() as u32,
                from_drafter,
            });
            copies.push(copy);
        }
        let planned = self.draft_tuner.plan(&chances, reads_a_prompt);

        let drafts = entries.iter_mut().filter_map(|entry| entry.draft.as_mut());
        for ((draft, planned), mut copy) in drafts.zip(planned).zip(copies) {
            draft.planned = planned;
            if planned.source == Some(DraftSource::Context) {
                copy.truncate(planned.length as usize);
                draft.proposed = copy;
            }
        }
        let seconds = self.ask_the_drafter(entries)?;
        for entry in entries.iter_mut() {
            let Some(draft) = &mut entry.draft else {
                continue;
            };
            let started_at = Instant::now();
            let standing = self.drafts_that_stand(entry.request, &draft.proposed);
            draft.judging_seconds = self.context.as_measured(started_at.elapsed().as_secs_f64());
            entry.tokens.extend_from_slice(&draft.proposed[..standing]);
        }
        Ok(seconds)
    }

    /// How much of the text of an entry's answer the drafter has not read,
    /// or `None` where it may not draft for the answer.
    fn behind_the_answer(&mut self, entry: &RunEntry) -> Option<Behind> {
        let request = self.active.get(&entry.request)?;
        let unread = self
            .context
            .unread_by_the_drafter(entry.sequence, request.tokens_so_far())?;
        Some(Behind {
            unread,
            longest_draft: self.context.longest_draft_for(entry.sequence),
        })
    }

    /// Lets a drafter that reads the text itself read at most `most_tokens`
    /// tokens of answers it is too far behind to draft for, where that is
    /// expected to pay (DRM-8, DRM-9 and DRM-42).
    fn let_the_drafter_catch_up(
        &mut self,
        entries: &[RunEntry],
        most_tokens: u32,
    ) -> Result<(), SharedStepError> {
        if !self.context.has_drafter() {
            return Ok(());
        }
        let mut answers = Vec::new();
        let mut chances = Vec::new();
        let mut sequences = Vec::new();
        for entry in entries {
            let Some(draft) = &entry.draft else {
                continue;
            };
            answers.push(entry.request);
            if draft.most == 0 {
                continue;
            }
            let behind = self.behind_the_answer(entry);
            let Some(behind) = behind.filter(Behind::is_too_far_to_draft) else {
                continue;
            };
            let Some(request) = self.active.get(&entry.request) else {
                continue;
            };
            chances.push(ReadingChance {
                request: entry.request,
                unread: behind.unread - 1,
                tokens_left: request.answer_tokens_left.min(
                    self.context
                        .drafter_room_after(request.tokens_so_far().len()),
                ),
            });
            sequences.push(entry.sequence);
        }
        let planned = self
            .draft_tuner
            .plan_reading(&answers, &chances, most_tokens);
        let mut parts = Vec::new();
        let mut tokens_read = Vec::new();
        for ((chance, sequence), tokens) in chances.iter().zip(sequences).zip(planned) {
            let Some(request) = self.active.get(&chance.request).filter(|_| tokens > 0) else {
                continue;
            };
            parts.push(ReadPart {
                sequence,
                text: request.tokens_so_far(),
                tokens,
            });
            tokens_read.push((chance.request, tokens));
        }
        if parts.is_empty() {
            return Ok(());
        }
        let caught_up = self.context.catch_up_drafter(&parts)?;
        self.draft_tuner.record_reading(
            &answers,
            &DrafterReading {
                parts: &tokens_read,
                seconds: caught_up.seconds,
                has_failed: caught_up.has_failed,
            },
        );
        Ok(())
    }

    /// Drafts in one pass for every answer whose draft is to come from the
    /// drafter.
    fn ask_the_drafter(&mut self, entries: &mut [RunEntry]) -> Result<f64, SharedStepError> {
        let mut requests = Vec::new();
        let mut asking = Vec::new();
        for entry in entries.iter_mut() {
            let Some(draft) = &mut entry.draft else {
                continue;
            };
            if !draft.is_from_the_drafter() {
                continue;
            }
            requests.push(DraftRequest {
                sequence: entry.sequence,
                next_position: entry.first_position,
                last_token: entry.tokens[0],
                text: self
                    .active
                    .get(&entry.request)
                    .map_or(&[], |request| request.tokens_so_far()),
                length: draft.planned.length,
            });
            asking.push(draft);
        }
        if requests.is_empty() {
            return Ok(0.0);
        }
        let drafted = self.context.draft_blocks(&requests)?;
        for (draft, mut block) in asking.into_iter().zip(drafted.blocks) {
            block.truncate(draft.planned.length as usize);
            draft.proposed = block;
        }
        Ok(drafted.seconds)
    }

    /// How many of `drafts` the answer's own rules let stand: those before
    /// the first that ends the answer (specs/0174, DRM-3 and DRM-40) and
    /// before the first its grammar refuses (DRM-2).
    fn drafts_that_stand(&mut self, id: RequestId, drafts: &[i32]) -> usize {
        let Some(request) = self.active.get_mut(&id) else {
            return 0;
        };
        let language_model = &self.context.model().language_model;
        let vocabulary = 0..language_model.n_vocab();
        let is_completion = self.completions.contains(&id);
        let going_on: Vec<LmToken> = drafts
            .iter()
            .take_while(|token| vocabulary.contains(token))
            .map(|token| LmToken(*token))
            .take_while(|token| {
                !language_model.is_eog_token(*token)
                    && !(is_completion && self.infill_marks.tokens().contains(token))
            })
            .collect();
        if going_on.is_empty() {
            return 0;
        }
        match request.token_selector.drafts_that_stand(&going_on) {
            Ok(standing) => standing,
            Err(error) => {
                // Where the rules themselves are at fault, the choice of the
                // next token reports it to the caller.
                warn!(
                    request = id.0,
                    "A draft could not be judged, so the answer goes on without any: {error}"
                );
                request.drafts_cannot_be_judged = true;
                0
            }
        }
    }

    /// Tells the tuner how the step went and frees a drafter that helps
    /// nobody (DRM-17). `reads` holds what became of each entry.
    pub(super) fn learn_from_step(
        &mut self,
        entries: &[RunEntry],
        reads: &[EntryRead],
        drafting_seconds: f64,
        reads_a_prompt: bool,
    ) {
        let turns: Vec<DraftedTurn> = entries
            .iter()
            .zip(reads)
            .filter_map(|(entry, read)| {
                let drafted = entry.tokens.len() as u32 - 1;
                let draft = entry.draft.as_ref()?;
                Some(draft.turn(entry.request, drafted, read))
            })
            .collect();
        let prompt_parts: Vec<(RequestId, u32)> = entries
            .iter()
            .filter(|entry| entry.draft.is_none())
            .map(|entry| {
                let tokens = entry.read_before_a_stop + entry.tokens.len() as u32;
                (entry.request, tokens)
            })
            .collect();
        let step = self.context.last_step_seconds();
        self.draft_tuner.record(&DraftedStep {
            turns: &turns,
            prompt_parts: &prompt_parts,
            target_seconds: step.target,
            drafting_seconds,
            feeding_seconds: step.feeding,
            read_a_prompt: reads_a_prompt,
        });
        if self.draft_tuner.drafter_helps_nobody() {
            self.context.give_up_drafter(DrafterFreed::HelpedNobody);
        }
        if !self.context.has_drafter() {
            self.draft_tuner.note_drafter_is_gone();
        }
        self.report_drafting();
    }

    /// Lets the engine's handle tell how drafting stands (DRM-26).
    pub(in crate::engine_thread) fn report_drafting(&self) {
        if !self.drafts_answers {
            return;
        }
        let states = self.draft_tuner.states();
        self.drafting
            .publish(DraftingReport::new(self.finished_drafts, states));
    }

    /// Frees the drafter for another model (DRM-24).
    pub(in crate::engine_thread) fn free_drafter_for_room(&mut self) {
        self.context
            .give_up_drafter(DrafterFreed::RoomForAnotherModel);
        self.draft_tuner.note_drafter_is_gone();
        self.report_drafting();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUEST: RequestId = RequestId(1);

    /// The tokens a source counts as having proposed, where `standing` of
    /// `proposed` were read and `accepted` of them agreed with the model,
    /// which then chose `last_choice`.
    fn counted(proposed: &[i32], standing: u32, accepted: u32, last_choice: i32) -> u32 {
        let draft = AnswerDraft {
            proposed: proposed.to_vec(),
            ..AnswerDraft::none_yet(4)
        };
        let read = EntryRead {
            accepted_drafts: accepted,
            last_choice: Some(last_choice),
            end: None,
        };
        let turn = draft.turn(REQUEST, standing, &read);
        assert_eq!((turn.drafted, turn.accepted), (standing, accepted));
        turn.proposed
    }

    #[test]
    fn a_token_left_out_is_a_miss_unless_the_model_then_chose_it() {
        assert_eq!(counted(&[5, 6, 7], 3, 3, 8), 3);
        assert_eq!(counted(&[5, 6, 7], 1, 1, 9), 3, "the second was wrong");
        assert_eq!(counted(&[5, 6, 7], 1, 1, 6), 1, "the second was right");
        assert_eq!(counted(&[5, 6, 7], 0, 0, 9), 3);
        assert_eq!(counted(&[5, 6, 7], 0, 0, 5), 0);
        assert_eq!(
            counted(&[5, 6, 7], 1, 0, 6),
            3,
            "the choice was for the place before it"
        );
        assert_eq!(counted(&[], 0, 0, 9), 0);
    }
}

//! What a step drafts for its answers and what the engine learns from it
//! (specs/0174, DRM-13 to DRM-18, DRM-48 and DRM-50).

use std::time::Instant;

use anet_engine::{
    DraftCaller, DraftChance, DraftSource, DraftedStep, DraftedTurn, PlannedDraft, RequestId,
};
use anet_lm::token::LmToken;
use tracing::warn;

use super::{EntryRead, RunEntry};
use crate::drafter_guard::DraftRequest;
use crate::engine_request::ActiveRequest;
use crate::engine_thread::EngineThread;
use crate::errors::SharedStepError;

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
    ) -> Option<ActiveRequest> {
        self.draft_tuner.end_answer(id);
        self.active.remove(&id)
    }

    /// Adds to each answer's entry the tokens drafted for it, all chosen
    /// together. Returns the seconds of the drafter's pass.
    pub(super) fn add_drafts(
        &mut self,
        entries: &mut [RunEntry],
        reads_a_prompt: bool,
    ) -> Result<f64, SharedStepError> {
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
            chances.push(DraftChance {
                request: entry.request,
                from_context: copy.len() as u32,
                from_drafter: draft
                    .most
                    .min(self.context.longest_draft_for(entry.sequence)),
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

    /// Drafts in one pass for every answer whose draft is to come from the
    /// drafter.
    fn ask_the_drafter(&mut self, entries: &mut [RunEntry]) -> Result<f64, SharedStepError> {
        let mut requests = Vec::new();
        let mut asking = Vec::new();
        for entry in entries.iter_mut() {
            let Some(draft) = &mut entry.draft else {
                continue;
            };
            if draft.planned.source != Some(DraftSource::Drafter) {
                continue;
            }
            requests.push(DraftRequest {
                sequence: entry.sequence,
                next_position: entry.first_position,
                last_token: entry.tokens[0],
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
            self.context.give_up_drafter();
        }
        if !self.context.has_drafter() {
            self.draft_tuner.note_drafter_is_gone();
        }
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

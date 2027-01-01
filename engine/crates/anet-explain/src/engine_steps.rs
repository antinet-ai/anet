//! How the engine thread runs a planned step and reads the answers'
//! next tokens from it (specs/0063, SCH-3, SCH-4 and SPD-1 to SPD-5).

use anet_engine::{
    AnswerEnding, EndReason, EntryKind, EntryOutcome, PlannedWork, RequestId, Scheduler, StepPlan,
};
use tracing::{debug, info};

use super::EngineThread;
use crate::drafting_report::DraftedTokens;
use crate::engine_keeper::{kind_of, EngineKeeper};
use crate::engine_request::{ActiveRequest, AnswerClose};
use crate::errors::SharedStepError;
use crate::prefix_store::{PrefixStore, Stored};
use crate::prompt_tokens::PromptPiece;
use crate::shared_steps::{LogitsRow, LogitsWanted, SharedStepContext, StepEntry};
use crate::stops_on_the_way::StopPurpose;

#[path = "engine_drafting.rs"]
mod drafting;
use drafting::AnswerDraft;

/// Whether a plan that runs nothing leaves waiting requests that nothing
/// will ever admit.
fn requests_are_stranded(waiting: usize, running: usize) -> bool {
    waiting > 0 && running == 0
}

/// One entry of a step as the engine runs it.
struct RunEntry {
    request: RequestId,
    sequence: u32,
    first_position: u32,
    tokens: Vec<i32>,
    /// The tokens of a prompt part that were read before a stop on the way.
    read_before_a_stop: u32,
    logits: LogitsWanted,
    /// For an entry that decodes an answer's next token. Its tokens after
    /// the first are drafts to verify.
    draft: Option<AnswerDraft>,
}

/// How an answer left the engine while its tokens were read.
enum AnswerEnd {
    /// The model chose a token that ends the answer.
    Finished,
    Failed(Box<dyn std::error::Error>),
    /// Nobody reads the answer any more.
    CallerGone,
}

/// What reading one entry's logits gave.
#[derive(Default)]
struct EntryRead {
    accepted_drafts: u32,
    last_choice: Option<i32>,
    end: Option<AnswerEnd>,
}

/// The tokens of a request's prompt that one step reads.
struct PromptPart {
    sequence: u32,
    first_position: u32,
    tokens: Vec<i32>,
}

/// Makes the stops that lie in `part`, each after the tokens before it are
/// read in a step of their own (specs/0176, RDO-12). Returns what is left
/// of the part for the shared step, never less than its last token.
fn stop_on_the_way(
    context: &mut SharedStepContext<'_>,
    prefix_store: &mut PrefixStore,
    request: &mut ActiveRequest,
    request_id: RequestId,
    kind: EntryKind,
    mut part: PromptPart,
) -> Result<PromptPart, SharedStepError> {
    let end_position = part.first_position + part.tokens.len() as u32;
    while let Some(stop) = request.stops.take_next(part.first_position, end_position) {
        let tokens_after = part
            .tokens
            .split_off((stop.position - part.first_position) as usize);
        if !part.tokens.is_empty() {
            context.run_step(&[StepEntry {
                sequence: part.sequence,
                first_position: part.first_position,
                tokens: &part.tokens,
                logits: LogitsWanted::None,
            }])?;
        }
        let stored = Stored {
            owner: &request.owner,
            kind,
        };
        match stop.purpose {
            StopPurpose::StoreState => prefix_store.store(
                stored,
                request.position_keys(stop.position),
                context,
                part.sequence,
            )?,
            StopPurpose::TakeSavePoint => prefix_store.save_rewind_point(
                request_id,
                stored,
                stop.position,
                context,
                part.sequence,
            )?,
        }
        part.first_position = stop.position;
        part.tokens = tokens_after;
    }
    Ok(part)
}

impl EngineThread<'_> {
    /// Plans and runs one step. Returns whether there was anything to do.
    pub(crate) fn step(&mut self) -> bool {
        for id in std::mem::take(&mut self.unread) {
            if let Err(error) = self.abandon_request(id) {
                self.fail_every_request(&error);
                return true;
            }
        }
        self.count_completions();
        let now = self.started_at.elapsed();
        let mut keeper_error = None;
        let plan = {
            let mut keeper = EngineKeeper {
                context: &mut self.context,
                prefix_store: &mut self.prefix_store,
                active: &mut self.active,
                completions: &self.completions,
                first_error: &mut keeper_error,
            };
            self.scheduler.plan_step(now, &mut keeper)
        };
        if let Some(error) = keeper_error {
            self.fail_every_request(&error);
            return true;
        }
        let Some(plan) = plan else {
            // With nothing running, no later step frees a sequence or a
            // cell, so a request the plan cannot admit now never starts;
            // fail it rather than sleep with it (specs/0077, EFM-3).
            if requests_are_stranded(
                self.scheduler.waiting_count(),
                self.scheduler.running_count(),
            ) {
                let error = SharedStepError::StrandedRequests {
                    waiting: self.scheduler.waiting_count(),
                };
                self.fail_every_request(&error);
            }
            return false;
        };
        if let Err(error) = self.run_plan(&plan) {
            self.fail_every_request(&error);
        }
        self.count_completions();
        true
    }

    fn run_plan(&mut self, plan: &StepPlan) -> Result<(), SharedStepError> {
        for suspended in &plan.suspended {
            info!(
                request = suspended.0,
                "Suspended the request to free context cells"
            );
        }
        for ended in &plan.ended {
            if let Some(request) = self.remove_active(ended.request, AnswerEnding::ReachedItsLength)
            {
                request.finish(if ended.reason == EndReason::ContextFull {
                    AnswerClose::AtFullContext
                } else {
                    AnswerClose::AtItsEnd
                });
            }
        }

        let mut outcomes = Vec::with_capacity(plan.entries.len());
        let mut answer_ends = Vec::new();
        let reads_a_prompt = plan
            .entries
            .iter()
            .any(|entry| matches!(entry.work, PlannedWork::ReadPrompt { .. }));
        self.context.begin_step_clock();
        let mut entries = self.entries_to_run(plan, &mut outcomes, &mut answer_ends)?;
        let drafting_seconds =
            self.add_drafts(&mut entries, reads_a_prompt, plan.most_drafter_reading)?;
        let step_entries: Vec<StepEntry<'_>> = entries
            .iter()
            .map(|entry| StepEntry {
                sequence: entry.sequence,
                first_position: entry.first_position,
                tokens: &entry.tokens,
                logits: entry.logits,
            })
            .collect();
        let rows = if step_entries.is_empty() {
            Vec::new()
        } else {
            self.context.run_step(&step_entries)?
        };
        if !step_entries.is_empty() {
            let step = self.context.last_step_seconds();
            debug!(
                entries = step_entries.len(),
                target_seconds = step.target,
                drafting_seconds,
                feeding_seconds = step.feeding,
                "Step done"
            );
        }

        // The logits of this step are read before anything else touches
        // the context.
        let mut reads = Vec::with_capacity(entries.len());
        for (entry, entry_rows) in entries.iter().zip(&rows) {
            let mut read = self.read_answer_tokens(entry, entry_rows)?;
            if let Some(draft) = &entry.draft {
                let drafted = entry.tokens.len() as u32 - 1;
                outcomes.push((
                    entry.request,
                    EntryOutcome::Decoded {
                        tokens: 1 + read.accepted_drafts,
                    },
                ));
                self.stats.decode_turns += 1;
                self.stats.decoded_tokens += u64::from(1 + read.accepted_drafts);
                let drafts = DraftedTokens {
                    drafted: u64::from(drafted),
                    accepted: u64::from(read.accepted_drafts),
                };
                debug!(
                    request = entry.request.0,
                    drafts.drafted,
                    drafts.accepted,
                    from_the_drafter = draft.is_from_the_drafter(),
                    "Drafts judged"
                );
                self.stats.drafted_tokens += drafts.drafted;
                self.stats.accepted_draft_tokens += drafts.accepted;
                if draft.is_from_the_drafter() {
                    self.stats.from_the_drafter.add(drafts);
                }
                if let Some(request) = self.active.get_mut(&entry.request) {
                    request.drafts.add(drafts);
                }
            }
            if let Some(end) = read.end.take() {
                answer_ends.push((entry.request, end));
            }
            reads.push(read);
        }

        self.learn_from_step(&entries, &reads, drafting_seconds, reads_a_prompt);
        self.note_drafter_failures(plan);
        let mut keeper_error = None;
        let ended_at_their_limit = {
            let mut keeper = EngineKeeper {
                context: &mut self.context,
                prefix_store: &mut self.prefix_store,
                active: &mut self.active,
                completions: &self.completions,
                first_error: &mut keeper_error,
            };
            self.scheduler.record_step(plan, &outcomes, &mut keeper)
        };
        if let Some(error) = keeper_error {
            return Err(error);
        }
        for ended_request in &ended_at_their_limit {
            if let Some(request) =
                self.remove_active(ended_request.request, AnswerEnding::ReachedItsLength)
            {
                request.finish(AnswerClose::AtItsEnd);
            }
        }
        for (id, end) in answer_ends {
            match end {
                AnswerEnd::Finished => self.finish_request(id, AnswerClose::AtItsEnd)?,
                AnswerEnd::Failed(error) => self.fail_request(id, error.as_ref()),
                AnswerEnd::CallerGone => self.unread.push(id),
            }
        }
        Ok(())
    }

    /// The tokens each planned entry adds to the step, before anything is
    /// drafted. A media chunk is read here, in steps of its own. A decode
    /// planned for a request with no chosen token ends that request as
    /// failed.
    fn entries_to_run(
        &mut self,
        plan: &StepPlan,
        outcomes: &mut Vec<(RequestId, EntryOutcome)>,
        answer_ends: &mut Vec<(RequestId, AnswerEnd)>,
    ) -> Result<Vec<RunEntry>, SharedStepError> {
        let mut entries = Vec::with_capacity(plan.entries.len());
        for entry in &plan.entries {
            let Some(request) = self.active.get_mut(&entry.request) else {
                continue;
            };
            match entry.work {
                PlannedWork::ReadPrompt { tokens } => {
                    match request.piece_at(entry.first_position, tokens) {
                        Some(PromptPiece::Media(media)) => {
                            let position_after = self.context.read_media(
                                entry.sequence,
                                entry.first_position,
                                &media,
                            )?;
                            outcomes.push((
                                entry.request,
                                EntryOutcome::PromptRead {
                                    tokens: position_after - entry.first_position,
                                },
                            ));
                        }
                        Some(PromptPiece::Tokens(piece_tokens)) => {
                            let read = piece_tokens.len() as u32;
                            let reaches_the_end =
                                entry.first_position + read == request.positions_to_read();
                            outcomes
                                .push((entry.request, EntryOutcome::PromptRead { tokens: read }));
                            let left_to_read = stop_on_the_way(
                                &mut self.context,
                                &mut self.prefix_store,
                                request,
                                entry.request,
                                kind_of(entry.request, &self.completions),
                                PromptPart {
                                    sequence: entry.sequence,
                                    first_position: entry.first_position,
                                    tokens: piece_tokens,
                                },
                            )?;
                            entries.push(RunEntry {
                                request: entry.request,
                                sequence: entry.sequence,
                                first_position: left_to_read.first_position,
                                read_before_a_stop: left_to_read.first_position
                                    - entry.first_position,
                                tokens: left_to_read.tokens,
                                logits: if reaches_the_end {
                                    LogitsWanted::AfterLastToken
                                } else {
                                    LogitsWanted::None
                                },
                                draft: None,
                            });
                        }
                        None => {
                            return Err(SharedStepError::PromptIndexOutOfRange {
                                index: entry.first_position,
                            });
                        }
                    }
                }
                PlannedWork::DecodeNext { draft_budget } => {
                    let chosen = match request.take_chosen_token() {
                        Ok(chosen) => chosen,
                        Err(error) => {
                            answer_ends.push((entry.request, AnswerEnd::Failed(Box::new(error))));
                            continue;
                        }
                    };
                    request.record_decoded(chosen.token.0);
                    let most_drafts = draft_budget.min(request.answer_tokens_left);
                    let nothing_can_stand = request.drafts_cannot_be_judged
                        || request.token_selector.sets_the_next_token();
                    let most_drafts = if nothing_can_stand { 0 } else { most_drafts };
                    entries.push(RunEntry {
                        request: entry.request,
                        sequence: entry.sequence,
                        first_position: entry.first_position,
                        tokens: vec![chosen.token.0],
                        read_before_a_stop: 0,
                        logits: LogitsWanted::AfterEveryToken,
                        draft: Some(AnswerDraft::none_yet(most_drafts)),
                    });
                }
            }
        }
        Ok(entries)
    }

    /// Keeps with each answer that the drafter failed for it, since the
    /// answer may go on in another sequence.
    fn note_drafter_failures(&mut self, plan: &StepPlan) {
        for entry in &plan.entries {
            if self.context.drafter_failed_for(entry.sequence) {
                if let Some(request) = self.active.get_mut(&entry.request) {
                    request.drafter_failed = true;
                }
            }
        }
    }

    /// Chooses the tokens that follow an entry from its logits of the step
    /// that just ran, and sends their text. The model's choice after the
    /// entry's first token is compared with the first drafted token, and
    /// so on: each draft the model agrees with is already decoded, and the
    /// first choice that differs is the answer's next token, decoded in
    /// the next step (SPD-2). The selector advances by chosen tokens only,
    /// so the answer is the one an undrafted run gives (SPD-5), and there
    /// is nothing to take back from the grammar for a refused draft
    /// (SPD-4); its cells are removed here.
    fn read_answer_tokens(
        &mut self,
        entry: &RunEntry,
        rows: &[LogitsRow],
    ) -> Result<EntryRead, SharedStepError> {
        let mut read = EntryRead::default();
        let Some(request) = self.active.get_mut(&entry.request) else {
            return Ok(read);
        };
        if rows.is_empty() {
            return Ok(read);
        }
        request.report_started();
        let drafts: &[i32] = if entry.draft.is_some() {
            &entry.tokens[1..]
        } else {
            &[]
        };
        let language_model = &self.context.model().language_model;
        for (index, row) in rows.iter().enumerate() {
            // An answer at its token limit has no next token.
            if request.answer_tokens_left == 0 {
                break;
            }
            let selected = match self.context.select_token(&mut request.token_selector, *row) {
                Ok(selected) => selected,
                Err(error) => {
                    read.end = Some(AnswerEnd::Failed(Box::new(error)));
                    break;
                }
            };
            read.last_choice = Some(selected.token.0);
            let ends_the_answer = language_model.is_eog_token(selected.token)
                || (self.completions.contains(&entry.request)
                    && self.infill_marks.tokens().contains(&selected.token));
            if ends_the_answer {
                read.end = Some(match selected.as_end_of_answer() {
                    Ok(()) => AnswerEnd::Finished,
                    Err(failure) => AnswerEnd::Failed(Box::new(failure)),
                });
                break;
            }
            match request.emit(language_model, selected) {
                Ok(true) => {}
                Ok(false) => {
                    read.end = Some(AnswerEnd::CallerGone);
                    break;
                }
                Err(error) => {
                    read.end = Some(AnswerEnd::Failed(Box::new(error)));
                    break;
                }
            }
            if drafts.get(index) == Some(&selected.token.0) {
                request.record_decoded(selected.token.0);
                read.accepted_drafts += 1;
                continue;
            }
            request.chosen_token = Some(selected);
            break;
        }
        if (read.accepted_drafts as usize) < drafts.len() {
            let position = entry.first_position + 1 + read.accepted_drafts;
            if let Err(error) = self.context.remove_from(entry.sequence, position) {
                // The refused drafts are still in this sequence, and in no
                // other (specs/0174, DRM-52).
                if !matches!(error, SharedStepError::CannotCutSequence { .. }) {
                    return Err(error);
                }
                read.end = Some(AnswerEnd::Failed(Box::new(error)));
                return Ok(read);
            }
            // The scheduler's steps never lead here (specs/0173, KVC-4).
            // An answer that lost cells it attends to must not go on.
            if !self.context.can_continue_at(entry.sequence, position)? {
                read.end = Some(AnswerEnd::Failed(Box::new(
                    SharedStepError::WindowCellsLost {
                        sequence: entry.sequence,
                        position,
                    },
                )));
            }
        }
        Ok(read)
    }

    /// Ends a request whose answer the model finished or its caller found
    /// complete: its sequence goes back to the scheduler, which parks what
    /// it holds, and the caller gets the whole answer.
    pub(super) fn finish_request(
        &mut self,
        id: RequestId,
        close: AnswerClose,
    ) -> Result<(), SharedStepError> {
        let left = self.leave_scheduler(|scheduler, keeper| {
            // A suspended request waits, and what it had computed was
            // stored when it was suspended.
            if !scheduler.end_request(id, keeper) {
                scheduler.cancel(id);
            }
        });
        if let Some(request) = self.remove_active(id, AnswerEnding::ReachedItsLength) {
            request.finish(close);
        }
        left
    }

    /// Ends a request whose caller left, wherever it is by now, and keeps
    /// what it had read, unless the model is being unloaded (specs/0172,
    /// FIM-25 and FIM-28).
    pub(super) fn abandon_request(&mut self, id: RequestId) -> Result<(), SharedStepError> {
        if self.is_being_unloaded {
            self.drop_request(id);
            return Ok(());
        }
        let left = self.leave_scheduler(|scheduler, keeper| {
            scheduler.abandon_request(id, keeper);
        });
        self.remove_active(id, AnswerEnding::ReachedItsLength);
        left
    }

    fn leave_scheduler(
        &mut self,
        leave: impl FnOnce(&mut Scheduler, &mut EngineKeeper<'_, '_>),
    ) -> Result<(), SharedStepError> {
        let mut keeper_error = None;
        let mut keeper = EngineKeeper {
            context: &mut self.context,
            prefix_store: &mut self.prefix_store,
            active: &mut self.active,
            completions: &self.completions,
            first_error: &mut keeper_error,
        };
        leave(&mut self.scheduler, &mut keeper);
        keeper_error.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
#[path = "engine_drafter_harness.rs"]
mod drafter_harness;

#[cfg(test)]
#[path = "engine_drafter_tests.rs"]
mod drafter_tests;

#[cfg(test)]
#[path = "engine_block_drafter_tests.rs"]
mod block_drafter_tests;

#[cfg(test)]
#[path = "engine_ordinary_drafter_tests.rs"]
mod ordinary_drafter_tests;

#[cfg(test)]
#[path = "engine_drafter_room_tests.rs"]
mod drafter_room_tests;

#[cfg(test)]
#[path = "engine_draft_cut_tests.rs"]
mod draft_cut_tests;

#[cfg(test)]
#[path = "engine_draft_leaving_tests.rs"]
mod draft_leaving_tests;

#[cfg(test)]
#[path = "engine_draft_equality_tests.rs"]
mod draft_equality_tests;

#[cfg(test)]
#[path = "engine_draft_rules_tests.rs"]
mod draft_rules_tests;

#[cfg(test)]
#[path = "engine_calls_in_thinking_tests.rs"]
mod calls_in_thinking_tests;

#[cfg(test)]
#[path = "engine_framed_thinking_tests.rs"]
mod framed_thinking_tests;

#[cfg(test)]
#[path = "engine_thinking_limit_tests.rs"]
mod thinking_limit_tests;

#[cfg(test)]
#[path = "engine_thinking_form_tests.rs"]
mod thinking_form_tests;

#[cfg(test)]
#[path = "engine_written_answers.rs"]
mod written_answers;

#[cfg(test)]
#[path = "engine_refused_call_tests.rs"]
mod refused_call_tests;

#[cfg(test)]
#[path = "engine_penalty_tests.rs"]
mod penalty_tests;

#[cfg(test)]
mod stranded_tests {
    use super::requests_are_stranded;

    #[test]
    fn waiting_requests_with_nothing_running_are_stranded() {
        assert!(requests_are_stranded(1, 0));
        assert!(requests_are_stranded(5, 0));
    }

    #[test]
    fn a_running_request_or_an_empty_queue_is_not_stranded() {
        assert!(!requests_are_stranded(0, 0));
        assert!(!requests_are_stranded(3, 1));
        assert!(!requests_are_stranded(0, 2));
    }
}

#[cfg(test)]
mod decode_tests {
    use super::*;
    use crate::engine_loop::EngineSettings;
    use crate::engine_request::tests::request_on;
    use crate::test_utils;
    use anet_engine::PlannedEntry;
    use std::num::NonZeroU32;
    use std::time::Duration;

    const REQUEST: RequestId = RequestId(1);

    fn settings() -> EngineSettings {
        EngineSettings {
            context_cells: 512,
            sequence_count: NonZeroU32::new(1).expect("non-zero"),
            stored_prefixes: 0,
            prefix_store_bytes: 0,
            max_waiting: 1,
            waiting_limit: Duration::from_secs(30),
            output_reserve_cells: 16,
            prompt_chunk_beside_answers: 256,
            max_draft_tokens: 0,
            cache: crate::memory::CacheChoice::FULL,
            completion_only: false,
        }
    }

    /// specs/0144, LCF-27: a decode planned for a request that holds no
    /// chosen token ends that request as failed and runs nothing for it,
    /// so the next plan does not decode it again.
    #[test]
    fn a_decode_without_a_chosen_token_fails_the_request() {
        let model = test_utils::load_test_model();
        let (commands, _command_queue) = std::sync::mpsc::channel();
        let mut thread =
            EngineThread::new(&model, &settings(), commands, None).expect("the engine thread");
        let (output_tx, _output_rx) = tokio::sync::mpsc::unbounded_channel();
        thread
            .active
            .insert(REQUEST, request_on(&model.language_model, output_tx));
        let plan = StepPlan {
            most_drafter_reading: 0,
            entries: vec![PlannedEntry {
                request: REQUEST,
                sequence: 0,
                first_position: 0,
                work: PlannedWork::DecodeNext { draft_budget: 0 },
            }],
            ..StepPlan::default()
        };

        let mut outcomes = Vec::new();
        let mut answer_ends = Vec::new();
        let entries = thread
            .entries_to_run(&plan, &mut outcomes, &mut answer_ends)
            .expect("the plan is read");

        assert!(entries.is_empty());
        assert!(outcomes.is_empty());
        assert!(
            matches!(answer_ends.as_slice(), [(REQUEST, AnswerEnd::Failed(_))]),
            "the request was not ended as failed"
        );
    }

    /// specs/0173, KVC-5: an answer whose rejected drafts took cells it
    /// still attends to ends with an error. The scheduler plans no step
    /// this long on such a model, so the entry is made here: its second
    /// micro-batch is written over the window before the cut.
    #[test]
    fn an_answer_that_lost_its_window_with_its_drafts_fails() {
        const HELD: u32 = 600;
        const DRAFTS: usize = 700;
        let model = crate::small_models::window_model();
        let (commands, _command_queue) = std::sync::mpsc::channel();
        let settings = EngineSettings {
            context_cells: 4096,
            ..settings()
        };
        let mut thread =
            EngineThread::new(&model, &settings, commands, None).expect("the engine thread");
        let (output_tx, _output_rx) = tokio::sync::mpsc::unbounded_channel();
        thread
            .active
            .insert(REQUEST, request_on(&model.language_model, output_tx));
        let run = |thread: &mut EngineThread<'_>, first_position, tokens: &[i32]| {
            thread
                .context
                .run_step(&[StepEntry {
                    sequence: 0,
                    first_position,
                    tokens,
                    logits: LogitsWanted::AfterEveryToken,
                }])
                .expect("the step runs")
        };
        run(&mut thread, 0, &[300; HELD as usize]);
        let mut tokens = vec![300; 1 + DRAFTS];
        let rows = run(&mut thread, HELD, &tokens);
        let agreed = thread.context.logits(rows[0][0]);
        let highest = (0..agreed.len())
            .max_by(|one, other| agreed[*one].total_cmp(&agreed[*other]))
            .expect("a vocabulary");
        // Whatever the model chooses, the first draft is another token.
        tokens[1] = if highest == 300 { 301 } else { 300 };
        let entry = RunEntry {
            request: REQUEST,
            sequence: 0,
            first_position: HELD,
            tokens,
            read_before_a_stop: 0,
            logits: LogitsWanted::AfterEveryToken,
            draft: Some(AnswerDraft::none_yet(4)),
        };

        let read = thread
            .read_answer_tokens(&entry, &rows[0])
            .expect("the answer is read");

        assert_eq!(read.accepted_drafts, 0);
        let Some(AnswerEnd::Failed(error)) = read.end else {
            panic!("the answer went on without its window");
        };
        assert!(
            matches!(
                error.downcast_ref::<SharedStepError>(),
                Some(SharedStepError::WindowCellsLost { sequence: 0, position }) if *position == HELD + 1
            ),
            "{error}"
        );
    }
}

//! How the engine thread runs a planned step and reads the answers'
//! next tokens from it (specs/0063, SCH-3, SCH-4 and SPD-1 to SPD-5).

use std::time::Instant;

use anet_engine::{EndReason, EntryKind, EntryOutcome, PlannedWork, RequestId, Scheduler, StepPlan};
use tracing::{debug, info};

use super::EngineThread;
use crate::drafter::DraftRequest;
use crate::engine_keeper::{kind_of, EngineKeeper};
use crate::engine_request::{ActiveRequest, PromptPiece};
use crate::errors::SharedStepError;
use crate::prefix_store::{PrefixStore, Stored};
use crate::shared_steps::{LogitsRow, LogitsWanted, SharedStepContext, StepEntry};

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
    logits: LogitsWanted,
    /// Whether the entry decodes an answer's next token; its tokens after
    /// the first are then drafts to verify.
    decodes: bool,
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
    end: Option<AnswerEnd>,
}

/// Stores the sequence's state at the request's checkpoint position, where
/// that position lies at the start of `tokens` or inside them, reading the
/// tokens before it in a step of their own first (specs/0065, HPS-11).
/// Returns the position and the tokens left for the shared step.
fn store_checkpoint_on_the_way(
    context: &mut SharedStepContext<'_>,
    prefix_store: &mut PrefixStore,
    request: &mut ActiveRequest,
    kind: EntryKind,
    sequence: u32,
    first_position: u32,
    tokens: Vec<i32>,
) -> Result<(u32, Vec<i32>), SharedStepError> {
    let Some(checkpoint) = request.checkpoint_at else {
        return Ok((first_position, tokens));
    };
    let end_position = first_position + tokens.len() as u32;
    if checkpoint >= end_position {
        return Ok((first_position, tokens));
    }
    request.checkpoint_at = None;
    // A checkpoint inside a medium was passed without a text position to
    // stop at.
    if checkpoint < first_position {
        return Ok((first_position, tokens));
    }
    let tokens_before = (checkpoint - first_position) as usize;
    if tokens_before > 0 {
        context.run_step(&[StepEntry {
            sequence,
            first_position,
            tokens: &tokens[..tokens_before],
            logits: LogitsWanted::None,
        }])?;
    }
    prefix_store.store(
        Stored {
            owner: &request.owner,
            kind,
        },
        request.position_keys(checkpoint),
        context,
        sequence,
    )?;
    Ok((checkpoint, tokens[tokens_before..].to_vec()))
}

/// Saves the request's rewind point at its position, where that position
/// lies at the start of `tokens` or inside them, reading the tokens before
/// it in a step of their own first (specs/0129, RPR-2). Returns the
/// position and the tokens left for the shared step.
fn save_rewind_point_on_the_way(
    context: &mut SharedStepContext<'_>,
    prefix_store: &mut PrefixStore,
    request: &mut ActiveRequest,
    request_id: RequestId,
    sequence: u32,
    first_position: u32,
    tokens: Vec<i32>,
) -> Result<(u32, Vec<i32>), SharedStepError> {
    let Some(rewind_point_at) = request.rewind_point_at else {
        return Ok((first_position, tokens));
    };
    let end_position = first_position + tokens.len() as u32;
    if rewind_point_at >= end_position {
        return Ok((first_position, tokens));
    }
    request.rewind_point_at = None;
    // A position inside a medium was passed without a text position to
    // stop at.
    if rewind_point_at < first_position {
        return Ok((first_position, tokens));
    }
    let tokens_before = (rewind_point_at - first_position) as usize;
    if tokens_before > 0 {
        context.run_step(&[StepEntry {
            sequence,
            first_position,
            tokens: &tokens[..tokens_before],
            logits: LogitsWanted::None,
        }])?;
    }
    prefix_store.save_rewind_point(
        request_id,
        &request.owner,
        rewind_point_at,
        context,
        sequence,
    )?;
    Ok((rewind_point_at, tokens[tokens_before..].to_vec()))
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
            if let Some(request) = self.active.remove(&ended.request) {
                request.finish(ended.reason == EndReason::ContextFull);
            }
        }

        let mut outcomes = Vec::with_capacity(plan.entries.len());
        let mut answer_ends = Vec::new();
        let (entries, drafting_seconds) =
            self.entries_to_run(plan, &mut outcomes, &mut answer_ends)?;
        let step_entries: Vec<StepEntry<'_>> = entries
            .iter()
            .map(|entry| StepEntry {
                sequence: entry.sequence,
                first_position: entry.first_position,
                tokens: &entry.tokens,
                logits: entry.logits,
            })
            .collect();
        let step_started_at = Instant::now();
        let rows = if step_entries.is_empty() {
            Vec::new()
        } else {
            self.context.run_step(&step_entries)?
        };
        // A drafter's pass is part of what a drafted step costs (BDS-8).
        let step_seconds = step_started_at.elapsed().as_secs_f64() + drafting_seconds;
        debug!(
            entries = step_entries.len(),
            seconds = step_seconds,
            "Step done"
        );
        // Only a step that decoded and read no prompt says what a longer
        // decode step costs.
        if !entries.is_empty() && entries.iter().all(|entry| entry.decodes) {
            let tokens: usize = entries.iter().map(|entry| entry.tokens.len()).sum();
            self.draft_tuner.record_step(tokens as u32, step_seconds);
        }

        // The logits of this step are read before anything else touches
        // the context.
        for (entry, entry_rows) in entries.iter().zip(&rows) {
            let read = self.read_answer_tokens(entry, entry_rows)?;
            if entry.decodes {
                let drafted = entry.tokens.len() as u32 - 1;
                outcomes.push((
                    entry.request,
                    EntryOutcome::Decoded {
                        tokens: 1 + read.accepted_drafts,
                    },
                ));
                self.draft_tuner
                    .record_verification(drafted, read.accepted_drafts);
                self.stats.decode_turns += 1;
                self.stats.decoded_tokens += u64::from(1 + read.accepted_drafts);
                self.stats.drafted_tokens += u64::from(drafted);
                self.stats.accepted_draft_tokens += u64::from(read.accepted_drafts);
            }
            if let Some(end) = read.end {
                answer_ends.push((entry.request, end));
            }
        }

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
            if let Some(request) = self.active.remove(&ended_request.request) {
                request.finish(false);
            }
        }
        for (id, end) in answer_ends {
            match end {
                AnswerEnd::Finished => self.finish_request(id)?,
                AnswerEnd::Failed(error) => self.fail_request(id, error.as_ref()),
                AnswerEnd::CallerGone => self.unread.push(id),
            }
        }
        Ok(())
    }

    /// The tokens each planned entry adds to the step. A media chunk is
    /// read here, in steps of its own, and a decode entry gets the drafted
    /// tokens to verify beside the token it decodes. A decode planned for a
    /// request with no chosen token ends that request as failed.
    fn entries_to_run(
        &mut self,
        plan: &StepPlan,
        outcomes: &mut Vec<(RequestId, EntryOutcome)>,
        answer_ends: &mut Vec<(RequestId, AnswerEnd)>,
    ) -> Result<(Vec<RunEntry>, f64), SharedStepError> {
        let mut entries = Vec::with_capacity(plan.entries.len());
        let drafts_from_drafter = self.context.drafter_block().is_some();
        // The decode entries the drafter drafts for once every entry is
        // known, so all their blocks are drafted in one pass (BDS-5).
        let mut block_requests: Vec<(usize, DraftRequest, u32)> = Vec::new();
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
                            let (first_position, piece_tokens) = store_checkpoint_on_the_way(
                                &mut self.context,
                                &mut self.prefix_store,
                                request,
                                kind_of(entry.request, &self.completions),
                                entry.sequence,
                                entry.first_position,
                                piece_tokens,
                            )?;
                            let (first_position, piece_tokens) = save_rewind_point_on_the_way(
                                &mut self.context,
                                &mut self.prefix_store,
                                request,
                                entry.request,
                                entry.sequence,
                                first_position,
                                piece_tokens,
                            )?;
                            entries.push(RunEntry {
                                request: entry.request,
                                sequence: entry.sequence,
                                first_position,
                                tokens: piece_tokens,
                                logits: if reaches_the_end {
                                    LogitsWanted::AfterLastToken
                                } else {
                                    LogitsWanted::None
                                },
                                decodes: false,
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
                    let draft_length = self.draft_tuner.draft_length(most_drafts);
                    let mut tokens = vec![chosen.token.0];
                    if drafts_from_drafter && draft_length > 0 {
                        block_requests.push((
                            entries.len(),
                            DraftRequest {
                                sequence: entry.sequence,
                                next_position: entry.first_position,
                                last_token: chosen.token.0,
                            },
                            draft_length,
                        ));
                    } else {
                        tokens.extend(request.draft(draft_length));
                    }
                    entries.push(RunEntry {
                        request: entry.request,
                        sequence: entry.sequence,
                        first_position: entry.first_position,
                        tokens,
                        logits: LogitsWanted::AfterEveryToken,
                        decodes: true,
                    });
                }
            }
        }
        let mut drafting_seconds = 0.0;
        if !block_requests.is_empty() {
            let requests: Vec<DraftRequest> = block_requests
                .iter()
                .map(|(_, request, _)| *request)
                .collect();
            let drafting_started_at = Instant::now();
            let blocks = self.context.draft_blocks(&requests)?;
            drafting_seconds = drafting_started_at.elapsed().as_secs_f64();
            for ((entry_index, _, draft_length), block) in block_requests.into_iter().zip(blocks) {
                let entry = &mut entries[entry_index];
                if block.is_empty() {
                    // Where the drafter proposes nothing, the request's own
                    // context may still repeat (SPD-1).
                    if let Some(request) = self.active.get(&entry.request) {
                        entry.tokens.extend(request.draft(draft_length));
                    }
                } else {
                    entry
                        .tokens
                        .extend(block.into_iter().take(draft_length as usize));
                }
            }
        }
        Ok((entries, drafting_seconds))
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
        let drafts: &[i32] = if entry.decodes {
            &entry.tokens[1..]
        } else {
            &[]
        };
        let language_model = &self.context.model().language_model;
        for (index, row) in rows.iter().enumerate() {
            // A request resumed after a suspension chose its next token
            // before it was suspended, and an answer at its token limit
            // has no next token.
            if request.chosen_token.is_some() || request.answer_tokens_left == 0 {
                break;
            }
            let selected = match self.context.select_token(&mut request.token_selector, *row) {
                Ok(selected) => selected,
                Err(error) => {
                    read.end = Some(AnswerEnd::Failed(Box::new(error)));
                    break;
                }
            };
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
            self.context.remove_from(entry.sequence, position)?;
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
    pub(super) fn finish_request(&mut self, id: RequestId) -> Result<(), SharedStepError> {
        let left = self.leave_scheduler(|scheduler, keeper| {
            // A suspended request waits, and what it had computed was
            // stored when it was suspended.
            if !scheduler.end_request(id, keeper) {
                scheduler.cancel(id);
            }
        });
        if let Some(request) = self.active.remove(&id) {
            request.finish(false);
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
        self.active.remove(&id);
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
        let (entries, _) = thread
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
            logits: LogitsWanted::AfterEveryToken,
            decodes: true,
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

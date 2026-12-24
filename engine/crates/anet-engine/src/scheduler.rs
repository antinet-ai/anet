//! Which requests of one model are computed in each step (specs/0063, SCH-3
//! to SCH-12 and REP-1). The scheduler counts tokens and context cells; the
//! runtime holds the tokens themselves, executes each planned step and
//! reports what happened.

use std::time::Duration;

use crate::scheduler_state::{PlaceInQueue, Running, Waiting};
use crate::scheduler_types::{
    Departure, EndReason, EndedRequest, EntryOutcome, NewRequest, PlannedWork, RequestClass,
    RequestId, SchedulerSettings, SequenceKeeper, StepPlan, SubmitError,
};

/// The most prompt tokens a step reads for standard requests while a
/// completion waits or runs (specs/0172, FIM-34).
const PROMPT_CHUNK_BESIDE_COMPLETIONS: u32 = 128;

pub struct Scheduler {
    pub(crate) settings: SchedulerSettings,
    pub(crate) waiting: Vec<Waiting>,
    pub(crate) running: Vec<Running>,
    arrivals: u64,
    pub(crate) admissions: u64,
    last_step_was_exact: bool,
    pub(crate) last_step: LastStep,
    another_model_has_a_completion: bool,
}

/// The requests of the last planned step and when it was planned, from
/// which the time each has computed is counted.
#[derive(Default)]
pub(crate) struct LastStep {
    pub(crate) planned_at: Duration,
    pub(crate) requests: Vec<RequestId>,
}

impl Scheduler {
    pub fn new(settings: SchedulerSettings) -> Self {
        Self {
            settings,
            waiting: Vec::new(),
            running: Vec::new(),
            arrivals: 0,
            admissions: 0,
            last_step_was_exact: false,
            last_step: LastStep::default(),
            another_model_has_a_completion: false,
        }
    }

    /// Whether another model of this process has a completion waiting or
    /// running (specs/0172, FIM-34).
    pub fn note_completions_of_other_models(&mut self, has_a_completion: bool) {
        self.another_model_has_a_completion = has_a_completion;
    }

    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    pub fn running_count(&self) -> usize {
        self.running.len()
    }

    pub fn submit(&mut self, request: NewRequest, now: Duration) -> Result<(), SubmitError> {
        if self.knows(request.id) {
            return Err(SubmitError::DuplicateRequest(request.id));
        }
        if request.prompt_tokens == 0 {
            return Err(SubmitError::NothingToRead);
        }
        if request.output_limit == 0 && request.class != RequestClass::Completion {
            return Err(SubmitError::NoOutputAllowed);
        }
        let needed = u64::from(request.prompt_cells) + 1;
        if needed > u64::from(self.settings.context_cells) {
            return Err(SubmitError::NeverFits {
                needed,
                context_cells: self.settings.context_cells,
            });
        }
        // A request that a free sequence is ready for does not wait, so
        // it is not counted against the queue (SCH-8).
        let free_sequences = self.free_sequences_for(request.class).count();
        if self.waiting.len() >= self.settings.max_waiting as usize + free_sequences {
            return Err(SubmitError::QueueFull {
                waiting: self.settings.max_waiting,
            });
        }
        self.waiting.push(Waiting {
            request,
            arrived_at: now,
            arrival_number: self.arrivals,
            place: PlaceInQueue::Ordinary,
        });
        self.arrivals += 1;
        Ok(())
    }

    /// Ends a running request whose answer the runtime found complete, and
    /// hands its sequence back at once. Returns whether it was running.
    pub fn end_request(&mut self, request: RequestId, keeper: &mut dyn SequenceKeeper) -> bool {
        self.remove_running(request, Departure::Ended, keeper)
            .is_some()
    }

    /// Takes out a request whose caller left, waiting or running, and hands
    /// a running one's sequence back at once (SCH-11; specs/0172, FIM-25).
    /// Returns whether it was known.
    pub fn abandon_request(&mut self, request: RequestId, keeper: &mut dyn SequenceKeeper) -> bool {
        self.remove_running(request, Departure::Abandoned, keeper)
            .is_some()
            || self.cancel(request)
    }

    /// Takes a request out, waiting or running, and keeps nothing of it. A
    /// running request leaves its sequence in the next plan.
    pub fn cancel(&mut self, request: RequestId) -> bool {
        let waiting_before = self.waiting.len();
        self.waiting.retain(|waiting| waiting.request.id != request);
        if self.waiting.len() != waiting_before {
            return true;
        }
        match self
            .running
            .iter_mut()
            .find(|running| running.request.id == request)
        {
            Some(running) => {
                running.cancelled = true;
                true
            }
            None => false,
        }
    }

    /// The next step, or `None` when no request has work.
    pub fn plan_step(
        &mut self,
        now: Duration,
        keeper: &mut dyn SequenceKeeper,
    ) -> Option<StepPlan> {
        let mut plan = StepPlan::default();
        self.count_time_computed(now);
        self.drop_cancelled(keeper);
        self.admit_waiting(now, &mut plan, keeper);

        let has_exact = self.has_running(RequestClass::Exact);
        let has_others = self
            .running
            .iter()
            .any(|running| running.request.class != RequestClass::Exact);
        let exact_step = has_exact && (!has_others || !self.last_step_was_exact);
        if exact_step {
            self.plan_exact_step(&mut plan, keeper);
        } else if has_others {
            self.plan_shared_step(&mut plan, keeper);
        }
        self.last_step = LastStep {
            planned_at: now,
            requests: plan.entries.iter().map(|entry| entry.request).collect(),
        };

        let nothing_to_do =
            plan.entries.is_empty() && plan.suspended.is_empty() && plan.ended.is_empty();
        (!nothing_to_do).then_some(plan)
    }

    /// Records a step the runtime ran from `plan`. `outcomes` names what
    /// became of each entry; an entry without an outcome was not run and is
    /// planned again. Returns the requests that ended in this step.
    pub fn record_step(
        &mut self,
        plan: &StepPlan,
        outcomes: &[(RequestId, EntryOutcome)],
        keeper: &mut dyn SequenceKeeper,
    ) -> Vec<EndedRequest> {
        let outcome_of = |request: RequestId| {
            outcomes
                .iter()
                .find(|(outcome_request, _)| *outcome_request == request)
                .map(|(_, outcome)| *outcome)
        };
        let mut ended = Vec::new();
        let mut step_was_exact = false;
        for entry in &plan.entries {
            let Some(running) = self
                .running
                .iter_mut()
                .find(|running| running.request.id == entry.request)
            else {
                continue;
            };
            step_was_exact |= running.request.class == RequestClass::Exact;
            match outcome_of(entry.request) {
                Some(EntryOutcome::PromptRead { tokens }) => {
                    let remaining = running.request.prompt_tokens - running.prompt_positions_held();
                    running.prompt_tokens_read += tokens.min(remaining);
                    if running.request.output_limit == 0 && running.is_decoding() {
                        ended.push(EndedRequest {
                            request: entry.request,
                            reason: EndReason::OutputLimit,
                        });
                    }
                }
                Some(EntryOutcome::Decoded { tokens }) => {
                    let remaining = running.request.output_limit - running.decoded_tokens;
                    running.decoded_tokens += tokens.clamp(1, remaining);
                    if running.decoded_tokens == running.request.output_limit {
                        ended.push(EndedRequest {
                            request: entry.request,
                            reason: EndReason::OutputLimit,
                        });
                    }
                }
                Some(EntryOutcome::Finished) => ended.push(EndedRequest {
                    request: entry.request,
                    reason: EndReason::Finished,
                }),
                None => {}
            }
        }
        if !plan.entries.is_empty() {
            self.last_step_was_exact = step_was_exact;
        }
        for ended_request in &ended {
            self.remove_running(ended_request.request, Departure::Ended, keeper);
        }
        ended
    }

    pub(crate) fn knows(&self, request: RequestId) -> bool {
        self.waiting
            .iter()
            .any(|waiting| waiting.request.id == request)
            || self
                .running
                .iter()
                .any(|running| running.request.id == request)
    }

    fn has_running(&self, class: RequestClass) -> bool {
        self.running
            .iter()
            .any(|running| running.request.class == class)
    }

    /// The reserve never exceeds what the context has left after the
    /// request's prompt. Without that bound, a request whose prompt and
    /// reserve together exceed the context would wait for cells that can
    /// never be free, although alone it may run until the context is full
    /// (SCH-14).
    fn output_reserve_of(&self, request: &NewRequest) -> u32 {
        let cells_after_the_prompt = self
            .settings
            .context_cells
            .saturating_sub(request.prompt_cells);
        request
            .output_limit
            .min(self.settings.output_reserve_cells)
            .min(cells_after_the_prompt)
    }

    /// The cells a request holds or has kept free for it: its prompt, and
    /// the larger of its answer so far and its output reserve. A cached
    /// prefix is counted too, although its cells may be shared.
    pub(crate) fn claimed_cells(&self, request: &NewRequest, decoded_tokens: u32) -> u64 {
        u64::from(request.prompt_cells)
            + u64::from(decoded_tokens.max(self.output_reserve_of(request)))
    }

    pub(crate) fn free_cells(&self, keeper: &dyn SequenceKeeper) -> u64 {
        let claimed: u64 = self
            .running
            .iter()
            .map(|running| self.claimed_cells(&running.request, running.decoded_tokens))
            .sum();
        u64::from(self.settings.context_cells)
            .saturating_sub(claimed)
            .saturating_sub(keeper.cached_cells())
    }

    /// The free cells once cached prefixes have been evicted to make up to
    /// `wanted` of them.
    pub(crate) fn free_cells_evicting_for(&self, wanted: u64, keeper: &mut dyn SequenceKeeper) -> u64 {
        let free = self.free_cells(keeper);
        if wanted > free {
            keeper.release_cached_cells(wanted - free);
            return self.free_cells(keeper);
        }
        free
    }

    fn remove_running(
        &mut self,
        request: RequestId,
        how: Departure,
        keeper: &mut dyn SequenceKeeper,
    ) -> Option<Running> {
        let index = self
            .running
            .iter()
            .position(|running| running.request.id == request)?;
        let removed = self.running.remove(index);
        keeper.end_sequence(request, removed.sequence, removed.next_position(), how);
        Some(removed)
    }

    fn drop_cancelled(&mut self, keeper: &mut dyn SequenceKeeper) {
        let cancelled: Vec<RequestId> = self
            .running
            .iter()
            .filter(|running| running.cancelled)
            .map(|running| running.request.id)
            .collect();
        for request in cancelled {
            self.remove_running(request, Departure::Cancelled, keeper);
        }
    }

    fn plan_exact_step(&mut self, plan: &mut StepPlan, keeper: &mut dyn SequenceKeeper) {
        let Some(exact) = self
            .running
            .iter()
            .filter(|running| running.request.class == RequestClass::Exact)
            .min_by_key(|running| running.admission_number)
            .copied()
        else {
            return;
        };
        if !exact.is_decoding() {
            let budget = self.prompt_budget(0);
            plan.entries.push(exact.read_prompt_entry(budget));
            return;
        }
        // A request that must be reproducible decodes one token at a
        // time, so its record can say that nothing was drafted (REP-2).
        if self.free_cells_for_decoding(&[exact.request.id], plan, keeper) {
            plan.entries.push(exact.decode_entry(0));
        }
    }

    /// SCH-4: every decoding request first, then prompt chunks within one
    /// chunk limit for the whole step, completions' before the others'.
    fn plan_shared_step(&mut self, plan: &mut StepPlan, keeper: &mut dyn SequenceKeeper) {
        let decoding: Vec<RequestId> = self
            .sharing_steps()
            .iter()
            .filter(|running| running.is_decoding())
            .map(|running| running.request.id)
            .collect();
        self.free_cells_for_decoding(&decoding, plan, keeper);

        let still_running = self.sharing_steps();
        let decoding_now = still_running
            .iter()
            .filter(|running| running.is_decoding())
            .count() as u32;
        let prompts_waiting = still_running.len() as u32 - decoding_now;
        // Drafted tokens take cells until they are verified, so they are
        // drafted only into cells no request has a claim on.
        let spare_cells_each = self
            .free_cells(keeper)
            .saturating_sub(u64::from(decoding_now))
            .checked_div(u64::from(decoding_now))
            .unwrap_or(0);
        let most_drafts_each =
            self.settings
                .window_layers
                .map_or(self.settings.max_draft_tokens, |window_layers| {
                    window_layers
                        .most_drafts(decoding_now, prompts_waiting)
                        .checked_div(decoding_now)
                        .unwrap_or(0)
                        .min(self.settings.max_draft_tokens)
                });
        let most_standard_prompt_tokens = self.most_standard_prompt_tokens();
        let mut standard_prompt_tokens = 0;
        let mut decoded_tokens = 0;
        for running in still_running.iter().filter(|running| running.is_decoding()) {
            let tokens_left_after_this_one =
                running.request.output_limit - running.decoded_tokens - 1;
            let draft_budget = u64::from(most_drafts_each)
                .min(u64::from(tokens_left_after_this_one))
                .min(spare_cells_each) as u32;
            decoded_tokens += 1 + draft_budget;
            plan.entries.push(running.decode_entry(draft_budget));
        }
        let mut prompt_budget = self.prompt_budget(decoded_tokens);
        for running in still_running
            .iter()
            .filter(|running| !running.is_decoding())
        {
            let is_standard = running.request.class == RequestClass::Standard;
            let budget = if is_standard {
                prompt_budget.min(most_standard_prompt_tokens - standard_prompt_tokens)
            } else {
                prompt_budget
            };
            if budget == 0 {
                break;
            }
            let entry = running.read_prompt_entry(budget);
            if let PlannedWork::ReadPrompt { tokens } = entry.work {
                prompt_budget -= tokens;
                if is_standard {
                    standard_prompt_tokens += tokens;
                }
            }
            plan.entries.push(entry);
        }
    }

    /// The prompt tokens one step may read (specs/0117, PRC-1 and PRC-2).
    /// A decoding request gets one token for each step, so beside one the
    /// step is kept to the site's chunk; where nothing is decoding nobody
    /// waits on the step and it reads at the size the runtime computes in.
    /// Beside the step's `decoded_tokens`, a model with sliding-window
    /// layers reads what is left of one micro-batch (specs/0173, KVC-4).
    fn prompt_budget(&self, decoded_tokens: u32) -> u32 {
        let budget = if self.running.iter().any(Running::is_decoding) {
            self.settings.prompt_chunk_beside_answers
        } else {
            self.settings.prompt_chunk_without_answers
        };
        let budget = budget.max(1);
        match self.settings.window_layers {
            Some(window_layers) => {
                budget.min(window_layers.micro_batch.saturating_sub(decoded_tokens))
            }
            None => budget,
        }
    }

    fn most_standard_prompt_tokens(&self) -> u32 {
        let is_completion = |request: &NewRequest| request.class == RequestClass::Completion;
        let has_a_completion = self.another_model_has_a_completion
            || self.waiting.iter().any(|waiting| is_completion(&waiting.request))
            || self.running.iter().any(|running| is_completion(&running.request));
        if has_a_completion {
            PROMPT_CHUNK_BESIDE_COMPLETIONS
        } else {
            u32::MAX
        }
    }

    /// The requests computed together, completions first, each kind in the
    /// order of admission.
    fn sharing_steps(&self) -> Vec<Running> {
        let mut sharing: Vec<Running> = self
            .running
            .iter()
            .filter(|running| running.request.class != RequestClass::Exact)
            .copied()
            .collect();
        sharing.sort_by_key(|running| {
            (
                running.request.class != RequestClass::Completion,
                running.admission_number,
            )
        });
        sharing
    }

    /// Makes room for the next token of each of `decoding` (SCH-10): cached
    /// prefixes are evicted first; then, while those past their reserve
    /// still need more cells than are free, the most recently admitted
    /// standard request is suspended. Where nothing can be suspended, the
    /// requests that need a cell end as `ContextFull`. Returns whether
    /// every one of `decoding` is still running.
    fn free_cells_for_decoding(
        &mut self,
        decoding: &[RequestId],
        plan: &mut StepPlan,
        keeper: &mut dyn SequenceKeeper,
    ) -> bool {
        loop {
            let cells_needed = self
                .running
                .iter()
                .filter(|running| decoding.contains(&running.request.id))
                .filter(|running| {
                    running.decoded_tokens >= self.output_reserve_of(&running.request)
                })
                .count() as u64;
            if cells_needed <= self.free_cells_evicting_for(cells_needed, keeper) {
                break;
            }
            let most_recent_standard = self
                .running
                .iter()
                .filter(|running| running.request.class == RequestClass::Standard)
                .max_by_key(|running| running.admission_number)
                .copied();
            match most_recent_standard {
                Some(victim) if self.running.len() > 1 => {
                    self.suspend(victim, PlaceInQueue::Ordinary, plan, keeper);
                }
                _ => {
                    let without_a_cell: Vec<RequestId> = self
                        .running
                        .iter()
                        .filter(|running| decoding.contains(&running.request.id))
                        .map(|running| running.request.id)
                        .collect();
                    for request in without_a_cell {
                        self.remove_running(request, Departure::Ended, keeper);
                        plan.ended.push(EndedRequest {
                            request,
                            reason: EndReason::ContextFull,
                        });
                    }
                    break;
                }
            }
        }
        decoding.iter().all(|request| {
            self.running
                .iter()
                .any(|running| running.request.id == *request)
        })
    }

    pub(crate) fn suspend(
        &mut self,
        victim: Running,
        place: PlaceInQueue,
        plan: &mut StepPlan,
        keeper: &mut dyn SequenceKeeper,
    ) {
        let how = match place {
            PlaceInQueue::Ordinary => Departure::Suspended,
            PlaceInQueue::BehindCompletion { .. } | PlaceInQueue::Next { .. } => {
                Departure::MadeRoom
            }
        };
        self.remove_running(victim.request.id, how, keeper);
        plan.suspended.push(victim.request.id);
        self.waiting.push(Waiting {
            request: NewRequest {
                prompt_tokens: victim.request.prompt_tokens + victim.decoded_tokens,
                prompt_cells: victim.request.prompt_cells + victim.decoded_tokens,
                output_limit: victim.request.output_limit - victim.decoded_tokens,
                ..victim.request
            },
            arrived_at: victim.arrived_at,
            arrival_number: victim.arrival_number,
            place,
        });
    }
}

//! Which requests of one model are computed in each step (specs/0063, SCH-3
//! to SCH-12 and REP-1). The scheduler counts tokens and context cells; the
//! runtime holds the tokens themselves, executes each planned step and
//! reports what happened.

use std::time::Duration;

use crate::chunk_sizer::PromptChunkSizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestClass {
    /// A request whose answer must not depend on other requests: admitted
    /// first (SCH-6) and computed in steps that hold nothing else (REP-1).
    Exact,
    Standard,
}

#[derive(Debug, Clone)]
pub struct SchedulerSettings {
    pub sequence_count: u32,
    pub context_cells: u32,
    /// The most requests that may wait; one more is refused (SCH-8).
    pub max_waiting: u32,
    /// After this long a waiting request goes before every later arrival
    /// (SCH-7).
    pub waiting_limit: Duration,
    /// The cells kept free for a request's answer at admission, where its
    /// own token limit is not smaller (SCH-9).
    pub output_reserve_cells: u32,
    pub starting_prompt_chunk: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct NewRequest {
    pub id: RequestId,
    pub class: RequestClass,
    /// The tokens at the start of the prompt that the sequence will hold
    /// without reading them.
    pub cached_prefix_tokens: u32,
    /// The prompt tokens after the cached prefix, which must be read.
    pub uncached_prompt_tokens: u32,
    /// The most tokens the answer may have.
    pub output_limit: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SubmitError {
    #[error("{waiting} requests already wait for this model")]
    QueueFull { waiting: u32 },
    #[error(
        "the prompt and one answer token need {needed} context cells; the context has {context_cells}"
    )]
    NeverFits { needed: u64, context_cells: u32 },
    #[error("the request has no prompt token to read, so there is nothing to answer from")]
    NothingToRead,
    #[error("the request's token limit is zero")]
    NoOutputAllowed,
    #[error("request {0:?} is already known to the scheduler")]
    DuplicateRequest(RequestId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannedWork {
    /// Read `tokens` prompt tokens, the first being number
    /// `first_token_index` of the request's tokens after its cached prefix.
    ReadPrompt { first_token_index: u32, tokens: u32 },
    /// Choose the next token from the request's last logits and decode it.
    DecodeNext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedEntry {
    pub request: RequestId,
    pub sequence: u32,
    /// The context position of the entry's first token in its sequence.
    pub first_position: u32,
    pub work: PlannedWork,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    Finished,
    OutputLimit,
    /// No cell could be freed for the request's next token.
    ContextFull,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EndedRequest {
    pub request: RequestId,
    pub reason: EndReason,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepPlan {
    /// Sequences whose cells the runtime removes before it runs the
    /// entries: those of cancelled, suspended and ended requests.
    pub cleared_sequences: Vec<u32>,
    /// Requests taken out of the context to free cells (SCH-10). Each
    /// waits again and will re-read its prompt and the answer so far.
    pub suspended: Vec<RequestId>,
    pub ended: Vec<EndedRequest>,
    pub entries: Vec<PlannedEntry>,
}

/// What became of a planned entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryOutcome {
    /// Prompt tokens were read. The runtime may read fewer than planned,
    /// or more where a piece of the prompt cannot be divided.
    PromptRead { tokens: u32 },
    /// The request's next token was decoded into its sequence.
    Decoded,
    /// The request's answer ended, so nothing was decoded.
    Finished,
}

#[derive(Debug, Clone, Copy)]
struct Waiting {
    request: NewRequest,
    arrived_at: Duration,
    arrival_number: u64,
}

#[derive(Debug, Clone, Copy)]
struct Running {
    request: NewRequest,
    arrived_at: Duration,
    arrival_number: u64,
    admission_number: u64,
    sequence: u32,
    prompt_tokens_read: u32,
    decoded_tokens: u32,
    cancelled: bool,
}

impl Running {
    fn is_decoding(&self) -> bool {
        self.prompt_tokens_read == self.request.uncached_prompt_tokens
    }

    fn next_position(&self) -> u32 {
        self.request.cached_prefix_tokens + self.prompt_tokens_read + self.decoded_tokens
    }
}

pub struct Scheduler {
    settings: SchedulerSettings,
    waiting: Vec<Waiting>,
    running: Vec<Running>,
    sequences_to_clear: Vec<u32>,
    arrivals: u64,
    admissions: u64,
    last_step_was_exact: bool,
    chunk_sizer: PromptChunkSizer,
}

impl Scheduler {
    pub fn new(settings: SchedulerSettings) -> Self {
        let chunk_sizer =
            PromptChunkSizer::new(settings.starting_prompt_chunk, settings.context_cells);
        Self {
            settings,
            waiting: Vec::new(),
            running: Vec::new(),
            sequences_to_clear: Vec::new(),
            arrivals: 0,
            admissions: 0,
            last_step_was_exact: false,
            chunk_sizer,
        }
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
        if request.uncached_prompt_tokens == 0 {
            return Err(SubmitError::NothingToRead);
        }
        if request.output_limit == 0 {
            return Err(SubmitError::NoOutputAllowed);
        }
        let needed =
            u64::from(request.cached_prefix_tokens) + u64::from(request.uncached_prompt_tokens) + 1;
        if needed > u64::from(self.settings.context_cells) {
            return Err(SubmitError::NeverFits {
                needed,
                context_cells: self.settings.context_cells,
            });
        }
        if self.waiting.len() >= self.settings.max_waiting as usize {
            return Err(SubmitError::QueueFull {
                waiting: self.settings.max_waiting,
            });
        }
        self.waiting.push(Waiting {
            request,
            arrived_at: now,
            arrival_number: self.arrivals,
        });
        self.arrivals += 1;
        Ok(())
    }

    /// Takes a request out, waiting or running. A running request's
    /// sequence is cleared by the next plan (SCH-11).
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

    /// The next step, or `None` when no request has work and no sequence
    /// needs clearing.
    pub fn plan_step(&mut self, now: Duration) -> Option<StepPlan> {
        let mut plan = StepPlan::default();
        self.drop_cancelled();
        self.admit_waiting(now);

        let has_exact = self.has_running(RequestClass::Exact);
        let has_standard = self.has_running(RequestClass::Standard);
        let exact_step = has_exact && (!has_standard || !self.last_step_was_exact);
        if exact_step {
            self.plan_exact_step(&mut plan);
        } else if has_standard {
            self.plan_standard_step(&mut plan);
        }

        plan.cleared_sequences = std::mem::take(&mut self.sequences_to_clear);
        let nothing_to_do = plan.entries.is_empty()
            && plan.cleared_sequences.is_empty()
            && plan.suspended.is_empty()
            && plan.ended.is_empty();
        (!nothing_to_do).then_some(plan)
    }

    /// Records a step the runtime ran from `plan`. `outcomes` names what
    /// became of each entry; an entry without an outcome was not run and is
    /// planned again. Returns the requests that ended in this step.
    pub fn record_step(
        &mut self,
        plan: &StepPlan,
        seconds: f64,
        outcomes: &[(RequestId, EntryOutcome)],
    ) -> Vec<EndedRequest> {
        let outcome_of = |request: RequestId| {
            outcomes
                .iter()
                .find(|(outcome_request, _)| *outcome_request == request)
                .map(|(_, outcome)| *outcome)
        };
        if let [only_entry] = plan.entries.as_slice()
            && let Some(EntryOutcome::PromptRead { tokens }) = outcome_of(only_entry.request)
        {
            self.chunk_sizer
                .record(only_entry.first_position, tokens, seconds);
        }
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
                    let remaining =
                        running.request.uncached_prompt_tokens - running.prompt_tokens_read;
                    running.prompt_tokens_read += tokens.min(remaining);
                }
                Some(EntryOutcome::Decoded) => {
                    running.decoded_tokens += 1;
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
            self.remove_running(ended_request.request);
        }
        ended
    }

    fn knows(&self, request: RequestId) -> bool {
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

    fn output_reserve_of(&self, request: &NewRequest) -> u32 {
        request.output_limit.min(self.settings.output_reserve_cells)
    }

    /// The cells a request holds or has kept free for it: its prompt, and
    /// the larger of its answer so far and its output reserve.
    fn claimed_cells(&self, request: &NewRequest, decoded_tokens: u32) -> u64 {
        u64::from(request.cached_prefix_tokens)
            + u64::from(request.uncached_prompt_tokens)
            + u64::from(decoded_tokens.max(self.output_reserve_of(request)))
    }

    fn free_cells(&self) -> u64 {
        let claimed: u64 = self
            .running
            .iter()
            .map(|running| self.claimed_cells(&running.request, running.decoded_tokens))
            .sum();
        u64::from(self.settings.context_cells).saturating_sub(claimed)
    }

    fn free_sequence(&self) -> Option<u32> {
        (0..self.settings.sequence_count).find(|sequence| {
            self.running
                .iter()
                .all(|running| running.sequence != *sequence)
        })
    }

    fn remove_running(&mut self, request: RequestId) -> Option<Running> {
        let index = self
            .running
            .iter()
            .position(|running| running.request.id == request)?;
        let removed = self.running.remove(index);
        self.sequences_to_clear.push(removed.sequence);
        Some(removed)
    }

    fn drop_cancelled(&mut self) {
        let cancelled: Vec<RequestId> = self
            .running
            .iter()
            .filter(|running| running.cancelled)
            .map(|running| running.request.id)
            .collect();
        for request in cancelled {
            self.remove_running(request);
        }
    }

    /// SCH-6, SCH-7 and SCH-9. A request past the waiting limit that does
    /// not fit stops the admission of everything behind it.
    fn admit_waiting(&mut self, now: Duration) {
        let waiting_limit = self.settings.waiting_limit;
        let is_overdue =
            |waiting: &Waiting| now.saturating_sub(waiting.arrived_at) >= waiting_limit;
        let mut order: Vec<Waiting> = self.waiting.clone();
        order.sort_by_key(|waiting| {
            let overdue = is_overdue(waiting);
            (
                !overdue,
                !overdue && waiting.request.class != RequestClass::Exact,
                if overdue {
                    0
                } else {
                    u32::MAX - waiting.request.cached_prefix_tokens
                },
                waiting.arrival_number,
            )
        });
        for candidate in order {
            let Some(sequence) = self.free_sequence() else {
                break;
            };
            let fits = self.claimed_cells(&candidate.request, 0) <= self.free_cells();
            if !fits {
                if is_overdue(&candidate) {
                    break;
                }
                continue;
            }
            self.waiting
                .retain(|waiting| waiting.request.id != candidate.request.id);
            self.running.push(Running {
                request: candidate.request,
                arrived_at: candidate.arrived_at,
                arrival_number: candidate.arrival_number,
                admission_number: self.admissions,
                sequence,
                prompt_tokens_read: 0,
                decoded_tokens: 0,
                cancelled: false,
            });
            self.admissions += 1;
        }
    }

    fn plan_exact_step(&mut self, plan: &mut StepPlan) {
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
            let budget = self.chunk_sizer.limit_at(exact.next_position());
            plan.entries.push(read_prompt_entry(&exact, budget));
            return;
        }
        if self.free_cells_for_decoding(&[exact.request.id], plan) {
            plan.entries.push(decode_entry(&exact));
        }
    }

    /// SCH-4: every decoding request first, then prompt chunks within one
    /// chunk limit for the whole step.
    fn plan_standard_step(&mut self, plan: &mut StepPlan) {
        let decoding: Vec<RequestId> = self
            .standard_by_admission()
            .iter()
            .filter(|running| running.is_decoding())
            .map(|running| running.request.id)
            .collect();
        self.free_cells_for_decoding(&decoding, plan);

        let still_running = self.standard_by_admission();
        for running in still_running.iter().filter(|running| running.is_decoding()) {
            plan.entries.push(decode_entry(running));
        }
        let Some(first_reader) = still_running.iter().find(|running| !running.is_decoding()) else {
            return;
        };
        let mut prompt_budget = self.chunk_sizer.limit_at(first_reader.next_position());
        for running in still_running
            .iter()
            .filter(|running| !running.is_decoding())
        {
            if prompt_budget == 0 {
                break;
            }
            let entry = read_prompt_entry(running, prompt_budget);
            if let PlannedWork::ReadPrompt { tokens, .. } = entry.work {
                prompt_budget -= tokens;
            }
            plan.entries.push(entry);
        }
    }

    fn standard_by_admission(&self) -> Vec<Running> {
        let mut standard: Vec<Running> = self
            .running
            .iter()
            .filter(|running| running.request.class == RequestClass::Standard)
            .copied()
            .collect();
        standard.sort_by_key(|running| running.admission_number);
        standard
    }

    /// Makes room for the next token of each of `decoding` (SCH-10): while
    /// those past their reserve need more cells than are free, the most
    /// recently admitted standard request is suspended. Where nothing can
    /// be suspended, the requests that need a cell end as `ContextFull`.
    /// Returns whether every one of `decoding` is still running.
    fn free_cells_for_decoding(&mut self, decoding: &[RequestId], plan: &mut StepPlan) -> bool {
        loop {
            let cells_needed = self
                .running
                .iter()
                .filter(|running| decoding.contains(&running.request.id))
                .filter(|running| {
                    running.decoded_tokens >= self.output_reserve_of(&running.request)
                })
                .count() as u64;
            if cells_needed <= self.free_cells() {
                break;
            }
            let most_recent_standard = self
                .running
                .iter()
                .filter(|running| running.request.class == RequestClass::Standard)
                .max_by_key(|running| running.admission_number)
                .copied();
            match most_recent_standard {
                Some(victim) if self.running.len() > 1 => self.suspend(victim, plan),
                _ => {
                    let alone: Vec<RequestId> = self
                        .running
                        .iter()
                        .filter(|running| decoding.contains(&running.request.id))
                        .map(|running| running.request.id)
                        .collect();
                    for request in alone {
                        self.remove_running(request);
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

    fn suspend(&mut self, victim: Running, plan: &mut StepPlan) {
        self.remove_running(victim.request.id);
        plan.suspended.push(victim.request.id);
        self.waiting.push(Waiting {
            request: NewRequest {
                uncached_prompt_tokens: victim.request.uncached_prompt_tokens
                    + victim.decoded_tokens,
                output_limit: victim.request.output_limit - victim.decoded_tokens,
                ..victim.request
            },
            arrived_at: victim.arrived_at,
            arrival_number: victim.arrival_number,
        });
    }
}

fn read_prompt_entry(running: &Running, budget: u32) -> PlannedEntry {
    let remaining = running.request.uncached_prompt_tokens - running.prompt_tokens_read;
    PlannedEntry {
        request: running.request.id,
        sequence: running.sequence,
        first_position: running.next_position(),
        work: PlannedWork::ReadPrompt {
            first_token_index: running.prompt_tokens_read,
            tokens: remaining.min(budget.max(1)),
        },
    }
}

fn decode_entry(running: &Running) -> PlannedEntry {
    PlannedEntry {
        request: running.request.id,
        sequence: running.sequence,
        first_position: running.next_position(),
        work: PlannedWork::DecodeNext,
    }
}

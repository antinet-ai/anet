//! The scheduling rules over a simulated runtime (specs/0063, SCH-3 to
//! SCH-12 and REP-1).

use crate::scheduler::Scheduler;
use crate::scheduler_types::*;
use std::collections::HashMap;
use std::time::Duration;

pub(crate) fn settings(sequence_count: u32, context_cells: u32) -> SchedulerSettings {
    SchedulerSettings {
        sequence_count,
        has_completion_sequence: false,
        context_cells,
        max_waiting: 8,
        waiting_limit: Duration::from_secs(30),
        output_reserve_cells: 16,
        prompt_chunk_beside_answers: 256,
        prompt_chunk_without_answers: 512,
        max_draft_tokens: 0,
        window_layers: None,
    }
}

pub(crate) fn request(
    id: u64,
    class: RequestClass,
    prompt_tokens: u32,
    output_limit: u32,
) -> NewRequest {
    NewRequest {
        id: RequestId(id),
        class,
        prompt_tokens,
        prompt_cells: prompt_tokens,
        output_limit,
    }
}

pub(crate) fn standard(id: u64, prompt_tokens: u32, output_limit: u32) -> NewRequest {
    request(id, RequestClass::Standard, prompt_tokens, output_limit)
}

/// The runtime's side of sequences: it records what the scheduler asks,
/// offers the cached prefixes the test names, and holds the cached cells
/// the test gives it.
#[derive(Default)]
pub(crate) struct RecordingKeeper {
    pub(crate) cached_cells: u64,
    pub(crate) cached_prefixes: HashMap<RequestId, u32>,
    pub(crate) started: Vec<(RequestId, u32)>,
    pub(crate) departed: Vec<(RequestId, u32, u32, Departure)>,
    pub(crate) chosen_tokens_read_again: Vec<RequestId>,
    pub(crate) cells_released: u64,
    pub(crate) keeps_nothing: bool,
}

impl SequenceKeeper for RecordingKeeper {
    fn cached_cells(&self) -> u64 {
        self.cached_cells
    }

    fn release_cached_cells(&mut self, cells: u64) -> u64 {
        let freed = cells.min(self.cached_cells);
        self.cached_cells -= freed;
        self.cells_released += freed;
        freed
    }

    fn cached_prefix_of(&mut self, request: RequestId) -> u32 {
        self.cached_prefixes.get(&request).copied().unwrap_or(0)
    }

    fn start_sequence(&mut self, request: RequestId, sequence: u32) -> u32 {
        self.started.push((request, sequence));
        self.cached_prefix_of(request)
    }

    fn end_sequence(&mut self, request: RequestId, sequence: u32, positions: u32, how: Departure) {
        self.departed.push((request, sequence, positions, how));
    }

    fn read_chosen_token_again(&mut self, request: RequestId) -> u32 {
        self.chosen_tokens_read_again.push(request);
        1
    }

    fn can_keep_all(&mut self, _leaving: &[LeavingSequence]) -> bool {
        !self.keeps_nothing
    }
}

/// A runtime that decodes whatever is planned and ends a request's answer
/// after the number of tokens the test names for it.
pub(crate) struct Simulation {
    pub(crate) scheduler: Scheduler,
    pub(crate) keeper: RecordingKeeper,
    pub(crate) now: Duration,
    answer_lengths: HashMap<RequestId, u32>,
    decoded: HashMap<RequestId, u32>,
    pub(crate) plans: Vec<StepPlan>,
    pub(crate) ended: Vec<EndedRequest>,
}

impl Simulation {
    pub(crate) fn new(settings: SchedulerSettings) -> Self {
        Self {
            scheduler: Scheduler::new(settings),
            keeper: RecordingKeeper::default(),
            now: Duration::ZERO,
            answer_lengths: HashMap::new(),
            decoded: HashMap::new(),
            plans: Vec::new(),
            ended: Vec::new(),
        }
    }

    pub(crate) fn submit(&mut self, request: NewRequest) {
        self.scheduler
            .submit(request, self.now)
            .expect("the request is accepted");
    }

    /// The answer tokens the runtime has read into the request's sequence,
    /// the one it read again after a suspension counted once.
    pub(crate) fn answer_tokens_of(&self, id: u64) -> u32 {
        self.decoded.get(&RequestId(id)).copied().unwrap_or(0)
    }

    pub(crate) fn step(&mut self) -> Option<StepPlan> {
        let plan = self.scheduler.plan_step(self.now, &mut self.keeper);
        for request in self.keeper.chosen_tokens_read_again.drain(..) {
            *self.decoded.entry(request).or_insert(0) += 1;
        }
        let plan = plan?;
        let mut outcomes = Vec::new();
        for entry in &plan.entries {
            if let PlannedWork::ReadPrompt { tokens, .. } = entry.work {
                outcomes.push((entry.request, EntryOutcome::PromptRead { tokens }));
                continue;
            }
            let decoded = self.decoded.entry(entry.request).or_insert(0);
            let answer_length = self
                .answer_lengths
                .get(&entry.request)
                .copied()
                .unwrap_or(u32::MAX);
            if *decoded >= answer_length {
                outcomes.push((entry.request, EntryOutcome::Finished));
            } else {
                *decoded += 1;
                outcomes.push((entry.request, EntryOutcome::Decoded { tokens: 1 }));
            }
        }
        self.ended.extend(plan.ended.iter().copied());
        self.ended.extend(
            self.scheduler
                .record_step(&plan, &outcomes, &mut self.keeper),
        );
        self.plans.push(plan.clone());
        Some(plan)
    }

    pub(crate) fn run_until_idle(&mut self) {
        for _ in 0..100_000 {
            if self.step().is_none() {
                return;
            }
        }
        panic!("the scheduler never became idle");
    }

    pub(crate) fn end_reason(&self, id: u64) -> Option<EndReason> {
        self.ended
            .iter()
            .find(|ended| ended.request == RequestId(id))
            .map(|ended| ended.reason)
    }

    /// The requests in the order each first appeared in a step.
    fn order_of_first_work(&self) -> Vec<u64> {
        let mut order = Vec::new();
        for entry in self.plans.iter().flat_map(|plan| &plan.entries) {
            if !order.contains(&entry.request.0) {
                order.push(entry.request.0);
            }
        }
        order
    }
}

pub(crate) fn requests_in(plan: &StepPlan) -> Vec<u64> {
    plan.entries.iter().map(|entry| entry.request.0).collect()
}

#[test]
fn decoding_requests_share_every_step_on_their_own_sequences() {
    let mut simulation = Simulation::new(settings(4, 4096));
    for id in 0..3 {
        simulation.submit(standard(id, 10, 4));
    }

    let reading = simulation.step().expect("a first step");
    assert_eq!(requests_in(&reading), vec![0, 1, 2]);
    assert!(
        reading
            .entries
            .iter()
            .all(|entry| matches!(entry.work, PlannedWork::ReadPrompt { tokens: 10, .. }))
    );

    let decoding = simulation.step().expect("a second step");
    assert_eq!(requests_in(&decoding), vec![0, 1, 2]);
    assert!(
        decoding
            .entries
            .iter()
            .all(|entry| matches!(entry.work, PlannedWork::DecodeNext { .. })
                && entry.first_position == 10)
    );
    let mut sequences: Vec<u32> = decoding
        .entries
        .iter()
        .map(|entry| entry.sequence)
        .collect();
    sequences.dedup();
    assert_eq!(sequences.len(), 3);

    simulation.run_until_idle();
    for id in 0..3 {
        assert_eq!(simulation.end_reason(id), Some(EndReason::OutputLimit));
    }
}

#[test]
fn a_long_prompt_is_read_in_chunks_while_another_request_keeps_decoding() {
    let mut simulation = Simulation::new(settings(4, 4096));
    simulation.submit(standard(0, 10, 64));
    simulation.step().expect("the short prompt is read");
    simulation.submit(standard(1, 1000, 4));

    let mut chunks = Vec::new();
    for _ in 0..4 {
        let plan = simulation.step().expect("a step");
        assert_eq!(plan.entries[0].request, RequestId(0));
        assert_eq!(
            plan.entries[0].work,
            PlannedWork::DecodeNext { draft_budget: 0 }
        );
        let PlannedWork::ReadPrompt { tokens } = plan.entries[1].work else {
            panic!("the long prompt is read in the same step: {plan:?}");
        };
        chunks.push((plan.entries[1].first_position, tokens));
    }
    assert_eq!(chunks, vec![(0, 256), (256, 256), (512, 256), (768, 232)]);
}

#[test]
fn an_exact_request_is_alone_in_each_of_its_steps_and_takes_turns_with_the_rest() {
    let mut simulation = Simulation::new(settings(4, 4096));
    simulation.submit(standard(0, 10, 8));
    simulation.submit(standard(1, 10, 8));
    simulation.submit(request(2, RequestClass::Exact, 10, 8));
    simulation.run_until_idle();

    let mut exact_steps = 0;
    for plan in &simulation.plans {
        let requests = requests_in(plan);
        if requests.contains(&2) {
            assert_eq!(requests, vec![2], "an exact request shared a step");
            exact_steps += 1;
        }
    }
    assert_eq!(exact_steps, 1 + 8);
    let kinds: Vec<bool> = simulation
        .plans
        .iter()
        .filter(|plan| !plan.entries.is_empty())
        .take(6)
        .map(|plan| requests_in(plan) == vec![2])
        .collect();
    assert_eq!(kinds, vec![true, false, true, false, true, false]);
    assert_eq!(simulation.end_reason(2), Some(EndReason::OutputLimit));
}

#[test]
fn waiting_requests_are_admitted_exact_first_then_longest_cached_prefix_then_arrival() {
    let mut simulation = Simulation::new(settings(1, 4096));
    simulation.submit(standard(0, 10, 2));
    simulation
        .step()
        .expect("request 0 takes the only sequence");
    simulation.submit(standard(1, 10, 2));
    simulation.submit(request(2, RequestClass::Exact, 10, 2));
    simulation.submit(standard(3, 10, 2));
    simulation.keeper.cached_prefixes.insert(RequestId(3), 5);
    simulation.run_until_idle();

    assert_eq!(simulation.order_of_first_work(), vec![0, 2, 3, 1]);
}

#[test]
fn a_request_past_the_waiting_limit_goes_before_every_later_arrival() {
    let mut simulation = Simulation::new(settings(1, 4096));
    simulation.submit(standard(0, 10, 2));
    simulation
        .step()
        .expect("request 0 takes the only sequence");
    simulation.submit(standard(1, 10, 2));
    simulation.now = Duration::from_secs(31);
    simulation.submit(request(2, RequestClass::Exact, 10, 2));
    simulation.run_until_idle();

    assert_eq!(simulation.order_of_first_work(), vec![0, 1, 2]);
}

#[test]
fn an_overdue_request_that_does_not_fit_holds_back_later_ones_that_would() {
    let mut simulation = Simulation::new(settings(4, 1000));
    simulation.submit(standard(0, 584, 40));
    simulation.step().expect("request 0 is admitted");
    simulation.submit(standard(1, 484, 4));
    simulation.now = Duration::from_secs(31);
    simulation.submit(standard(2, 50, 4));

    let plan = simulation.step().expect("a step");
    assert_eq!(requests_in(&plan), vec![0]);
    assert_eq!(simulation.scheduler.waiting_count(), 2);

    simulation.run_until_idle();
    assert_eq!(simulation.order_of_first_work(), vec![0, 1, 2]);
}

/// specs/0144, LCF-12: an image under M-RoPE takes fewer positions than cells, and the prompt is
/// fitted by the cells it fills.
#[test]
fn a_prompt_is_fitted_by_its_cells_not_its_positions() {
    let mut scheduler = Scheduler::new(settings(1, 100));
    let image_prompt = NewRequest {
        prompt_cells: 120,
        ..standard(0, 20, 4)
    };
    assert_eq!(
        scheduler.submit(image_prompt, Duration::ZERO),
        Err(SubmitError::NeverFits {
            needed: 121,
            context_cells: 100
        })
    );
}

#[test]
fn submissions_that_cannot_be_served_are_refused() {
    let mut scheduler = Scheduler::new(SchedulerSettings {
        max_waiting: 1,
        ..settings(1, 100)
    });
    assert_eq!(
        scheduler.submit(standard(0, 100, 4), Duration::ZERO),
        Err(SubmitError::NeverFits {
            needed: 101,
            context_cells: 100
        })
    );
    assert_eq!(
        scheduler.submit(standard(0, 0, 4), Duration::ZERO),
        Err(SubmitError::NothingToRead)
    );
    assert_eq!(
        scheduler.submit(standard(0, 10, 0), Duration::ZERO),
        Err(SubmitError::NoOutputAllowed)
    );
    scheduler
        .submit(standard(0, 10, 4), Duration::ZERO)
        .expect("the first request waits");
    assert_eq!(
        scheduler.submit(standard(0, 10, 4), Duration::ZERO),
        Err(SubmitError::DuplicateRequest(RequestId(0)))
    );
    scheduler
        .submit(standard(1, 10, 4), Duration::ZERO)
        .expect("one request may wait behind the one the free sequence is for");
    assert_eq!(
        scheduler.submit(standard(2, 10, 4), Duration::ZERO),
        Err(SubmitError::QueueFull { waiting: 1 })
    );
}

#[test]
fn a_request_is_admitted_only_when_its_prompt_and_output_reserve_fit() {
    let mut simulation = Simulation::new(settings(4, 200));
    simulation.submit(standard(0, 100, 4));
    simulation.submit(standard(1, 100, 4));

    let plan = simulation.step().expect("a step");
    assert_eq!(requests_in(&plan), vec![0]);
    assert_eq!(simulation.scheduler.running_count(), 1);
    assert_eq!(simulation.scheduler.waiting_count(), 1);

    simulation.run_until_idle();
    assert_eq!(simulation.order_of_first_work(), vec![0, 1]);
    assert_eq!(simulation.end_reason(1), Some(EndReason::OutputLimit));
}

#[test]
fn the_most_recently_admitted_request_is_suspended_when_cells_run_out_and_finishes_later() {
    let mut simulation = Simulation::new(settings(4, 300));
    simulation.submit(standard(0, 100, 200));
    simulation.submit(standard(1, 100, 200));
    simulation.run_until_idle();

    let suspensions: Vec<&StepPlan> = simulation
        .plans
        .iter()
        .filter(|plan| !plan.suspended.is_empty())
        .collect();
    assert_eq!(suspensions.len(), 1);
    assert_eq!(suspensions[0].suspended, vec![RequestId(1)]);
    assert!(
        simulation
            .keeper
            .departed
            .iter()
            .any(|(request, _, positions, how)| *request == RequestId(1)
                && *positions == 150
                && *how == Departure::Suspended)
    );
    assert_eq!(requests_in(suspensions[0]), vec![0]);

    let resumed_read = simulation
        .plans
        .iter()
        .skip_while(|plan| plan.suspended.is_empty())
        .flat_map(|plan| &plan.entries)
        .find(|entry| entry.request == RequestId(1))
        .expect("request 1 is resumed");
    assert_eq!(resumed_read.first_position, 0);
    assert_eq!(
        resumed_read.work,
        PlannedWork::ReadPrompt { tokens: 151 },
        "it reads its prompt, the 50 tokens it had answered and the one it had chosen"
    );
    assert_eq!(simulation.end_reason(0), Some(EndReason::OutputLimit));
    assert_eq!(simulation.end_reason(1), Some(EndReason::OutputLimit));
    assert_eq!(simulation.decoded[&RequestId(0)], 200);
    assert_eq!(simulation.decoded[&RequestId(1)], 200);
}

#[test]
fn an_exact_request_is_never_the_one_suspended() {
    let mut simulation = Simulation::new(settings(4, 300));
    simulation.submit(standard(0, 100, 200));
    simulation.submit(request(1, RequestClass::Exact, 100, 200));
    simulation.run_until_idle();

    let suspended: Vec<RequestId> = simulation
        .plans
        .iter()
        .flat_map(|plan| plan.suspended.iter().copied())
        .collect();
    assert!(!suspended.is_empty());
    assert!(suspended.iter().all(|request| *request == RequestId(0)));
    assert_eq!(simulation.end_reason(1), Some(EndReason::OutputLimit));
    assert_eq!(simulation.end_reason(0), Some(EndReason::OutputLimit));
}

#[test]
fn a_cancelled_request_frees_its_sequence_in_the_next_step() {
    let mut simulation = Simulation::new(settings(1, 4096));
    simulation.submit(standard(0, 10, 100));
    simulation.submit(standard(1, 10, 2));
    let first = simulation.step().expect("request 0 runs");
    let sequence = first.entries[0].sequence;

    assert!(simulation.scheduler.cancel(RequestId(0)));
    let next = simulation.step().expect("a step");

    assert!(simulation.keeper.departed.contains(&(
        RequestId(0),
        sequence,
        10,
        Departure::Cancelled
    )));
    assert_eq!(requests_in(&next), vec![1]);
    assert_eq!(next.entries[0].sequence, sequence);
    assert!(!simulation.scheduler.cancel(RequestId(0)));
}

#[test]
fn a_cancelled_waiting_request_never_runs() {
    let mut simulation = Simulation::new(settings(1, 4096));
    simulation.submit(standard(0, 10, 2));
    simulation.submit(standard(1, 10, 2));
    assert!(simulation.scheduler.cancel(RequestId(1)));
    simulation.run_until_idle();
    assert_eq!(simulation.order_of_first_work(), vec![0]);
}

#[test]
fn a_request_that_fills_the_context_alone_ends_as_context_full() {
    let mut simulation = Simulation::new(settings(4, 120));
    simulation.submit(standard(0, 100, 100));
    simulation.run_until_idle();

    assert_eq!(simulation.end_reason(0), Some(EndReason::ContextFull));
    assert_eq!(simulation.decoded[&RequestId(0)], 20);
}

#[test]
fn an_answer_that_ends_itself_frees_its_sequence_for_the_next_request() {
    let mut simulation = Simulation::new(settings(1, 4096));
    simulation.answer_lengths.insert(RequestId(0), 3);
    simulation.submit(standard(0, 10, 100));
    simulation.submit(standard(1, 10, 2));
    simulation.run_until_idle();

    assert_eq!(simulation.end_reason(0), Some(EndReason::Finished));
    assert_eq!(simulation.decoded[&RequestId(0)], 3);
    assert_eq!(simulation.end_reason(1), Some(EndReason::OutputLimit));
}

/// A reserve as large as the context must not keep a request waiting for
/// cells that can never be free.
#[test]
fn a_request_whose_reserve_exceeds_the_context_is_still_admitted_alone() {
    let context_cells = 64;
    let mut scheduler = Scheduler::new(SchedulerSettings {
        output_reserve_cells: context_cells,
        ..settings(1, context_cells)
    });
    let mut keeper = RecordingKeeper::default();
    scheduler
        .submit(standard(1, 20, 2048), Duration::ZERO)
        .expect("the prompt fits the context");

    let plan = scheduler.plan_step(Duration::ZERO, &mut keeper);

    assert!(plan.is_some(), "the request was left waiting");
    assert_eq!(keeper.started, vec![(RequestId(1), 0)]);
}

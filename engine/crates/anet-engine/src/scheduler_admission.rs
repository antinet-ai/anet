//! Which waiting request takes a sequence next (specs/0063, SCH-6, SCH-7 and
//! SCH-9; specs/0172, FIM-30, FIM-31 and FIM-33).

use std::time::Duration;

use crate::scheduler::Scheduler;
use crate::scheduler_state::{PlaceInQueue, Running, Waiting};
use crate::scheduler_types::{RequestClass, RequestId, SequenceKeeper, StepPlan};

/// How long a request that waited for a completion, or longer than the
/// waiting limit, computes before it may be suspended for the next
/// completion (FIM-31, FIM-33).
const UNDISTURBED_AFTER_A_WAIT: Duration = Duration::from_secs(2);

/// The order of admission, the first first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Turn {
    /// Suspended for a completion that ended, before a request past the
    /// waiting limit.
    NextBeforeOverdue,
    Overdue,
    Exact,
    Next,
    Completion,
    Standard,
}

impl Scheduler {
    /// The free sequences a request of `class` may take, the one to take
    /// first in front.
    pub(crate) fn free_sequences_for(&self, class: RequestClass) -> impl Iterator<Item = u32> {
        let is_free = |sequence: &u32| {
            self.running
                .iter()
                .all(|running| running.sequence != *sequence)
        };
        let is_kept = |sequence: &u32| {
            self.waiting
                .iter()
                .any(|waiting| waiting.kept_sequence() == Some(*sequence))
        };
        let (kept, open): (Vec<u32>, Vec<u32>) = (0..self.settings.sequence_count)
            .filter(is_free)
            .partition(is_kept);
        let completion_sequence = self
            .settings
            .has_completion_sequence
            .then_some(self.settings.sequence_count);
        let another_waits = self
            .waiting
            .iter()
            .any(|waiting| waiting.request.class != RequestClass::Completion);
        let sequences = match (class, completion_sequence) {
            (RequestClass::Exact, _) => [open, kept].concat(),
            (RequestClass::Standard, _) | (RequestClass::Completion, None) => open,
            (RequestClass::Completion, Some(own)) if is_free(&own) => vec![own],
            (RequestClass::Completion, Some(_)) if another_waits => Vec::new(),
            (RequestClass::Completion, Some(_)) => open,
        };
        sequences.into_iter()
    }

    fn free_sequence_for(&self, waiting: &Waiting) -> Option<u32> {
        let is_free = |sequence: &u32| {
            self.running
                .iter()
                .all(|running| running.sequence != *sequence)
        };
        waiting
            .kept_sequence()
            .filter(is_free)
            .or_else(|| self.free_sequences_for(waiting.request.class).next())
    }

    /// Takes the last step's time off what each of its requests must still
    /// compute undisturbed.
    pub(crate) fn count_time_computed(&mut self, now: Duration) {
        let step_took = now.saturating_sub(self.last_step.planned_at);
        for running in &mut self.running {
            if self.last_step.requests.contains(&running.request.id) {
                running.undisturbed_for = running.undisturbed_for.saturating_sub(step_took);
            }
        }
    }

    /// Moves up the requests whose completion has ended. The time they
    /// waited for it does not count towards the waiting limit (FIM-33).
    fn end_waits_for_completions(&mut self, now: Duration) {
        let ended: Vec<RequestId> = self
            .waiting
            .iter()
            .filter_map(|waiting| match waiting.place {
                PlaceInQueue::BehindCompletion { completion, .. } => Some(completion),
                PlaceInQueue::Ordinary | PlaceInQueue::Next { .. } => None,
            })
            .filter(|completion| !self.knows(*completion))
            .collect();
        for waiting in &mut self.waiting {
            if let PlaceInQueue::BehindCompletion {
                completion,
                since,
                sequence,
            } = waiting.place
                && ended.contains(&completion)
            {
                waiting.arrived_at += now.saturating_sub(since);
                waiting.place = PlaceInQueue::Next { sequence };
            }
        }
    }

    fn admission_order(
        &self,
        now: Duration,
        keeper: &mut dyn SequenceKeeper,
    ) -> Vec<(Turn, Waiting)> {
        let is_overdue = |waiting: &Waiting| {
            waiting.request.class != RequestClass::Completion
                && now.saturating_sub(waiting.arrived_at) >= self.settings.waiting_limit
        };
        let candidates: Vec<&Waiting> = self
            .waiting
            .iter()
            .filter(|waiting| !matches!(waiting.place, PlaceInQueue::BehindCompletion { .. }))
            .collect();
        let another_is_overdue = candidates.iter().any(|waiting| {
            waiting.place == PlaceInQueue::Ordinary
                && waiting.request.class == RequestClass::Standard
                && is_overdue(waiting)
        });
        let mut order: Vec<(Turn, u32, Waiting)> = candidates
            .into_iter()
            .map(|waiting| {
                let turn = match (waiting.place, waiting.request.class) {
                    (PlaceInQueue::Next { .. }, _) if another_is_overdue => Turn::NextBeforeOverdue,
                    (PlaceInQueue::Next { .. }, _) => Turn::Next,
                    _ if is_overdue(waiting) => Turn::Overdue,
                    (_, RequestClass::Exact) => Turn::Exact,
                    (_, RequestClass::Completion) => Turn::Completion,
                    (_, RequestClass::Standard) => Turn::Standard,
                };
                let still_to_read = if turn == Turn::Overdue {
                    0
                } else {
                    u32::MAX - keeper.cached_prefix_of(waiting.request.id)
                };
                (turn, still_to_read, *waiting)
            })
            .collect();
        order.sort_by_key(|(turn, still_to_read, waiting)| {
            (*turn, *still_to_read, waiting.arrival_number)
        });
        order
            .into_iter()
            .map(|(turn, _, waiting)| (turn, waiting))
            .collect()
    }

    /// Gives sequences to waiting requests in their turn. Where one that
    /// others may not pass has a sequence and lacks cells, nothing behind it
    /// is admitted.
    pub(crate) fn admit_waiting(
        &mut self,
        now: Duration,
        plan: &mut StepPlan,
        keeper: &mut dyn SequenceKeeper,
    ) {
        self.end_waits_for_completions(now);
        let nothing_can_start = self
            .waiting
            .iter()
            .all(|waiting| self.free_sequence_for(waiting).is_none());
        if nothing_can_start {
            return;
        }
        for (turn, candidate) in self.admission_order(now, keeper) {
            let may_be_passed = matches!(turn, Turn::Exact | Turn::Standard);
            let Some(sequence) = self.free_sequence_for(&candidate) else {
                continue;
            };
            let claim = self.claimed_cells(&candidate.request, 0);
            let needed = claim + self.cells_left_beside(&candidate);
            let mut fits = needed <= self.free_cells_evicting_for(needed, keeper);
            if !fits && turn == Turn::Completion {
                fits = self.make_room_for(&candidate, claim, now, plan, keeper);
            }
            if !fits {
                if may_be_passed || self.waits_for_more_than_completions(turn, needed, keeper) {
                    continue;
                }
                break;
            }
            let undisturbed_for = match turn {
                Turn::NextBeforeOverdue | Turn::Next | Turn::Overdue => UNDISTURBED_AFTER_A_WAIT,
                Turn::Exact | Turn::Completion | Turn::Standard => Duration::ZERO,
            };
            self.start(&candidate, sequence, undisturbed_for, keeper);
        }
    }

    /// Whether a request that was suspended for a completion would not fit
    /// even if none were running: another chat has grown since, and until
    /// it ends completions are answered (FIM-31).
    fn waits_for_more_than_completions(
        &self,
        turn: Turn,
        needed: u64,
        keeper: &dyn SequenceKeeper,
    ) -> bool {
        let free_without_completions = self.free_cells(keeper) + self.cells_of_completions();
        matches!(turn, Turn::NextBeforeOverdue | Turn::Next) && needed > free_without_completions
    }

    fn start(
        &mut self,
        candidate: &Waiting,
        sequence: u32,
        undisturbed_for: Duration,
        keeper: &mut dyn SequenceKeeper,
    ) {
        self.waiting
            .retain(|waiting| waiting.request.id != candidate.request.id);
        let cached_prefix_tokens = keeper
            .start_sequence(candidate.request.id, sequence)
            .min(candidate.request.prompt_tokens - 1);
        self.running.push(Running {
            request: candidate.request,
            arrived_at: candidate.arrived_at,
            arrival_number: candidate.arrival_number,
            admission_number: self.admissions,
            sequence,
            cached_prefix_tokens,
            prompt_tokens_read: 0,
            decoded_tokens: 0,
            cancelled: false,
            undisturbed_for,
        });
        self.admissions += 1;
    }
}

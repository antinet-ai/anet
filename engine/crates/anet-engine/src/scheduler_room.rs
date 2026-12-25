//! How running requests make room for one another in the context
//! (specs/0063, SCH-10; specs/0172, FIM-31 to FIM-33).

use std::time::Duration;

use crate::scheduler::Scheduler;
use crate::scheduler_state::{PlaceInQueue, Running, Waiting};
use crate::scheduler_types::{
    Departure, EndReason, EndedRequest, LeavingSequence, NewRequest, RequestClass, RequestId,
    SequenceKeeper, StepPlan,
};

impl Scheduler {
    /// Makes room for the next token of each of `decoding` (SCH-10): cached
    /// prefixes are evicted first; then those past their reserve that still
    /// lack a cell are served one decision at a time. Returns the requests
    /// that decode nothing in this step because a completion has the cells.
    pub(crate) fn free_cells_for_decoding(
        &mut self,
        decoding: &[RequestId],
        now: Duration,
        plan: &mut StepPlan,
        keeper: &mut dyn SequenceKeeper,
    ) -> Vec<RequestId> {
        let mut held_back = Vec::new();
        loop {
            let past_their_reserve: Vec<Running> = self
                .running
                .iter()
                .filter(|running| decoding.contains(&running.request.id))
                .filter(|running| !held_back.contains(&running.request.id))
                .filter(|running| self.is_past_its_reserve(running))
                .copied()
                .collect();
            let cells_needed = past_their_reserve.len() as u64;
            if cells_needed <= self.free_cells_evicting_for(cells_needed, keeper) {
                return held_back;
            }
            let a_completion_runs = self
                .running
                .iter()
                .any(|running| running.request.class == RequestClass::Completion);
            if a_completion_runs {
                self.yield_to_a_completion(&past_their_reserve, &mut held_back, now, plan, keeper);
            } else {
                self.yield_among_the_others(&past_their_reserve, plan, keeper);
            }
        }
    }

    /// The most recently admitted standard request is suspended, and where
    /// there is none beside another, the requests that lack a cell end.
    fn yield_among_the_others(
        &mut self,
        lacking_a_cell: &[Running],
        plan: &mut StepPlan,
        keeper: &mut dyn SequenceKeeper,
    ) {
        let most_recent_standard = latest_admitted(self.running.iter().filter(is_standard));
        match most_recent_standard {
            Some(victim) if self.running.len() > 1 => {
                self.suspend(victim, PlaceInQueue::Ordinary, plan, keeper);
            }
            _ => {
                for running in lacking_a_cell {
                    self.end_as_full(running.request.id, plan, keeper);
                }
            }
        }
    }

    /// A chat whose state can be kept waits for the completion to end, any
    /// other request only pauses. A completion ends where its own cells and
    /// those of requests that may not be moved fill the context (FIM-18).
    /// Each call takes one request out of the way, and a completion that is
    /// left computes, so the others go on in the end.
    fn yield_to_a_completion(
        &mut self,
        lacking_a_cell: &[Running],
        held_back: &mut Vec<RequestId>,
        now: Duration,
        plan: &mut StepPlan,
        keeper: &mut dyn SequenceKeeper,
    ) {
        let completions = || {
            lacking_a_cell
                .iter()
                .chain(&self.running)
                .filter(is_completion)
        };
        let waits_for = completions().next().map(|running| running.request.id);
        let mut may_leave: Vec<Running> = self
            .running
            .iter()
            .filter(is_standard)
            .filter(|running| running.undisturbed_for.is_zero())
            .copied()
            .collect();
        may_leave.sort_by_key(|running| std::cmp::Reverse(running.admission_number));
        let victim = may_leave
            .into_iter()
            .find(|running| keeper.can_keep_all(&[leaving(running)]));
        if let (Some(victim), Some(completion)) = (victim, waits_for) {
            let place = PlaceInQueue::BehindCompletion {
                completion,
                since: now,
                sequence: victim.sequence,
            };
            self.suspend(victim, place, plan, keeper);
            return;
        }
        let pauses = latest_admitted(lacking_a_cell.iter().filter(|it| !is_completion(it)));
        if let Some(running) = pauses {
            held_back.push(running.request.id);
            return;
        }
        if let Some(completion) = latest_admitted(lacking_a_cell.iter()) {
            self.end_as_full(completion.request.id, plan, keeper);
            held_back.clear();
        }
    }

    fn end_as_full(
        &mut self,
        request: RequestId,
        plan: &mut StepPlan,
        keeper: &mut dyn SequenceKeeper,
    ) {
        self.remove_running(request, Departure::Ended, keeper);
        plan.ended.push(EndedRequest {
            request,
            reason: EndReason::ContextFull,
        });
    }

    fn is_past_its_reserve(&self, running: &Running) -> bool {
        running.decoded_tokens >= self.output_reserve_of(&running.request)
    }

    /// The cells that must stay free beside `candidate` once it starts. A
    /// completion leaves another reserve to every request that has used up
    /// its own, or completions one after another would leave it no cell. A
    /// standard request leaves what those need that were suspended for a
    /// completion and go before it, beyond what the completions give back
    /// (FIM-33).
    pub(crate) fn cells_left_beside(&self, candidate: &Waiting) -> u64 {
        match candidate.request.class {
            RequestClass::Exact => 0,
            RequestClass::Standard if candidate.kept_sequence().is_some() => 0,
            RequestClass::Completion => self
                .running
                .iter()
                .map(|running| self.next_reserve_of(running))
                .sum(),
            RequestClass::Standard => self
                .waiting
                .iter()
                .filter(|waiting| waiting.kept_sequence().is_some())
                .map(|waiting| self.claimed_cells(&waiting.request, 0))
                .sum::<u64>()
                .saturating_sub(self.cells_of_completions()),
        }
    }

    pub(crate) fn cells_of_completions(&self) -> u64 {
        self.running
            .iter()
            .filter(is_completion)
            .map(|running| self.claimed_cells(&running.request, running.decoded_tokens))
            .sum()
    }

    fn next_reserve_of(&self, running: &Running) -> u64 {
        if !self.is_past_its_reserve(running) {
            return 0;
        }
        let answer_left = running.request.output_limit - running.decoded_tokens;
        u64::from(answer_left.min(self.settings.output_reserve_cells))
    }

    /// Suspends standard requests, the most recently admitted first, until
    /// `claim` cells are free for `completion` (FIM-32). It suspends none
    /// where that would not be enough. Returns whether the cells are free.
    pub(crate) fn make_room_for(
        &mut self,
        completion: &Waiting,
        claim: u64,
        now: Duration,
        plan: &mut StepPlan,
        keeper: &mut dyn SequenceKeeper,
    ) -> bool {
        let mut needed = claim + self.cells_left_beside(completion);
        let mut free = self.free_cells(keeper);
        let mut standard: Vec<Running> = self
            .running
            .iter()
            .filter(is_standard)
            .filter(|running| running.undisturbed_for.is_zero())
            .copied()
            .collect();
        standard.sort_by_key(|running| std::cmp::Reverse(running.admission_number));
        let mut victims = Vec::new();
        let mut leave_together = Vec::new();
        for running in standard {
            if free >= needed {
                break;
            }
            leave_together.push(leaving(&running));
            if keeper.can_keep_all(&leave_together) {
                free += self.claimed_cells(&running.request, running.decoded_tokens);
                needed -= self.next_reserve_of(&running);
                victims.push(running);
            } else {
                leave_together.pop();
            }
        }
        if free < needed {
            return false;
        }
        for victim in victims {
            let place = PlaceInQueue::BehindCompletion {
                completion: completion.request.id,
                since: now,
                sequence: victim.sequence,
            };
            self.suspend(victim, place, plan, keeper);
        }
        true
    }

    fn suspend(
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
        let answered = victim.decoded_tokens
            + if victim.is_decoding() {
                keeper.read_chosen_token_again(victim.request.id)
            } else {
                0
            };
        plan.suspended.push(victim.request.id);
        self.waiting.push(Waiting {
            request: NewRequest {
                prompt_tokens: victim.request.prompt_tokens + answered,
                prompt_cells: victim.request.prompt_cells + answered,
                output_limit: victim.request.output_limit - answered,
                ..victim.request
            },
            arrived_at: victim.arrived_at,
            arrival_number: victim.arrival_number,
            place,
        });
    }
}

fn is_standard(running: &&Running) -> bool {
    running.request.class == RequestClass::Standard
}

fn is_completion(running: &&Running) -> bool {
    running.request.class == RequestClass::Completion
}

fn latest_admitted<'a>(running: impl Iterator<Item = &'a Running>) -> Option<Running> {
    running
        .max_by_key(|running| running.admission_number)
        .copied()
}

fn leaving(running: &Running) -> LeavingSequence {
    LeavingSequence {
        request: running.request.id,
        sequence: running.sequence,
        positions: running.next_position(),
    }
}

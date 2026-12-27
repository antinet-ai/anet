//! The engine thread's side of the scheduler's sequences (specs/0063,
//! PCH-2, PCH-3 and PCH-5; specs/0065, HPS-1 to HPS-6).

use std::collections::{HashMap, HashSet};

use anet_engine::{Departure, EntryKind, LeavingSequence, RequestId, SequenceKeeper, Suspending};
use tracing::info;

use crate::engine_request::ActiveRequest;
use crate::errors::SharedStepError;
use crate::prefix_store::{Leaving, PrefixStore, Start, Stored};
use crate::prompt_tokens::PositionKey;
use crate::shared_steps::SharedStepContext;
use crate::stops_on_the_way::StopsOnTheWay;

/// What the store keeps `request` as, whose completions are `completions`.
pub(crate) fn kind_of(request: RequestId, completions: &HashSet<RequestId>) -> EntryKind {
    if completions.contains(&request) {
        EntryKind::Completion
    } else {
        EntryKind::Chat
    }
}

/// The engine thread's side of the scheduler's sequences: it empties and
/// fills the running sequences and keeps finished ones in the prefix
/// store, outside the context.
pub(crate) struct EngineKeeper<'a, 'model> {
    pub(crate) context: &'a mut SharedStepContext<'model>,
    pub(crate) prefix_store: &'a mut PrefixStore,
    pub(crate) active: &'a mut HashMap<RequestId, ActiveRequest>,
    /// Those of `active` that are text completions.
    pub(crate) completions: &'a HashSet<RequestId>,
    /// The first failure of a context change; the step that follows is
    /// not run and every request fails with it.
    pub(crate) first_error: &'a mut Option<SharedStepError>,
}

impl EngineKeeper<'_, '_> {
    fn note(&mut self, result: Result<(), SharedStepError>) {
        if let Err(error) = result {
            self.first_error.get_or_insert(error);
        }
    }

    /// A request may end while it waits, which no sequence tells of.
    fn let_go_of_requests_that_left(&mut self) {
        let active = &*self.active;
        self.prefix_store
            .keep_holds_where(|request| active.contains_key(&request));
    }
}

impl SequenceKeeper for EngineKeeper<'_, '_> {
    /// Stored prefixes hold no context cells (HPS-1).
    fn cached_cells(&self) -> u64 {
        0
    }

    fn release_cached_cells(&mut self, _cells: u64) -> u64 {
        0
    }

    fn cached_prefix_of(&mut self, request: RequestId) -> u32 {
        let Some(active_request) = self.active.get(&request) else {
            return 0;
        };
        if !active_request.reads_from_cache {
            return 0;
        }
        let keys = active_request.position_keys(active_request.positions_to_read());
        self.prefix_store
            .longest_prefix(&active_request.owner, &keys)
    }

    fn can_keep_all(&mut self, leaving: &[LeavingSequence]) -> bool {
        let every_request_goes_on = leaving.iter().all(|leaving| {
            self.active.get(&leaving.request).is_some_and(|request| {
                request.may_be_kept()
                    && request.reads_from_cache
                    && self
                        .prefix_store
                        .goes_on_from(leaving.positions, request.positions_to_read())
            })
        });
        if !every_request_goes_on {
            return false;
        }
        self.let_go_of_requests_that_left();
        let states: Result<Vec<Suspending<'_, PositionKey>>, SharedStepError> = leaving
            .iter()
            .filter_map(|leaving| Some((leaving, self.active.get(&leaving.request)?)))
            .map(|(leaving, request)| {
                Ok(Suspending {
                    owner: &request.owner,
                    keys: request.position_keys(leaving.positions),
                    bytes: self.context.sequence_state_bytes(leaving.sequence)?,
                })
            })
            .collect();
        match states {
            Ok(states) => self.prefix_store.can_hold_all(&states),
            Err(error) => {
                self.first_error.get_or_insert(error);
                false
            }
        }
    }

    fn start_sequence(&mut self, request: RequestId, sequence: u32) -> u32 {
        let Some(active_request) = self.active.get_mut(&request) else {
            return 0;
        };
        self.context
            .begin_answer(sequence, active_request.drafter_failed);
        let owner = active_request.owner.as_str();
        let keys = active_request.position_keys(active_request.positions_to_read());
        let is_its_first_start = active_request.starts_for_the_first_time();
        // Judged before a state stored on the way can push out the one that
        // tells of the answer (specs/0176, RDO-4).
        let came_back = is_its_first_start
            .then(|| self.prefix_store.holds_the_answer_as_computed(owner, &keys));
        let longest_shared_run = self
            .prefix_store
            .longest_shared_run(owner, &keys)
            .unwrap_or(0);
        let start = if active_request.reads_from_cache {
            // The last position is always read, for its logits.
            let most_usable = (keys.len() as u32).saturating_sub(1);
            let of_the_caller = Stored {
                owner,
                kind: kind_of(request, self.completions),
            };
            let restored = self.prefix_store.restore(
                of_the_caller,
                &keys,
                most_usable,
                self.context,
                sequence,
            );
            // Its state is in the context again.
            self.prefix_store
                .keep_holds_where(|waiting| waiting != request);
            match restored {
                Ok(start) => start,
                Err(error) => {
                    active_request.note_cached_positions(0);
                    self.first_error.get_or_insert(error);
                    return 0;
                }
            }
        } else {
            Start::FROM_NOTHING
        };
        if active_request.may_be_kept() {
            let owner = active_request.owner.as_str();
            let head = active_request
                .shared_head_end
                .filter(|head| *head > start.positions);
            let fork = self
                .prefix_store
                .fork_position(owner, &keys, start.positions);
            let (passed, ahead): (Option<u32>, Option<u32>) = match active_request.save_point_at {
                Some(position) if position < start.positions => (Some(position), None),
                save_point_at => (None, save_point_at),
            };
            if let Some(position) = passed {
                let stored = Stored {
                    owner,
                    kind: kind_of(request, self.completions),
                };
                self.prefix_store
                    .take_over_rewind_point(request, stored, &keys, position);
            }
            active_request.stops = StopsOnTheWay::new(head.into_iter().chain(fork), ahead);
        }
        if let Some(came_back) = came_back {
            // A completion may start from a state lent its room, which is
            // no part of the run above (specs/0172, FIM-56).
            let longest_shared_run = longest_shared_run.max(start.positions);
            active_request.note_whether_the_last_answer_came_back(came_back);
            info!(
                request = request.0,
                prompt_tokens = keys.len(),
                started_at = start.positions,
                longest_shared_run,
                earlier_day = active_request.earlier_day.as_deref(),
                reason = why_not_later(active_request.reads_from_cache, start, longest_shared_run),
                "The request took its sequence"
            );
        } else {
            info!(
                request = request.0,
                positions_to_read = keys.len(),
                started_at = start.positions,
                "The request goes on after it was suspended"
            );
        }
        active_request.note_cached_positions(start.positions);
        start.positions
    }

    fn read_chosen_token_again(&mut self, request: RequestId) -> u32 {
        self.active
            .get_mut(&request)
            .map_or(0, ActiveRequest::read_chosen_token_again)
    }

    fn end_sequence(&mut self, request: RequestId, sequence: u32, positions: u32, how: Departure) {
        self.let_go_of_requests_that_left();
        let kept_request = self
            .active
            .get(&request)
            .filter(|active_request| active_request.may_be_kept());
        let prefers_its_save_point = |active_request: &ActiveRequest| match how {
            // Nobody will send back the part of an answer its caller left
            // (specs/0176, RDO-4).
            Departure::Abandoned => true,
            Departure::Ended => !active_request.last_answer_came_back(),
            Departure::Suspended | Departure::MadeRoom | Departure::Cancelled => false,
        };
        let stored = match kept_request {
            Some(active_request) if how != Departure::Cancelled => self.prefix_store.store_leaving(
                Leaving {
                    request,
                    stored: Stored {
                        owner: &active_request.owner,
                        kind: kind_of(request, self.completions),
                    },
                    keys: active_request.position_keys(positions),
                    conversation: active_request.conversation,
                    prefers_its_save_point: prefers_its_save_point(active_request),
                    goes_on: how == Departure::MadeRoom,
                },
                self.context,
                sequence,
            ),
            _ => {
                self.prefix_store.drop_pending_rewind_point(request);
                Ok(())
            }
        };
        self.note(stored);
        let emptied = self.context.remove_from(sequence, 0);
        self.note(emptied);
        if self.context.drafter_failed_for(sequence) {
            if let Some(active_request) = self.active.get_mut(&request) {
                active_request.drafter_failed = true;
            }
        }
        self.context.end_answer(sequence);
    }
}

/// Why a request did not start later than it did (specs/0176, RDO-10).
fn why_not_later(reads_from_cache: bool, start: Start, longest_shared_run: u32) -> &'static str {
    if !reads_from_cache {
        "a fresh context was asked for"
    } else if start.restore_failed {
        "a stored state could not be restored"
    } else if longest_shared_run > start.positions {
        "no stored state can be continued there"
    } else {
        "nothing more of it is stored"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reason_names_what_kept_a_request_from_starting_later() {
        let started_at = |positions| Start {
            positions,
            restore_failed: false,
        };
        let failed = Start {
            positions: 0,
            restore_failed: true,
        };
        assert_eq!(
            why_not_later(true, started_at(0), 0),
            "nothing more of it is stored"
        );
        assert_eq!(
            why_not_later(true, started_at(40), 40),
            "nothing more of it is stored"
        );
        assert_eq!(
            why_not_later(true, started_at(40), 90),
            "no stored state can be continued there"
        );
        assert_eq!(
            why_not_later(true, failed, 90),
            "a stored state could not be restored"
        );
        assert_eq!(
            why_not_later(false, started_at(0), 90),
            "a fresh context was asked for"
        );
    }
}

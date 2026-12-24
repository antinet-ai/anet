//! The engine thread's side of the scheduler's sequences (specs/0063,
//! PCH-2, PCH-3 and PCH-5; specs/0065, HPS-1 to HPS-6).

use std::collections::{HashMap, HashSet};

use anet_engine::{Departure, EntryKind, LeavingSequence, RequestId, SequenceKeeper};

use crate::engine_request::ActiveRequest;
use crate::errors::SharedStepError;
use crate::prefix_store::{PrefixStore, Stored};
use crate::shared_steps::SharedStepContext;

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
        let sequences: Vec<u32> = leaving.iter().map(|leaving| leaving.sequence).collect();
        match self.prefix_store.can_hold_all(&sequences, self.context) {
            Ok(can_hold) => can_hold,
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
        // A request suspended inside its answer has its prompt's rewind
        // point stored with the state it left.
        let reads_its_prompt_only =
            active_request.positions_to_read() == active_request.prompt_positions();
        active_request.rewind_point_at = if reads_its_prompt_only && active_request.may_be_kept() {
            self.prefix_store
                .rewind_position_for(active_request.prompt_positions())
        } else {
            None
        };
        if !active_request.reads_from_cache {
            active_request.note_cached_positions(0);
            return 0;
        }
        let keys = active_request.position_keys(active_request.positions_to_read());
        // The last position is always read, for its logits.
        let most_usable = (keys.len() as u32).saturating_sub(1);
        let restored = self.prefix_store.restore(
            &active_request.owner,
            &keys,
            most_usable,
            self.context,
            sequence,
        );
        // Its state is in the context again.
        self.prefix_store
            .keep_holds_where(|waiting| waiting != request);
        match restored {
            Ok(positions) => {
                active_request.note_cached_positions(positions);
                active_request.checkpoint_at = self
                    .prefix_store
                    .fork_position(&active_request.owner, &keys)
                    .or(active_request.shared_head_end)
                    .filter(|checkpoint| *checkpoint > positions && active_request.may_be_kept());
                positions
            }
            Err(error) => {
                active_request.note_cached_positions(0);
                self.first_error.get_or_insert(error);
                0
            }
        }
    }

    fn end_sequence(&mut self, request: RequestId, sequence: u32, positions: u32, how: Departure) {
        self.let_go_of_requests_that_left();
        let kept_request = self
            .active
            .get(&request)
            .filter(|active_request| active_request.may_be_kept());
        let kind = kind_of(request, self.completions);
        let stored = match (how, kept_request) {
            (Departure::Cancelled, _) | (_, None) => {
                self.prefix_store.drop_pending_rewind_point(request);
                Ok(())
            }
            // Its rewind point goes, as for every request that did not end
            // (specs/0129, RPR-5); the positions stay (specs/0172, FIM-28).
            (Departure::Abandoned, Some(active_request)) => {
                self.prefix_store.drop_pending_rewind_point(request);
                self.prefix_store.store(
                    Stored { owner: &active_request.owner, kind },
                    active_request.position_keys(positions),
                    self.context,
                    sequence,
                )
            }
            (Departure::Ended | Departure::Suspended, Some(active_request)) => {
                self.prefix_store.store_ended(
                    request,
                    Stored { owner: &active_request.owner, kind },
                    active_request.position_keys(positions),
                    self.context,
                    sequence,
                )
            }
            (Departure::MadeRoom, Some(active_request)) => self.prefix_store.hold(
                request,
                Stored { owner: &active_request.owner, kind },
                active_request.position_keys(positions),
                self.context,
                sequence,
            ),
        };
        self.note(stored);
        let emptied = self.context.remove_from(sequence, 0);
        self.note(emptied);
    }
}

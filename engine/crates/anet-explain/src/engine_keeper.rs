//! The engine thread's side of the scheduler's sequences (specs/0063,
//! PCH-2, PCH-3 and PCH-5; specs/0065, HPS-1 to HPS-6).

use std::collections::HashMap;

use anet_engine::{Departure, RequestId, SequenceKeeper};

use crate::engine_request::ActiveRequest;
use crate::errors::SharedStepError;
use crate::prefix_store::PrefixStore;
use crate::shared_steps::SharedStepContext;

/// The engine thread's side of the scheduler's sequences: it empties and
/// fills the running sequences and keeps finished ones in the prefix
/// store, outside the context.
pub(crate) struct EngineKeeper<'a, 'model> {
    pub(crate) context: &'a mut SharedStepContext<'model>,
    pub(crate) prefix_store: &'a mut PrefixStore,
    pub(crate) active: &'a mut HashMap<RequestId, ActiveRequest>,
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
        let kept_request = self
            .active
            .get(&request)
            .filter(|active_request| active_request.may_be_kept());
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
                    &active_request.owner,
                    active_request.position_keys(positions),
                    self.context,
                    sequence,
                )
            }
            (Departure::Ended | Departure::Suspended, Some(active_request)) => {
                self.prefix_store.store_ended(
                    request,
                    &active_request.owner,
                    active_request.position_keys(positions),
                    self.context,
                    sequence,
                )
            }
        };
        self.note(stored);
        let emptied = self.context.remove_from(sequence, 0);
        self.note(emptied);
    }
}

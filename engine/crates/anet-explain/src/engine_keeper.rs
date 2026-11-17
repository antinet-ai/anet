//! The engine thread's side of the scheduler's sequences (specs/0063,
//! PCH-1 to PCH-5).

use std::collections::HashMap;

use anet_engine::{Departure, Eviction, PrefixCache, RequestId, SequenceKeeper};

use crate::engine_request::{ActiveRequest, PositionKey};
use crate::errors::SharedStepError;
use crate::shared_steps::SharedStepContext;
use tracing::info;

/// The engine thread's side of the scheduler's sequences: it moves cells
/// between running and parking sequences and keeps the prefix cache.
pub(crate) struct EngineKeeper<'a, 'model> {
    pub(crate) context: &'a mut SharedStepContext<'model>,
    pub(crate) prefix_cache: &'a mut PrefixCache<PositionKey>,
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

    pub(crate) fn apply(&mut self, evictions: &[Eviction]) {
        for eviction in evictions {
            let removed = match eviction {
                Eviction::Truncate {
                    sequence,
                    from_position,
                } => self.context.remove_from(*sequence, *from_position),
                Eviction::Drop { sequence } => self.context.remove_from(*sequence, 0),
            };
            self.note(removed);
        }
    }
}

impl SequenceKeeper for EngineKeeper<'_, '_> {
    fn cached_cells(&self) -> u64 {
        self.prefix_cache.held_cells()
    }

    fn release_cached_cells(&mut self, cells: u64) -> u64 {
        let (freed, evictions) = self.prefix_cache.release(cells);
        self.apply(&evictions);
        freed
    }

    fn cached_prefix_of(&mut self, request: RequestId) -> u32 {
        let Some(active_request) = self.active.get(&request) else {
            return 0;
        };
        if !active_request.reads_from_cache {
            return 0;
        }
        let keys = active_request.position_keys(active_request.positions_to_read());
        self.prefix_cache
            .longest_prefix(&active_request.owner, &keys)
            .map_or(0, |prefix| prefix.positions)
    }

    fn start_sequence(&mut self, request: RequestId, sequence: u32) -> u32 {
        let Some(active_request) = self.active.get_mut(&request) else {
            return 0;
        };
        if !active_request.reads_from_cache {
            active_request.note_cached_positions(0);
            return 0;
        }
        let keys = active_request.position_keys(active_request.positions_to_read());
        // The last position is always read, for its logits.
        let most_usable = (keys.len() as u32).saturating_sub(1);
        let shared = self
            .prefix_cache
            .use_prefix(&active_request.owner, &keys)
            .map(|prefix| (prefix.sequence, prefix.positions.min(most_usable)))
            .filter(|(_, positions)| *positions > 0);
        let Some((cached_sequence, positions)) = shared else {
            active_request.note_cached_positions(0);
            return 0;
        };
        let shared = self
            .context
            .share_prefix(cached_sequence, sequence, positions)
            .and_then(|()| self.context.can_continue_at(sequence, positions))
            .and_then(|can_continue| {
                if can_continue {
                    return Ok(positions);
                }
                // The cached prefix lost cells the rest of the prompt
                // attends to, so the prompt is read anew (PCH-5).
                info!(
                    request = request.0,
                    positions, "A cached prefix could not be restored exactly and was not used"
                );
                self.context.remove_from(sequence, 0).map(|()| 0)
            });
        match shared {
            Ok(positions) => {
                active_request.note_cached_positions(positions);
                positions
            }
            Err(error) => {
                self.first_error.get_or_insert(error);
                0
            }
        }
    }

    fn end_sequence(&mut self, request: RequestId, sequence: u32, positions: u32, how: Departure) {
        let parking = match (how, self.active.get(&request)) {
            (Departure::Cancelled, _) | (_, None) => None,
            (Departure::Ended | Departure::Suspended, Some(active_request)) => {
                self.prefix_cache.park(
                    &active_request.owner,
                    active_request.position_keys(positions),
                    active_request.prompt_positions().min(positions),
                )
            }
        };
        if let Some(parking) = parking {
            self.apply(&parking.evictions);
            let parked = self
                .context
                .share_prefix(sequence, parking.sequence, positions);
            self.note(parked);
        }
        let emptied = self.context.remove_from(sequence, 0);
        self.note(emptied);
    }
}

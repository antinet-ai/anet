//! The stored prefixes of one chat model (specs/0065, HPS-1 to HPS-7):
//! finished sequences kept as the runtime sequence states in host memory,
//! outside the model's context, so that no answer's tokens attend over
//! them. The index decides what is kept and found; this holds the states
//! and moves them in and out of the context.

use std::collections::HashMap;

use anet_engine::{
    Continuation, EntryKind, Keeping, PrefixCache, RequestId, StoredPrefix, Suspending,
};
use anet_lm::context::session::SeqState;
use tracing::info;

use crate::budget::MemoryReservation;
use crate::errors::{InitWorkerError, SharedStepError};
use crate::llm::Model;
use crate::prompt_tokens::PositionKey;
use crate::shared_steps::SharedStepContext;

#[path = "prefix_store_save_points.rs"]
mod save_points;

pub(crate) use save_points::Leaving;

/// The part of a sequence's state that cannot be cut at a position, saved
/// when the sequence held `positions` positions (specs/0176, RDO-2).
struct RewindPoint {
    /// What the request that took it is.
    kind: EntryKind,
    positions: u32,
    state: SeqState,
    /// What the index counts for it.
    charged_bytes: u64,
}

struct StoredState {
    positions: u32,
    state: SeqState,
}

/// What a request found in the store when it took its sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Start {
    /// The positions the sequence then holds.
    pub(crate) positions: u32,
    /// Whether a state was found that could not be put back or continued.
    pub(crate) restore_failed: bool,
}

impl Start {
    pub(crate) const FROM_NOTHING: Self = Self {
        positions: 0,
        restore_failed: false,
    };
    const AFTER_A_FAILED_RESTORE: Self = Self {
        positions: 0,
        restore_failed: true,
    };
}

pub(crate) struct PrefixStore {
    index: PrefixCache<PositionKey>,
    states: HashMap<u64, StoredState>,
    /// The rewind point of a stored state, under the state's handle.
    rewind_points: HashMap<u64, RewindPoint>,
    /// The rewind points of requests whose sequences have not ended.
    pending_rewind_points: HashMap<RequestId, RewindPoint>,
    /// Whether a request's rewind point is saved on its way through the
    /// prompt: on a model that continues a state at its end only
    /// (specs/0176, RDO-2).
    keeps_rewind_points: bool,
    /// Wiped buffers of states that left the store, kept for the next
    /// store instead of handed back to the allocator, within the store's
    /// byte limit beside what it holds (specs/0077, EFM-13; specs/0128,
    /// PSA-2).
    spare_buffers: Vec<SeqState>,
    byte_limit: u64,
    /// Whether a request's state is also stored where its conversation's
    /// head ends, for a model that continues a state at its end only
    /// (specs/0077, EFM-11).
    stores_shared_heads: bool,
    continuation: Continuation,
    memory: Option<MemoryReservation>,
}

/// Whose state is stored and for what.
#[derive(Clone, Copy)]
pub(crate) struct Stored<'a> {
    pub(crate) owner: &'a str,
    pub(crate) kind: EntryKind,
}

/// A state about to be stored.
struct ToStore<'a> {
    owner: &'a str,
    keys: Vec<PositionKey>,
    /// What was computed past `keys`, where the state was cut.
    computed_after: Vec<PositionKey>,
    rewind_point: Option<RewindPoint>,
    keeping: Keeping,
}

impl PrefixStore {
    /// What a store with these limits reserves of the budget.
    pub(crate) fn reserved_for(byte_limit: u64, entry_limit: u32) -> u64 {
        if entry_limit > 0 {
            byte_limit
        } else {
            0
        }
    }

    /// Reserves the store's whole byte limit from the model's budget
    /// (HPS-2). A limit or an entry count of 0 keeps nothing and reserves
    /// nothing.
    pub(crate) fn new(
        model: &Model,
        byte_limit: u64,
        entry_limit: u32,
    ) -> Result<Self, InitWorkerError> {
        let reserved_bytes = Self::reserved_for(byte_limit, entry_limit);
        let keeps_anything = reserved_bytes > 0;
        let memory = if keeps_anything {
            Some(model.budget.reserve(reserved_bytes, "The prefix store")?)
        } else {
            None
        };
        // The runtime keeps, in a sequence's state, only the window before
        // its end for sliding-window layers, and a memory that tokens
        // cannot be cut out of, such as a recurrent layer's state, cannot
        // be cut either, so such a model continues a stored state at its
        // end and nowhere else (PCH-5; specs/0129, RPR-1; specs/0192,
        // FAM-9).
        let shape = model.shape();
        let has_window_layers = shape.has_window_layers();
        let continuation = if has_window_layers || !shape.cuts_tokens() {
            Continuation::AtItsEndOnly
        } else {
            Continuation::AtAnyPosition
        };
        Ok(Self {
            index: PrefixCache::new(byte_limit, entry_limit, continuation),
            states: HashMap::new(),
            rewind_points: HashMap::new(),
            pending_rewind_points: HashMap::new(),
            keeps_rewind_points: keeps_anything && continuation == Continuation::AtItsEndOnly,
            spare_buffers: Vec::new(),
            byte_limit: if keeps_anything { byte_limit } else { 0 },
            stores_shared_heads: keeps_anything && continuation == Continuation::AtItsEndOnly,
            continuation,
            memory,
        })
    }

    /// Lets completions take the whole store, or their share of it only
    /// (specs/0172, FIM-29).
    pub(crate) fn set_completion_only(&mut self, completion_only: bool) {
        self.index.set_completion_only(completion_only);
    }

    /// Whether every state of `leaving`, stored now, stays until its
    /// request goes on (specs/0172, FIM-32).
    pub(crate) fn can_hold_all(&self, leaving: &[Suspending<'_, PositionKey>]) -> bool {
        self.index.can_hold_all(leaving)
    }

    /// Whether a request that has read the first `positions` of its
    /// `positions_to_read` may wait for a completion. On a model that
    /// continues a state at its end only, one that has begun its answer may
    /// not (specs/0172, FIM-32).
    pub(crate) fn goes_on_from(&self, positions: u32, positions_to_read: u32) -> bool {
        self.continuation == Continuation::AtAnyPosition || positions < positions_to_read
    }

    /// Lets go of what was held for requests that `still_waits` denies.
    pub(crate) fn keep_holds_where(&mut self, still_waits: impl Fn(RequestId) -> bool) {
        self.index.keep_holds_where(still_waits);
    }

    pub(crate) fn stores_shared_heads(&self) -> bool {
        self.stores_shared_heads
    }

    /// Whether a later request is served by where a request's newest
    /// message ends: always where a save point is taken there, and
    /// elsewhere where the rendering depends on the time (specs/0176).
    pub(crate) fn needs_the_message_end(&self, time_was_read: bool) -> bool {
        self.byte_limit > 0 && (self.keeps_rewind_points || time_was_read)
    }

    /// Whether `owner` has a state made for the conversation `keys` goes
    /// on with (specs/0176, RDO-7).
    pub(crate) fn holds_the_conversation(&self, owner: &str, keys: &[PositionKey]) -> bool {
        self.index.holds_the_conversation(owner, keys)
    }

    /// Whether `keys` holds the last answer of its conversation as the
    /// engine computed it (specs/0176, RDO-4).
    pub(crate) fn holds_the_answer_as_computed(&self, owner: &str, keys: &[PositionKey]) -> bool {
        self.index.holds_the_answer_as_computed(owner, keys)
    }

    /// The times `owner`'s conversations were rendered with, in seconds
    /// since 1970, the one used last first (specs/0176, RDO-7).
    pub(crate) fn conversation_times(&self, owner: &str) -> Vec<i64> {
        self.index.conversation_times(owner)
    }

    pub(crate) fn reserved_bytes(&self) -> u64 {
        self.memory.as_ref().map_or(0, MemoryReservation::bytes)
    }

    /// A store that was parked is taken back by its model, loaded again:
    /// its memory is counted on that load's account from now on
    /// (specs/0199, TSC-20).
    pub(crate) fn taken_back_by(mut self, model: &Model) -> Result<Self, InitWorkerError> {
        if let Some(memory) = &mut self.memory {
            memory.move_to(&model.budget)?;
        }
        Ok(self)
    }

    /// The bytes the buffers of the stored states and of every rewind
    /// point hold allocated (specs/0128, PSA-6; specs/0129, RPR-4).
    pub(crate) fn held_bytes(&self) -> u64 {
        let state_bytes: u64 = self
            .states
            .values()
            .map(|stored| stored.state.capacity() as u64)
            .sum();
        let rewind_point_bytes: u64 = self
            .rewind_points
            .values()
            .chain(self.pending_rewind_points.values())
            .map(|rewind_point| rewind_point.state.capacity() as u64)
            .sum();
        state_bytes + rewind_point_bytes
    }

    /// Leaves only what later requests can start from: the rewind points of
    /// requests that will never end here and the spare buffers go, wiped,
    /// before the store waits for its model's next load (specs/0143, PRK-1).
    pub(crate) fn prepare_to_park(&mut self) {
        let requests: Vec<RequestId> = self.pending_rewind_points.keys().copied().collect();
        for request in requests {
            self.drop_pending_rewind_point(request);
        }
        self.spare_buffers.clear();
        self.index.keep_holds_where(|_| false);
    }

    /// The bytes the index is charged for what it keeps.
    #[cfg(test)]
    pub(crate) fn charged_bytes(&self) -> u64 {
        self.index.held_bytes()
    }

    pub(crate) fn entry_count(&self) -> usize {
        self.index.entry_count()
    }

    /// The positions of `keys` that `owner` could start from.
    pub(crate) fn longest_prefix(&self, owner: &str, keys: &[PositionKey]) -> u32 {
        self.index
            .longest_prefix(owner, keys)
            .map_or(0, |prefix| prefix.positions)
    }

    /// The longest run `keys` shares with a stored state of `owner`.
    pub(crate) fn longest_shared_run(&self, owner: &str, keys: &[PositionKey]) -> Option<u32> {
        self.index.longest_shared_run(owner, keys)
    }

    /// The position at which a sequence that reads `keys` from `start`
    /// should be stored on its way (specs/0176, RDO-5).
    pub(crate) fn fork_position(
        &self,
        owner: &str,
        keys: &[PositionKey],
        start: u32,
    ) -> Option<u32> {
        self.index.fork_position(owner, keys, start)
    }

    /// Puts the longest stored prefix of `keys` that a request of `kind` may
    /// start from into the empty `sequence`, at most `most_positions` of it,
    /// and returns what the sequence then holds (HPS-4). Where the state
    /// cannot be put back, or the model cannot continue exactly at the cut
    /// (HPS-5), the sequence is left empty and the prompt is read anew.
    ///
    /// A completion starts from a borrowed state where that holds more than
    /// the kept ones, which are marked as used all the same (specs/0172,
    /// FIM-56).
    pub(crate) fn restore(
        &mut self,
        Stored { owner, kind }: Stored<'_>,
        keys: &[PositionKey],
        most_positions: u32,
        context: &mut SharedStepContext<'_>,
        sequence: u32,
    ) -> Result<Start, SharedStepError> {
        let kept = self.index.use_prefix(owner, keys);
        let kept_positions = kept.map_or(0, |prefix| prefix.positions.min(most_positions));
        let borrowed = if kind == EntryKind::Completion && kept_positions < most_positions {
            self.index
                .longest_borrowed_prefix(owner, keys, kept_positions)
        } else {
            None
        };
        let mut start = Start::FROM_NOTHING;
        if let Some(borrowed) = borrowed {
            start = self.put_back(borrowed, most_positions, context, sequence)?;
            if !start.restore_failed {
                self.index.note_completion_from(borrowed.handle);
                return Ok(start);
            }
            self.index.forget(borrowed.handle);
            self.release(borrowed.handle);
            self.free_spares_beyond_the_limit();
        }
        let Some(kept) = kept else {
            return Ok(start);
        };
        start = self.put_back(kept, most_positions, context, sequence)?;
        if kind == EntryKind::Completion && start.positions > 0 {
            self.index.note_completion_from(kept.handle);
        }
        Ok(start)
    }

    fn put_back(
        &mut self,
        prefix: StoredPrefix,
        most_positions: u32,
        context: &mut SharedStepContext<'_>,
        sequence: u32,
    ) -> Result<Start, SharedStepError> {
        let positions = prefix.positions.min(most_positions);
        if positions == 0 {
            return Ok(Start::FROM_NOTHING);
        }
        let Some(StoredState { state, .. }) = self.states.get(&prefix.handle) else {
            self.index.forget(prefix.handle);
            self.rewind_points.remove(&prefix.handle);
            return Ok(Start::AFTER_A_FAILED_RESTORE);
        };
        // Put over the whole state, the rewind point makes its position
        // the last the uncuttable part holds, so the cut below is accepted
        // (specs/0176, RDO-3).
        let rewind_point = self
            .rewind_points
            .get(&prefix.handle)
            .filter(|rewind_point| {
                positions < prefix.entry_positions && rewind_point.positions == positions
            });
        let restored = context.restore_sequence(state, sequence).and_then(|()| {
            rewind_point.map_or(Ok(()), |rewind_point| {
                context.restore_sequence(&rewind_point.state, sequence)
            })
        });
        if let Err(error) = restored {
            info!(
                sequence,
                %error,
                "A stored prefix could not be restored and was not used"
            );
            context.remove_from(sequence, 0)?;
            return Ok(Start::AFTER_A_FAILED_RESTORE);
        }
        let cut_is_exact = if positions < prefix.entry_positions {
            match context.remove_from(sequence, positions) {
                Ok(()) => context.can_continue_at(sequence, positions)?,
                Err(SharedStepError::CannotCutSequence { .. }) => false,
                Err(error) => return Err(error),
            }
        } else {
            context.can_continue_at(sequence, positions)?
        };
        if !cut_is_exact {
            info!(
                sequence,
                positions, "A stored prefix could not be continued exactly and was not used"
            );
            context.remove_from(sequence, 0)?;
            return Ok(Start::AFTER_A_FAILED_RESTORE);
        }
        Ok(Start {
            positions,
            restore_failed: false,
        })
    }

    /// Keeps what `sequence` holds, the positions `keys`, for `owner`,
    /// where the index has room for it (HPS-3, HPS-6). The state's size is
    /// asked before anything is copied.
    ///
    /// The buffer is chosen before the index is charged, so the charge is
    /// what the buffer holds allocated, and spares are freed before a new
    /// buffer is allocated, so the store never passes its limit, not even
    /// while a state is being saved (specs/0128, PSA-1 to PSA-5).
    pub(crate) fn store(
        &mut self,
        stored: Stored<'_>,
        keys: Vec<PositionKey>,
        context: &SharedStepContext<'_>,
        sequence: u32,
    ) -> Result<(), SharedStepError> {
        let to_store = ToStore {
            owner: stored.owner,
            keys,
            computed_after: Vec::new(),
            rewind_point: None,
            keeping: Keeping {
                kind: stored.kind,
                ..Keeping::chat()
            },
        };
        self.store_state(to_store, context, sequence)
    }

    fn store_state(
        &mut self,
        to_store: ToStore<'_>,
        context: &SharedStepContext<'_>,
        sequence: u32,
    ) -> Result<(), SharedStepError> {
        let ToStore {
            owner,
            keys,
            computed_after,
            rewind_point,
            keeping,
        } = to_store;
        if keys.is_empty() {
            return Ok(());
        }
        let positions = keys.len();
        let is_stored = self.index.has_stored(owner, keeping.kind, &keys);
        let bytes = context.sequence_state_bytes(sequence)?;
        let rewind_point_bytes = rewind_point
            .as_ref()
            .map_or(0, |rewind_point| rewind_point.charged_bytes);
        if !is_stored {
            self.give_a_chat_the_room(keeping.kind, bytes.saturating_add(rewind_point_bytes));
        }
        // A state that must stay is given a buffer of its own size, which is
        // what [`Self::can_hold_all`] counted.
        let reused_spare = match keeping.held_for {
            Some(_) => None,
            None => {
                let room = self.index.most_room_for(keeping.claimant());
                self.take_spare_for(bytes, room.saturating_sub(rewind_point_bytes))
            }
        };
        let state_bytes = reused_spare
            .as_ref()
            .map_or(bytes, |state| state.capacity() as u64);
        let charged_bytes = state_bytes.saturating_add(rewind_point_bytes);
        let keeping = Keeping {
            rewind_position: rewind_point
                .as_ref()
                .map(|rewind_point| rewind_point.positions),
            ..keeping
        };
        let Some(storing) =
            self.index
                .keep_cut(owner, keys, computed_after, charged_bytes, keeping)
        else {
            if !is_stored {
                self.report_not_kept("A state", positions, charged_bytes);
            }
            if let Some(state) = reused_spare {
                self.keep_spare(state);
            }
            return Ok(());
        };
        if let Some(replaced) = storing.replaced {
            self.release(replaced);
        }
        self.release_for_room(storing.dropped);
        let mut state = reused_spare.unwrap_or_else(SeqState::empty);
        match context.save_sequence_into(sequence, &mut state) {
            Ok(()) => {
                self.states.insert(
                    storing.handle,
                    StoredState {
                        positions: positions as u32,
                        state,
                    },
                );
                if let Some(rewind_point) = rewind_point {
                    self.rewind_points.insert(storing.handle, rewind_point);
                }
                Ok(())
            }
            Err(error) => {
                self.index.forget(storing.handle);
                self.keep_spare(state);
                self.free_spares_beyond_the_limit();
                Err(error)
            }
        }
    }

    /// Drops every stored prefix of `owner` (HPS-7).
    pub(crate) fn forget_owner(&mut self, owner: &str) {
        for dropped in self.index.forget_owner(owner) {
            self.release(dropped);
        }
        self.free_spares_beyond_the_limit();
    }

    /// The bytes the spare buffers hold allocated.
    pub(crate) fn spare_bytes(&self) -> u64 {
        self.spare_buffers
            .iter()
            .map(|state| state.capacity() as u64)
            .sum()
    }

    /// Takes a stored state out and keeps its buffer, wiped, as a spare.
    /// Its rewind point is freed, wiped (RPR-5).
    fn release(&mut self, handle: u64) {
        self.rewind_points.remove(&handle);
        if let Some(stored) = self.states.remove(&handle) {
            self.keep_spare(stored.state);
        }
    }

    /// Wipes `state` and keeps it among the spares; the caller then frees
    /// what goes beyond the limit with
    /// [`Self::free_spares_beyond_the_limit`]. A buffer that holds nothing
    /// allocated is dropped.
    fn keep_spare(&mut self, mut state: SeqState) {
        if state.capacity() == 0 {
            return;
        }
        state.wipe();
        self.spare_buffers.push(state);
    }

    /// Frees spare buffers, smallest first, until the index's charges and
    /// the spares fit within the byte limit (PSA-4). The charges include
    /// a state about to be saved, so its new buffer is counted before it
    /// is allocated. The largest spares stay, as they fit the most.
    fn free_spares_beyond_the_limit(&mut self) {
        self.spare_buffers
            .sort_unstable_by_key(|state| std::cmp::Reverse(state.capacity()));
        while self.index.held_bytes().saturating_add(self.spare_bytes()) > self.byte_limit {
            if self.spare_buffers.pop().is_none() {
                break;
            }
        }
    }

    /// The smallest spare buffer that holds `bytes` and is at most a
    /// quarter larger, taken out of the spares (PSA-3). A larger one would
    /// be charged for room the state does not use, and one beyond `room`
    /// would keep a state that fits out of the store.
    fn take_spare_for(&mut self, bytes: u64, room: u64) -> Option<SeqState> {
        let most_bytes = bytes.saturating_add(bytes / 4).min(room);
        let best_fit = self
            .spare_buffers
            .iter()
            .enumerate()
            .filter(|(_, state)| (bytes..=most_bytes).contains(&(state.capacity() as u64)))
            .min_by_key(|(_, state)| state.capacity())
            .map(|(index, _)| index)?;
        Some(self.spare_buffers.swap_remove(best_fit))
    }
}

/// A stored state holds the content of the prompt it was saved from, so it
/// is wiped before its memory is freed, whether the store ends with its
/// model or leaves the park (specs/0143, PRK-6).
impl Drop for PrefixStore {
    fn drop(&mut self) {
        for stored in self.states.values_mut() {
            stored.state.wipe();
        }
        for rewind_point in self
            .rewind_points
            .values_mut()
            .chain(self.pending_rewind_points.values_mut())
        {
            rewind_point.state.wipe();
        }
    }
}

#[cfg(test)]
#[path = "prefix_store_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "prefix_store_room_tests.rs"]
mod room_tests;

#[cfg(test)]
#[path = "prefix_store_long_completion_tests.rs"]
mod long_completion_tests;

#[cfg(test)]
#[path = "prefix_store_waiting_chats_tests.rs"]
mod waiting_chats_tests;

#[cfg(test)]
#[path = "prefix_store_abandoned_tests.rs"]
mod abandoned_tests;

#[cfg(test)]
#[path = "prefix_store_lending_tests.rs"]
mod lending_tests;

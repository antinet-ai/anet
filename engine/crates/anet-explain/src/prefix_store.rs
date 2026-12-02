//! The stored prefixes of one chat model (specs/0065, HPS-1 to HPS-7):
//! finished sequences kept as the runtime sequence states in host memory,
//! outside the model's context, so that no answer's tokens attend over
//! them. The index decides what is kept and found; this holds the states
//! and moves them in and out of the context.

use std::collections::HashMap;

use anet_engine::{Continuation, PrefixCache};
use anet_lm::context::session::SeqState;
use tracing::info;

use crate::budget::MemoryReservation;
use crate::engine_request::PositionKey;
use crate::errors::{InitWorkerError, SharedStepError};
use crate::llm::Model;
use crate::shared_steps::SharedStepContext;

pub(crate) struct PrefixStore {
    index: PrefixCache<PositionKey>,
    states: HashMap<u64, SeqState>,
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
    _memory: Option<MemoryReservation>,
}

impl PrefixStore {
    /// Reserves the store's whole byte limit from the model's budget
    /// (HPS-2). A limit or an entry count of 0 keeps nothing and reserves
    /// nothing.
    pub(crate) fn new(
        model: &Model,
        byte_limit: u64,
        entry_limit: u32,
    ) -> Result<Self, InitWorkerError> {
        let keeps_anything = byte_limit > 0 && entry_limit > 0;
        let memory = if keeps_anything {
            Some(model.budget.reserve(byte_limit, "The prefix store")?)
        } else {
            None
        };
        // The runtime keeps, in a sequence's state, only the window before
        // its end for sliding-window layers, so such a model continues a
        // stored state at its end and nowhere else (PCH-5).
        let shape = model.shape();
        let continuation = if (0..shape.n_layer).any(|layer| shape.is_swa(layer)) {
            Continuation::AtItsEndOnly
        } else {
            Continuation::AtAnyPosition
        };
        Ok(Self {
            index: PrefixCache::new(byte_limit, entry_limit, continuation),
            states: HashMap::new(),
            spare_buffers: Vec::new(),
            byte_limit: if keeps_anything { byte_limit } else { 0 },
            stores_shared_heads: keeps_anything && continuation == Continuation::AtItsEndOnly,
            _memory: memory,
        })
    }

    pub(crate) fn stores_shared_heads(&self) -> bool {
        self.stores_shared_heads
    }

    /// The bytes the buffers of the stored states hold allocated
    /// (specs/0128, PSA-6).
    pub(crate) fn held_bytes(&self) -> u64 {
        self.states
            .values()
            .map(|state| state.capacity() as u64)
            .sum()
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

    /// The position at which a sequence reading `keys` should be stored
    /// on its way (HPS-11).
    pub(crate) fn fork_position(&self, owner: &str, keys: &[PositionKey]) -> Option<u32> {
        self.index.fork_position(owner, keys)
    }

    /// Puts `owner`'s longest stored prefix of `keys` into the empty
    /// `sequence`, at most `most_positions` of it, and returns how many
    /// positions the sequence then holds (HPS-4). Where the state cannot be
    /// put back, or the model cannot continue exactly at the cut (HPS-5),
    /// the sequence is left empty and the prompt is read anew.
    pub(crate) fn restore(
        &mut self,
        owner: &str,
        keys: &[PositionKey],
        most_positions: u32,
        context: &mut SharedStepContext<'_>,
        sequence: u32,
    ) -> Result<u32, SharedStepError> {
        let Some(prefix) = self.index.use_prefix(owner, keys) else {
            return Ok(0);
        };
        let positions = prefix.positions.min(most_positions);
        if positions == 0 {
            return Ok(0);
        }
        let Some(state) = self.states.get(&prefix.handle) else {
            self.index.forget(prefix.handle);
            return Ok(0);
        };
        if let Err(error) = context.restore_sequence(state, sequence) {
            info!(
                sequence,
                %error,
                "A stored prefix could not be restored and the prompt is read anew"
            );
            context.remove_from(sequence, 0)?;
            return Ok(0);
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
            return Ok(0);
        }
        Ok(positions)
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
        owner: &str,
        keys: Vec<PositionKey>,
        context: &SharedStepContext<'_>,
        sequence: u32,
    ) -> Result<(), SharedStepError> {
        if keys.is_empty() {
            return Ok(());
        }
        let bytes = context.sequence_state_bytes(sequence)?;
        let reused_spare = self.take_spare_for(bytes);
        let charged_bytes = reused_spare
            .as_ref()
            .map_or(bytes, |state| state.capacity() as u64);
        let Some(storing) = self.index.store(owner, keys, charged_bytes) else {
            if let Some(state) = reused_spare {
                self.keep_spare(state);
            }
            return Ok(());
        };
        for dropped in storing.dropped {
            self.release(dropped);
        }
        self.free_spares_beyond_the_limit();
        let mut state = reused_spare.unwrap_or_else(SeqState::empty);
        match context.save_sequence_into(sequence, &mut state) {
            Ok(()) => {
                self.states.insert(storing.handle, state);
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
    fn release(&mut self, handle: u64) {
        if let Some(state) = self.states.remove(&handle) {
            self.keep_spare(state);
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
    /// be charged for room the state does not use.
    fn take_spare_for(&mut self, bytes: u64) -> Option<SeqState> {
        let most_bytes = bytes.saturating_add(bytes / 4);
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

#[cfg(test)]
#[path = "prefix_store_tests.rs"]
mod tests;

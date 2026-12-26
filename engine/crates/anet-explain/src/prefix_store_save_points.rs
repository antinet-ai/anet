//! The save points of the prefix store (specs/0176, RDO-2, RDO-4, RDO-11
//! and RDO-12): the part of a sequence's state that cannot be cut, taken
//! while a prompt is read and kept with the state its request leaves.

use anet_engine::{
    Claimant, Continuation, ConversationMark, EntryKind, Keeping, RequestId,
    FEWEST_POSITIONS_WORTH_RESTORING,
};
use anet_lm::context::session::SeqState;
use tracing::info;

use super::{PrefixStore, RewindPoint, Stored, ToStore};
use crate::engine_request::PositionKey;
use crate::errors::SharedStepError;
use crate::shared_steps::SharedStepContext;

/// What a request leaves in its sequence, to be kept for later ones.
pub(crate) struct Leaving<'a> {
    pub(crate) request: RequestId,
    pub(crate) stored: Stored<'a>,
    /// The positions the sequence holds.
    pub(crate) keys: Vec<PositionKey>,
    pub(crate) conversation: Option<ConversationMark>,
    /// Which of the two is kept where the store cannot make room for the
    /// state and its save point together (RDO-4).
    pub(crate) prefers_its_save_point: bool,
    /// Whether the request waits and goes on from what is kept
    /// (specs/0172, FIM-32).
    pub(crate) goes_on: bool,
}

impl PrefixStore {
    /// Where a request takes its save point, whose newest message ends at
    /// `message_end`. None on a model that continues a state anywhere.
    pub(crate) fn save_point_for(&self, message_end: Option<u32>) -> Option<u32> {
        message_end.filter(|_| self.keeps_rewind_points)
    }

    /// Saves the rewind point of `request`, whose `sequence` holds
    /// `positions` positions, where the store has room for it. It is
    /// counted from here on (specs/0129, RPR-4) and waits for the
    /// request's sequence to end.
    pub(crate) fn save_rewind_point(
        &mut self,
        request: RequestId,
        stored: Stored<'_>,
        positions: u32,
        context: &SharedStepContext<'_>,
        sequence: u32,
    ) -> Result<(), SharedStepError> {
        if !self.keeps_rewind_points {
            return Ok(());
        }
        self.drop_pending_rewind_point(request);
        let bytes = context.rewind_point_bytes(sequence)?;
        if bytes == 0 {
            return Ok(());
        }
        self.give_a_chat_the_room(stored.kind, bytes);
        let Some(dropped) = self.index.hold_pending(stored.owner, stored.kind, bytes) else {
            self.report_not_kept("A save point", positions as usize, bytes);
            return Ok(());
        };
        self.release_for_room(dropped);
        let mut state = SeqState::empty();
        if let Err(error) = context.save_rewind_point_into(sequence, &mut state) {
            self.index.release_pending(bytes);
            return Err(error);
        }
        self.pending_rewind_points.insert(
            request,
            RewindPoint {
                kind: stored.kind,
                positions,
                state,
                charged_bytes: bytes,
            },
        );
        Ok(())
    }

    /// Gives `request`, whose sequence starts at or past `position`, the
    /// save point a stored state of its principal has there (RDO-12). Returns
    /// whether there was one.
    pub(crate) fn take_over_rewind_point(
        &mut self,
        request: RequestId,
        stored: Stored<'_>,
        keys: &[PositionKey],
        position: u32,
    ) -> bool {
        let Some(lender) = self.index.rewind_point_at(stored.owner, keys, position) else {
            return false;
        };
        let Some(bytes) = self
            .rewind_points
            .get(&lender)
            .map(|rewind_point| rewind_point.charged_bytes)
        else {
            return false;
        };
        self.drop_pending_rewind_point(request);
        self.give_a_chat_the_room(stored.kind, bytes);
        let Some(dropped) = self.index.hold_pending(stored.owner, stored.kind, bytes) else {
            self.report_not_kept("A save point", position as usize, bytes);
            return true;
        };
        // Where the lender itself makes the room, its save point is moved
        // and not copied, so the store never passes its limit.
        let moved = if dropped.contains(&lender) {
            self.rewind_points.remove(&lender)
        } else {
            None
        };
        self.release_for_room(dropped);
        let copied = || {
            self.rewind_points
                .get(&lender)
                .map(|rewind_point| RewindPoint {
                    kind: stored.kind,
                    positions: rewind_point.positions,
                    state: rewind_point.state.clone(),
                    charged_bytes: bytes,
                })
        };
        match moved.or_else(copied) {
            Some(rewind_point) => {
                self.pending_rewind_points.insert(request, rewind_point);
                true
            }
            None => {
                self.index.release_pending(bytes);
                false
            }
        }
    }

    /// Drops the save points of completions that still run where a chat
    /// would have to go without `bytes`, or push another chat out for them:
    /// only what a completion has kept counts to its share (specs/0172,
    /// FIM-29).
    pub(super) fn give_a_chat_the_room(&mut self, kind: EntryKind, bytes: u64) {
        let is_short_of_room = self.index.held_bytes().saturating_add(bytes) > self.byte_limit;
        if kind != EntryKind::Chat || !is_short_of_room {
            return;
        }
        let of_completions: Vec<RequestId> = self
            .pending_rewind_points
            .iter()
            .filter(|(_, rewind_point)| rewind_point.kind == EntryKind::Completion)
            .map(|(request, _)| *request)
            .collect();
        for request in of_completions {
            self.drop_pending_rewind_point(request);
        }
    }

    /// Drops the rewind point of a request whose state is not stored
    /// (RDO-11). Its buffer is wiped as it is freed.
    pub(crate) fn drop_pending_rewind_point(&mut self, request: RequestId) {
        if let Some(mut rewind_point) = self.pending_rewind_points.remove(&request) {
            self.index.release_pending(rewind_point.charged_bytes);
            rewind_point.state.wipe();
        }
    }

    fn take_pending_rewind_point(
        &mut self,
        request: RequestId,
        positions: usize,
    ) -> Option<RewindPoint> {
        self.pending_rewind_points
            .remove(&request)
            .inspect(|rewind_point| self.index.release_pending(rewind_point.charged_bytes))
            .filter(|rewind_point| (rewind_point.positions as usize) < positions)
    }

    /// Keeps what a request leaves in `sequence`: its state with its save
    /// point where both fit the store, and one of the two where they do not
    /// (RDO-4). The sequence may hold less afterwards.
    pub(crate) fn store_leaving(
        &mut self,
        leaving: Leaving<'_>,
        context: &mut SharedStepContext<'_>,
        sequence: u32,
    ) -> Result<(), SharedStepError> {
        let Leaving {
            request,
            stored,
            keys,
            conversation,
            prefers_its_save_point,
            goes_on,
        } = leaving;
        let mut to_store = ToStore {
            owner: stored.owner,
            keys,
            computed_after: Vec::new(),
            rewind_point: None,
            keeping: Keeping {
                kind: stored.kind,
                rewind_position: None,
                held_for: goes_on.then_some(request),
                conversation,
            },
        };
        let positions = to_store.keys.len();
        let Some(save_point) = self.take_pending_rewind_point(request, positions) else {
            if stored.kind == EntryKind::Completion
                && self.continuation == Continuation::AtAnyPosition
            {
                self.cut_to_the_room(&mut to_store.keys, context, sequence)?;
            }
            return self.store_state(to_store, context, sequence);
        };
        // The room for a second copy says nothing about a state that is there.
        let is_stored = self
            .index
            .has_stored(stored.owner, stored.kind, &to_store.keys);
        let is_served_at_its_save_point = self
            .index
            .rewind_point_at(stored.owner, &to_store.keys, save_point.positions)
            .is_some();
        if is_stored && (!prefers_its_save_point || is_served_at_its_save_point) {
            drop(save_point);
            return self.store_state(to_store, context, sequence);
        }
        let state_bytes = context.sequence_state_bytes(sequence)?;
        self.give_a_chat_the_room(
            stored.kind,
            state_bytes.saturating_add(save_point.charged_bytes),
        );
        // Completions go where the state of a chat that waits for one needs
        // it, and not for its save point alone (specs/0172, FIM-55).
        let claimant = if self.index.can_make_room_for(stored.kind, state_bytes) {
            Claimant::from(stored.kind)
        } else {
            to_store.keeping.claimant()
        };
        let room = self.index.most_room_for(claimant);
        // A state that is there takes no save point from a second one.
        if !is_stored && state_bytes.saturating_add(save_point.charged_bytes) <= room {
            to_store.rewind_point = Some(save_point);
        } else if state_bytes <= room && !prefers_its_save_point {
            self.report_not_kept(
                "A save point",
                save_point.positions as usize,
                save_point.charged_bytes,
            );
            drop(save_point);
        } else if cut_to(&save_point, context, sequence)? {
            to_store.computed_after = to_store.keys.split_off(save_point.positions as usize);
            drop(save_point);
        } else {
            self.report_not_kept("A state", positions, state_bytes);
            return Ok(());
        }
        self.store_state(to_store, context, sequence)
    }

    /// Cuts what a completion leaves in `sequence`, and its `keys`, to the
    /// longest beginning completions have room for, or to nothing where that
    /// is too short to start from (specs/0172, FIM-54).
    ///
    /// A state's size is a fixed part and the same amount for each position,
    /// so the proportional cut never falls short of the longest beginning.
    fn cut_to_the_room(
        &self,
        keys: &mut Vec<PositionKey>,
        context: &mut SharedStepContext<'_>,
        sequence: u32,
    ) -> Result<(), SharedStepError> {
        let room = self.index.most_room_for(EntryKind::Completion);
        let whole_bytes = context.sequence_state_bytes(sequence)?;
        if whole_bytes <= room {
            return Ok(());
        }
        let positions = keys.len();
        let mut kept_positions = positions as u64;
        let mut bytes = whole_bytes;
        while bytes > room {
            kept_positions = kept_positions.saturating_mul(room) / bytes;
            if kept_positions < FEWEST_POSITIONS_WORTH_RESTORING as u64 {
                self.report_not_kept("A state", positions, whole_bytes);
                keys.clear();
                return Ok(());
            }
            context.remove_from(sequence, kept_positions as u32)?;
            bytes = context.sequence_state_bytes(sequence)?;
        }
        keys.truncate(kept_positions as usize);
        info!(
            positions,
            kept_positions,
            room,
            "A completion was cut to the room the prefix store has for completions"
        );
        Ok(())
    }

    pub(super) fn report_not_kept(&self, what: &'static str, positions: usize, bytes: u64) {
        info!(
            positions,
            bytes,
            limit = self.byte_limit,
            "{what} was not kept, the prefix store has no room for it"
        );
    }

    /// Lets go of states the index dropped to make room.
    pub(super) fn release_for_room(&mut self, dropped: Vec<u64>) {
        for handle in dropped {
            if let Some(stored) = self.states.get(&handle) {
                info!(
                    positions = stored.positions,
                    limit = self.byte_limit,
                    "A stored state was dropped to make room in the prefix store"
                );
            }
            self.release(handle);
        }
        self.free_spares_beyond_the_limit();
    }
}

/// Cuts `sequence` to the position of `save_point`. Returns whether it can
/// be continued there.
fn cut_to(
    save_point: &RewindPoint,
    context: &mut SharedStepContext<'_>,
    sequence: u32,
) -> Result<bool, SharedStepError> {
    if let Err(error) = context.restore_sequence(&save_point.state, sequence) {
        info!(sequence, %error, "A save point could not be put back");
        return Ok(false);
    }
    match context.remove_from(sequence, save_point.positions) {
        Ok(()) => context.can_continue_at(sequence, save_point.positions),
        Err(SharedStepError::CannotCutSequence { .. }) => Ok(false),
        Err(error) => Err(error),
    }
}

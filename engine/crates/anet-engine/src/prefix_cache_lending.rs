//! Completions that stay in room nothing else uses, and the state of a
//! file that goes before others (specs/0172, FIM-56 and FIM-57). Both hold
//! for models that continue a stored state at any position.
//!
//! A completion that has to go is moved out of the kept entries into a list
//! of its own. Every rule about kept entries therefore leaves it out of
//! account, and the kept entries are those there would be without lending.

use std::cmp::Reverse;

use super::{Entry, EntryKind, FEWEST_POSITIONS_WORTH_RESTORING, PrefixCache, StoredPrefix};
use super::{common_prefix, longest_match};
use crate::prefix_cache::Continuation;
use crate::prefix_entries::Claimant;

/// A state is of the same file as a new one that shares at least this
/// fraction of it (FIM-57).
const SMALLEST_SHARE_OF_A_STATE_OF_THE_SAME_FILE: usize = 4;

/// How the completions of a model are kept.
#[derive(Debug, Clone, Copy)]
pub(super) struct CompletionRules {
    /// Whether one that has to go stays in free room (FIM-56).
    pub(super) lends_free_room: bool,
    /// Whether the state of the new one's own file goes first (FIM-57).
    pub(super) own_file_goes_first: bool,
}

impl CompletionRules {
    pub(super) fn of(continuation: Continuation) -> Self {
        let continues_anywhere = continuation == Continuation::AtAnyPosition;
        Self {
            lends_free_room: continues_anywhere,
            own_file_goes_first: continues_anywhere,
        }
    }
}

/// A state that room is made for.
pub(super) struct Newcomer<'a, K> {
    pub(super) owner: &'a str,
    pub(super) claimant: Claimant,
    pub(super) keys: &'a [K],
    pub(super) bytes: u64,
}

impl<K: PartialEq> Newcomer<'_, K> {
    /// How long the common beginning with `entry` is, where that is an
    /// earlier completion of the same file.
    fn shared_with_its_file(&self, entry: &Entry<K>) -> Option<usize> {
        if self.claimant != Claimant::Completion
            || entry.kind != EntryKind::Completion
            || entry.owner != self.owner
        {
            return None;
        }
        let shared = common_prefix(&entry.keys, self.keys);
        (shared >= FEWEST_POSITIONS_WORTH_RESTORING
            && shared.saturating_mul(SMALLEST_SHARE_OF_A_STATE_OF_THE_SAME_FILE)
                >= entry.keys.len())
        .then_some(shared)
    }
}

impl<K: PartialEq> PrefixCache<K> {
    /// The longest prefix of `keys` that a borrowed state of `owner` holds
    /// and that goes beyond the first `positions`. Only a completion may
    /// start from it.
    pub fn longest_borrowed_prefix(
        &self,
        owner: &str,
        keys: &[K],
        positions: u32,
    ) -> Option<StoredPrefix> {
        longest_match(&self.borrowed, self.continuation, owner, keys)
            .filter(|prefix| prefix.positions > positions)
    }

    /// Notes that a completion started from the state under `handle`, which
    /// is what its use counts from once it is borrowed.
    pub fn note_completion_from(&mut self, handle: u64) {
        self.uses += 1;
        let entry = self
            .entries
            .iter_mut()
            .chain(&mut self.borrowed)
            .find(|entry| entry.handle == handle);
        if let Some(entry) = entry {
            entry.last_completion = self.uses;
        }
    }

    /// The kept entry that goes next for `newcomer` among those that
    /// `may_go` allows.
    pub(super) fn next_to_go_for(
        &self,
        newcomer: &Newcomer<'_, K>,
        may_go: impl Fn(&Entry<K>) -> bool,
    ) -> Option<usize> {
        let of_its_file = || {
            self.entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| may_go(entry) && !self.is_held(entry.handle))
                .filter_map(|(index, entry)| {
                    let shared = newcomer.shared_with_its_file(entry)?;
                    Some((index, shared, entry.last_used))
                })
                .max_by_key(|(_, shared, last_used)| (*shared, Reverse(*last_used)))
                .map(|(index, _, _)| index)
        };
        self.completion_rules
            .own_file_goes_first
            .then(of_its_file)
            .flatten()
            .or_else(|| self.least_recently_used(newcomer.owner, &may_go))
    }

    /// Takes the entry at `index` out of the kept ones. A completion may
    /// stay as a borrowed state; anything else is added to `dropped`.
    pub(super) fn let_go(&mut self, index: usize, dropped: &mut Vec<u64>) {
        let entry = self.entries.remove(index);
        if self.completion_rules.lends_free_room && entry.kind == EntryKind::Completion {
            self.borrowed.push(entry);
        } else {
            dropped.push(entry.handle);
        }
    }

    /// Drops borrowed states until `entries` more of `bytes` bytes together
    /// fit beside what is left: those that `goes_first` names, and then the
    /// least recently used, whoever's they are.
    pub(super) fn take_back_lent_room(
        &mut self,
        entries: usize,
        bytes: u64,
        goes_first: impl Fn(&Entry<K>) -> bool,
        dropped: &mut Vec<u64>,
    ) {
        while self.entry_count() + entries > self.limits.entries
            || self.held_bytes().saturating_add(bytes) > self.limits.bytes
        {
            let next = self
                .borrowed
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| (!goes_first(entry), entry.last_completion));
            let Some((index, _)) = next else {
                return;
            };
            dropped.push(self.borrowed.remove(index).handle);
        }
    }

    /// As [`Self::take_back_lent_room`], for a state about to be kept: the
    /// borrowed states of its own file go first.
    pub(super) fn take_back_lent_room_for(
        &mut self,
        newcomer: &Newcomer<'_, K>,
        dropped: &mut Vec<u64>,
    ) {
        self.take_back_lent_room(
            1,
            newcomer.bytes,
            |entry| newcomer.shared_with_its_file(entry).is_some(),
            dropped,
        );
    }
}

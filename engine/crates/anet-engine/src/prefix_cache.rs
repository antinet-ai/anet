//! The index of the stored prefixes of one model (specs/0065, HPS-2 to
//! HPS-6; specs/0063, PCH-2, PCH-3, PCH-8 and PCH-10). The runtime keeps
//! each finished sequence's state in host memory under a handle; this
//! index says which positions each state holds, whose it is, how large it
//! is and which to drop. The longest stored prefix of a prompt is found by
//! comparing it with each entry, position by position.

use crate::prefix_entries::{
    Claimant, ConversationMark, Entry, EntryKind, Keeping, Limits, Suspending,
};
use crate::scheduler_types::RequestId;

#[path = "prefix_cache_lending.rs"]
mod lending;

use lending::{CompletionRules, Newcomer};

/// The most completions kept for one owner: the last and the one before
/// (specs/0172, FIM-29).
const MOST_COMPLETIONS_OF_ONE_OWNER: usize = 2;

/// The fewest equal positions worth restoring a stored state for.
pub const FEWEST_POSITIONS_WORTH_RESTORING: usize = 16;

/// Restoring copies a whole stored state, whatever part of it the prompt
/// shares, so an equal run shorter than this fraction of the entry is not
/// worth the copy (HPS-4).
const SMALLEST_SHARE_OF_AN_ENTRY_WORTH_RESTORING: usize = 64;

/// The smallest share of a prompt that a state stored where the prompt
/// parts from a stored one must save, as a fraction (specs/0176, RDO-5).
const SMALLEST_SHARE_OF_A_PROMPT_WORTH_STORING: usize = 64;

/// Where a model can continue from a stored state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Continuation {
    /// At any position of it: what lies past the position is removed.
    AtAnyPosition,
    /// Only at its end. A state of a model with sliding-window layers
    /// holds, for those layers, only the window before its end, so a cut
    /// inside it leaves positions the next token attends to missing
    /// (specs/0063, PCH-5).
    AtItsEndOnly,
}

/// A stored state a prompt can start from: the first `positions` of the
/// `entry_positions` positions the state under `handle` holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoredPrefix {
    pub handle: u64,
    pub positions: u32,
    pub entry_positions: u32,
}

/// The handle a finished sequence's state is to be kept under, and the
/// handles of the states to release first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Storing {
    pub handle: u64,
    /// The state the kept one extends and takes the place of.
    pub replaced: Option<u64>,
    /// The states dropped to make room, borrowed ones included.
    pub dropped: Vec<u64>,
}

#[derive(Debug)]
pub struct PrefixCache<K> {
    entries: Vec<Entry<K>>,
    /// Completions that had to go and stay while nothing needs their room
    /// (specs/0172, FIM-56).
    borrowed: Vec<Entry<K>>,
    /// Bytes the runtime holds for rewind points whose sequences have not
    /// ended, counted against the limit like a stored state (RPR-4).
    pending_bytes: u64,
    limits: Limits,
    /// The entries that waiting requests go on from, which nothing pushes
    /// out (specs/0172, FIM-32).
    holds: Vec<(RequestId, u64)>,
    continuation: Continuation,
    completion_rules: CompletionRules,
    next_handle: u64,
    uses: u64,
}

#[derive(Default)]
struct Tally {
    entries: usize,
    bytes: u64,
}

fn common_prefix<K: PartialEq>(left: &[K], right: &[K]) -> usize {
    left.iter()
        .zip(right)
        .take_while(|(left_key, right_key)| left_key == right_key)
        .count()
}

fn is_worth_restoring(equal_positions: usize, entry_positions: usize) -> bool {
    equal_positions >= FEWEST_POSITIONS_WORTH_RESTORING
        && equal_positions.saturating_mul(SMALLEST_SHARE_OF_AN_ENTRY_WORTH_RESTORING)
            >= entry_positions
}

/// The longest prefix of `keys` that one of `entries` holds for `owner` and
/// that is worth restoring.
fn longest_match<K: PartialEq>(
    entries: &[Entry<K>],
    continuation: Continuation,
    owner: &str,
    keys: &[K],
) -> Option<StoredPrefix> {
    entries
        .iter()
        .filter(|entry| entry.owner == owner)
        .filter_map(|entry| {
            let equal_positions = common_prefix(&entry.keys, keys);
            let positions = match continuation {
                Continuation::AtAnyPosition => {
                    is_worth_restoring(equal_positions, entry.keys.len()).then_some(equal_positions)
                }
                Continuation::AtItsEndOnly => {
                    end_or_rewind_position(entry, equal_positions, keys.len())
                }
            }?;
            Some(StoredPrefix {
                handle: entry.handle,
                positions: positions as u32,
                entry_positions: entry.keys.len() as u32,
            })
        })
        .max_by_key(|prefix| prefix.positions)
}

/// Where a prompt of `prompt_positions` positions, equal to `entry` in its
/// first `equal_positions`, can start from an entry that continues at its
/// end or at its rewind position only. The prompt's last position is always
/// read, so an entry that is the whole prompt serves it from its rewind
/// position where it has one (specs/0176, RDO-3).
fn end_or_rewind_position<K>(
    entry: &Entry<K>,
    equal_positions: usize,
    prompt_positions: usize,
) -> Option<usize> {
    [Some(entry.keys.len()), entry.rewind_position]
        .into_iter()
        .flatten()
        .filter(|position| *position <= equal_positions && *position < prompt_positions)
        .max()
        .filter(|position| *position >= FEWEST_POSITIONS_WORTH_RESTORING)
}

impl<K: PartialEq> PrefixCache<K> {
    /// A store of at most `entry_limit` states and `byte_limit` bytes;
    /// either at 0 keeps nothing.
    pub fn new(byte_limit: u64, entry_limit: u32, continuation: Continuation) -> Self {
        Self {
            entries: Vec::new(),
            borrowed: Vec::new(),
            pending_bytes: 0,
            limits: Limits::shared(byte_limit, entry_limit as usize),
            holds: Vec::new(),
            continuation,
            completion_rules: CompletionRules::of(continuation),
            next_handle: 0,
            uses: 0,
        }
    }

    /// Lets completions take the whole store, for a model that serves
    /// nothing else, or their share of it only (specs/0172, FIM-29).
    pub fn set_completion_only(&mut self, completion_only: bool) {
        let Limits { bytes, entries, .. } = self.limits;
        self.limits = if completion_only {
            Limits {
                bytes,
                entries,
                completion_bytes: bytes,
                completion_entries: entries,
            }
        } else {
            Limits::shared(bytes, entries)
        };
    }

    /// The bytes charged for the stored states, borrowed ones included,
    /// their rewind points and the rewind points still pending.
    pub fn held_bytes(&self) -> u64 {
        self.borrowed
            .iter()
            .map(|entry| entry.bytes)
            .sum::<u64>()
            .saturating_add(self.kept_bytes())
    }

    /// `held_bytes` without the borrowed states.
    fn kept_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|entry| entry.bytes)
            .sum::<u64>()
            .saturating_add(self.pending_bytes)
    }

    /// The stored states, borrowed ones included.
    pub fn entry_count(&self) -> usize {
        self.entries.len() + self.borrowed.len()
    }

    /// The longest prefix of `keys` that `owner` has stored and that is
    /// worth restoring (PCH-2, PCH-3, HPS-4).
    pub fn longest_prefix(&self, owner: &str, keys: &[K]) -> Option<StoredPrefix> {
        longest_match(&self.entries, self.continuation, owner, keys)
    }

    /// `longest_prefix`, marking the entry as used now.
    pub fn use_prefix(&mut self, owner: &str, keys: &[K]) -> Option<StoredPrefix> {
        let prefix = self.longest_prefix(owner, keys)?;
        self.uses += 1;
        for entry in &mut self.entries {
            if entry.handle == prefix.handle {
                entry.last_used = self.uses;
            }
        }
        Some(prefix)
    }

    /// The longest run `keys` shares with a stored entry of `owner`, the
    /// last position of `keys` left to read. `None` where the owner has
    /// nothing stored.
    pub fn longest_shared_run(&self, owner: &str, keys: &[K]) -> Option<u32> {
        let most_positions = keys.len().saturating_sub(1);
        self.entries
            .iter()
            .filter(|entry| entry.owner == owner)
            .map(|entry| common_prefix(&entry.keys, keys).min(most_positions) as u32)
            .max()
    }

    /// Where the state of a sequence that reads `keys` from position
    /// `start` is worth storing on its way (specs/0176, RDO-5): where
    /// `keys` parts from a stored entry of `owner`, if a later prompt that
    /// parts there too is spared enough of its reading. `None` where the
    /// model continues at any position.
    pub fn fork_position(&self, owner: &str, keys: &[K], start: u32) -> Option<u32> {
        if self.continuation == Continuation::AtAnyPosition {
            return None;
        }
        let parting = self.longest_shared_run(owner, keys)?;
        let saved = parting.saturating_sub(start) as usize;
        (parting as usize >= FEWEST_POSITIONS_WORTH_RESTORING
            && saved > 0
            && saved.saturating_mul(SMALLEST_SHARE_OF_A_PROMPT_WORTH_STORING) >= keys.len())
        .then_some(parting)
    }

    /// The entries of `owner` made for a conversation whose newest message
    /// `keys` still holds.
    fn entries_of_the_conversation<'cache>(
        &'cache self,
        owner: &'cache str,
        keys: &'cache [K],
    ) -> impl Iterator<Item = (&'cache Entry<K>, ConversationMark)> {
        self.entries
            .iter()
            .filter(move |entry| entry.owner == owner)
            .filter_map(|entry| Some((entry, entry.conversation?)))
            .filter(move |(entry, mark)| {
                common_prefix(&entry.keys, keys) >= mark.message_end as usize
            })
    }

    /// Whether `owner` has a state made for the conversation `keys` goes
    /// on with (specs/0176, RDO-7).
    pub fn holds_the_conversation(&self, owner: &str, keys: &[K]) -> bool {
        self.entries_of_the_conversation(owner, keys)
            .next()
            .is_some()
    }

    /// Whether `keys` holds the last answer of its conversation as the
    /// engine computed it. True where no state tells (specs/0176, RDO-4).
    pub fn holds_the_answer_as_computed(&self, owner: &str, keys: &[K]) -> bool {
        self.entries_of_the_conversation(owner, keys)
            .max_by_key(|(_, mark)| mark.message_end)
            .is_none_or(|(entry, _)| {
                let computed = entry.keys.iter().chain(&entry.computed_after);
                entry.keys.len() + entry.computed_after.len() <= keys.len()
                    && computed.zip(keys).all(|(computed, key)| computed == key)
            })
    }

    /// The times `owner`'s conversations were rendered with, the one of
    /// the state used last first (specs/0176, RDO-7).
    pub fn conversation_times(&self, owner: &str) -> Vec<i64> {
        let mut marked: Vec<(u64, i64)> = self
            .entries
            .iter()
            .filter(|entry| entry.owner == owner)
            .filter_map(|entry| Some((entry.last_used, entry.conversation?.rendered_at)))
            .collect();
        marked.sort_unstable_by_key(|(last_used, _)| std::cmp::Reverse(*last_used));
        marked
            .into_iter()
            .map(|(_, rendered_at)| rendered_at)
            .collect()
    }

    /// The handle of a state of `owner` whose rewind point serves a
    /// sequence that holds the first `position` of `keys` (specs/0176,
    /// RDO-12).
    pub fn rewind_point_at(&self, owner: &str, keys: &[K], position: u32) -> Option<u64> {
        let position = position as usize;
        self.entries
            .iter()
            .find(|entry| {
                entry.owner == owner
                    && entry.rewind_position == Some(position)
                    && common_prefix(&entry.keys, keys) >= position
            })
            .map(|entry| entry.handle)
    }

    /// The most bytes a state kept for `claimant` can take now, whatever
    /// else has to go for it.
    pub fn most_room_for(&self, claimant: impl Into<Claimant>) -> u64 {
        let claimant = claimant.into();
        let staying = self.tally(|entry| !self.may_push_out(claimant, entry));
        if staying.entries >= self.limits.entries {
            return 0;
        }
        let in_the_store = self
            .limits
            .bytes
            .saturating_sub(staying.bytes)
            .saturating_sub(self.pending_bytes);
        match claimant {
            Claimant::Chat | Claimant::SuspendedChat => in_the_store,
            Claimant::Completion if self.limits.completion_entries == 0 => 0,
            Claimant::Completion => in_the_store.min(self.limits.completion_bytes),
        }
    }

    /// Keeps a chat's sequence, as [`Self::keep`] does.
    pub fn store(&mut self, owner: &str, keys: Vec<K>, bytes: u64) -> Option<Storing> {
        self.keep(owner, keys, bytes, Keeping::chat())
    }

    /// The handle to keep a sequence of `owner` under, holding `keys` in a
    /// state of `bytes` bytes, rewind point included, or `None` when it is
    /// not kept: there is no room to make for it, or the owner already has
    /// all of it stored (HPS-3, HPS-6). An entry of the owner that the new
    /// one extends is replaced by it, where the model continues at any
    /// position. Room is then made by dropping least recently used entries,
    /// the owner's own first, so one principal cannot push another's out
    /// while it has entries of its own (PCH-10). Completions and chats keep
    /// to their shares (specs/0172, FIM-29).
    pub fn keep(
        &mut self,
        owner: &str,
        keys: Vec<K>,
        bytes: u64,
        keeping: Keeping,
    ) -> Option<Storing> {
        self.keep_cut(owner, keys, Vec::new(), bytes, keeping)
    }

    /// As [`Self::keep`], for a state that was cut to `keys` after the
    /// engine had computed `computed_after` as well (specs/0176, RDO-4).
    pub fn keep_cut(
        &mut self,
        owner: &str,
        keys: Vec<K>,
        computed_after: Vec<K>,
        bytes: u64,
        keeping: Keeping,
    ) -> Option<Storing> {
        let Keeping {
            kind,
            rewind_position,
            held_for,
            conversation,
        } = keeping;
        if keys.is_empty() {
            return None;
        }
        let rewind_position = rewind_position
            .map(|position| position as usize)
            .filter(|position| *position < keys.len());
        let conversation = conversation.filter(|mark| mark.message_end as usize <= keys.len());
        if let Some(index) = self.serving_entry(owner, kind, &keys) {
            let entry = &mut self.entries[index];
            if conversation.is_some() && entry.keys.len() == keys.len() {
                entry.conversation = conversation;
                entry.computed_after = computed_after;
            }
            self.holds
                .extend(held_for.map(|request| (request, entry.handle)));
            return None;
        }
        let claimant = keeping.claimant();
        if !self.can_make_room_for(claimant, bytes) {
            return None;
        }
        let handle = self.next_handle;
        self.next_handle += 1;
        let mut replaced = None;
        // Where a state serves only its end, the entry a longer one
        // extends still serves prompts that part from it there.
        if self.continuation == Continuation::AtAnyPosition {
            let extended = self.entries.iter().position(|entry| {
                entry.owner == owner
                    && entry.kind == kind
                    && common_prefix(&entry.keys, &keys) == entry.keys.len()
            });
            if let Some(index) = extended {
                let extended = self.entries.remove(index).handle;
                for (_, held) in &mut self.holds {
                    if *held == extended {
                        *held = handle;
                    }
                }
                replaced = Some(extended);
            }
        }
        let dropped = self.make_room_for(&Newcomer {
            owner,
            claimant,
            keys: &keys,
            bytes,
        })?;
        self.uses += 1;
        self.entries.push(Entry {
            owner: owner.to_string(),
            kind,
            keys,
            handle,
            bytes,
            last_used: self.uses,
            last_completion: self.uses,
            rewind_position,
            conversation,
            computed_after,
        });
        self.holds.extend(held_for.map(|request| (request, handle)));
        Some(Storing {
            handle,
            replaced,
            dropped,
        })
    }

    /// Whether nothing has to be stored for a state of `owner` that holds
    /// `keys`.
    pub fn has_stored(&self, owner: &str, kind: EntryKind, keys: &[K]) -> bool {
        self.serving_entry(owner, kind, keys).is_some()
    }

    /// The entry that a request with a state of `keys` goes on from as well:
    /// one that is held where there is one, and otherwise the largest, so
    /// that [`Self::can_hold_all`] counts enough whichever is left later.
    fn serving_entry(&self, owner: &str, kind: EntryKind, keys: &[K]) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.serves_as(owner, kind, keys, self.continuation))
            .max_by_key(|(_, entry)| (self.is_held(entry.handle), entry.bytes))
            .map(|(index, _)| index)
    }

    /// Whether all of `leaving` could be held for requests that wait
    /// (specs/0172, FIM-32). It counts the room [`Self::keep_cut`] makes for
    /// them, and what is held in their place where the store has them already.
    pub fn can_hold_all(&self, leaving: &[Suspending<'_, K>]) -> bool {
        let held = self.tally(|entry| !self.may_push_out(Claimant::SuspendedChat, entry));
        let mut entries = held.entries;
        let mut bytes = held.bytes.saturating_add(self.pending_bytes);
        for state in leaving {
            let stored = self
                .serving_entry(state.owner, EntryKind::Chat, &state.keys)
                .map(|index| &self.entries[index]);
            if stored.is_some_and(|entry| self.is_held(entry.handle)) {
                continue;
            }
            let stored_bytes = stored.map_or(0, |entry| entry.bytes);
            entries += 1;
            bytes = bytes.saturating_add(state.bytes.max(stored_bytes));
        }
        entries <= self.limits.entries && bytes <= self.limits.bytes
    }

    /// Ends the holds of every request that `still_waits` denies.
    pub fn keep_holds_where(&mut self, still_waits: impl Fn(RequestId) -> bool) {
        self.holds.retain(|(request, _)| still_waits(*request));
    }

    fn is_held(&self, handle: u64) -> bool {
        self.holds.iter().any(|(_, held)| *held == handle)
    }

    fn tally(&self, counted: impl Fn(&Entry<K>) -> bool) -> Tally {
        self.entries
            .iter()
            .filter(|entry| counted(entry))
            .fold(Tally::default(), |tally, entry| Tally {
                entries: tally.entries + 1,
                bytes: tally.bytes.saturating_add(entry.bytes),
            })
    }

    /// Whether `claimant` may push `entry` out: a chat pushes a completion
    /// out only where it waits for one, and nothing pushes out what a
    /// waiting request goes on from (specs/0172, FIM-29 and FIM-55).
    fn may_push_out(&self, claimant: Claimant, entry: &Entry<K>) -> bool {
        (claimant != Claimant::Chat || entry.kind == EntryKind::Chat) && !self.is_held(entry.handle)
    }

    /// Whether a state of `bytes` bytes can be kept, whatever else has to
    /// go for it.
    pub fn can_make_room_for(&self, claimant: impl Into<Claimant>, bytes: u64) -> bool {
        let room = self.most_room_for(claimant);
        room > 0 && bytes <= room
    }

    /// Drops what stands in the way of `newcomer`. A completion first makes
    /// its room among completions, up to their share, and then among chats.
    /// A suspended chat makes it among chats and only then among
    /// completions. What goes is chosen as if nothing were lent, and borrowed
    /// states then go for the room that is still lacking.
    fn make_room_for(&mut self, newcomer: &Newcomer<'_, K>) -> Option<Vec<u64>> {
        let &Newcomer {
            owner,
            claimant,
            bytes,
            ..
        } = newcomer;
        let is_completion = |entry: &Entry<K>| entry.kind == EntryKind::Completion;
        let is_chat = |entry: &Entry<K>| entry.kind == EntryKind::Chat;
        let mut dropped = Vec::new();
        if claimant == Claimant::Completion {
            let is_its_owners = |entry: &Entry<K>| is_completion(entry) && entry.owner == owner;
            while self.tally(is_its_owners).entries >= MOST_COMPLETIONS_OF_ONE_OWNER {
                let next = self.next_to_go_for(newcomer, is_its_owners)?;
                self.let_go(next, &mut dropped);
            }
            loop {
                let completions = self.tally(is_completion);
                if completions.entries < self.limits.completion_entries
                    && completions.bytes.saturating_add(bytes) <= self.limits.completion_bytes
                {
                    break;
                }
                let next = self.next_to_go_for(newcomer, is_completion)?;
                self.let_go(next, &mut dropped);
            }
        }
        while self.entries.len() >= self.limits.entries
            || self.kept_bytes().saturating_add(bytes) > self.limits.bytes
        {
            let next = self.next_to_go_for(newcomer, is_chat).or_else(|| {
                (claimant != Claimant::Chat)
                    .then(|| self.next_to_go_for(newcomer, is_completion))
                    .flatten()
            })?;
            self.let_go(next, &mut dropped);
        }
        self.take_back_lent_room_for(newcomer, &mut dropped);
        Some(dropped)
    }

    /// The least recently used entry that `may_go` allows and no waiting
    /// request goes on from, one of `owner`'s own where it has any (PCH-10).
    fn least_recently_used(
        &self,
        owner: &str,
        may_go: impl Fn(&Entry<K>) -> bool,
    ) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| may_go(entry) && !self.is_held(entry.handle))
            .min_by_key(|(_, entry)| (entry.owner != owner, entry.last_used))
            .map(|(index, _)| index)
    }

    /// Counts `bytes` that the runtime is about to hold for a rewind
    /// point of `owner`'s running request of `kind`, and returns the
    /// handles of the states to drop first so that they fit. A chat makes
    /// its room among chats. A completion pushes nothing out before it has
    /// ended, or it would take more than its share (specs/0172, FIM-29).
    /// `None`, with nothing counted, when the room cannot be made
    /// (specs/0129, RPR-4).
    pub fn hold_pending(&mut self, owner: &str, kind: EntryKind, bytes: u64) -> Option<Vec<u64>> {
        if !self.can_make_room_for(kind, bytes) {
            return None;
        }
        let mut dropped = Vec::new();
        while self.kept_bytes().saturating_add(bytes) > self.limits.bytes {
            if kind == EntryKind::Completion {
                return None;
            }
            let next = self.least_recently_used(owner, |entry| entry.kind == EntryKind::Chat)?;
            self.let_go(next, &mut dropped);
        }
        self.take_back_lent_room(0, bytes, |_| false, &mut dropped);
        self.pending_bytes += bytes;
        Some(dropped)
    }

    /// Takes back what [`Self::hold_pending`] counted, when the rewind
    /// point is dropped or becomes part of a stored state's bytes.
    pub fn release_pending(&mut self, bytes: u64) {
        self.pending_bytes = self.pending_bytes.saturating_sub(bytes);
    }

    /// Forgets the entry under `handle`, whose state the runtime could not
    /// keep or could not restore.
    pub fn forget(&mut self, handle: u64) {
        self.entries.retain(|entry| entry.handle != handle);
        self.borrowed.retain(|entry| entry.handle != handle);
        self.holds.retain(|(_, held)| *held != handle);
    }

    /// Drops every entry of `owner` and returns their handles (PCH-8).
    pub fn forget_owner(&mut self, owner: &str) -> Vec<u64> {
        let mut dropped = Vec::new();
        for entries in [&mut self.entries, &mut self.borrowed] {
            entries.retain(|entry| {
                if entry.owner == owner {
                    dropped.push(entry.handle);
                    return false;
                }
                true
            });
        }
        self.holds.retain(|(_, held)| !dropped.contains(held));
        dropped
    }
}

#[cfg(test)]
#[path = "prefix_cache_rewind_tests.rs"]
mod rewind_tests;

#[cfg(test)]
#[path = "prefix_cache_conversation_tests.rs"]
mod conversation_tests;

#[cfg(test)]
#[path = "prefix_cache_share_tests.rs"]
mod share_tests;

#[cfg(test)]
#[path = "prefix_cache_lending_tests.rs"]
mod lending_tests;

#[cfg(test)]
#[path = "prefix_cache_lending_trace_tests.rs"]
mod lending_trace_tests;

#[cfg(test)]
mod tests {
    use super::*;

    const SYSTEM_ONE: &str = "system prompt number one. ";
    const SYSTEM_TWO: &str = "system prompt number two. ";

    fn keys(text: &str) -> Vec<char> {
        text.chars().collect()
    }

    fn stored(cache: &mut PrefixCache<char>, owner: &str, text: &str, bytes: u64) -> Storing {
        cache
            .store(owner, keys(text), bytes)
            .expect("the sequence is stored")
    }

    fn positions_found(cache: &PrefixCache<char>, owner: &str, text: &str) -> Option<u32> {
        cache
            .longest_prefix(owner, &keys(text))
            .map(|prefix| prefix.positions)
    }

    #[test]
    fn the_longest_prefix_is_found_at_the_exact_point_where_sequences_part() {
        let mut cache = PrefixCache::new(1000, 4, Continuation::AtAnyPosition);
        let one = stored(&mut cache, "app-a", &format!("{SYSTEM_ONE}question"), 10);
        let two = stored(&mut cache, "app-a", &format!("{SYSTEM_TWO}question"), 10);

        assert_eq!(
            cache.longest_prefix("app-a", &keys(&format!("{SYSTEM_ONE}another"))),
            Some(StoredPrefix {
                handle: one.handle,
                positions: SYSTEM_ONE.len() as u32,
                entry_positions: (SYSTEM_ONE.len() + 8) as u32,
            })
        );
        assert_eq!(
            cache
                .longest_prefix("app-a", &keys(SYSTEM_TWO))
                .map(|prefix| prefix.handle),
            Some(two.handle)
        );
        assert_eq!(
            cache.longest_prefix("app-a", &keys("other text entirely")),
            None
        );
    }

    #[test]
    fn another_owner_finds_nothing_for_the_same_text() {
        let mut cache = PrefixCache::new(1000, 4, Continuation::AtAnyPosition);
        stored(&mut cache, "app-a", SYSTEM_ONE, 10);

        assert_eq!(positions_found(&cache, "app-b", SYSTEM_ONE), None);
        assert!(positions_found(&cache, "app-a", SYSTEM_ONE).is_some());
    }

    #[test]
    fn an_equal_run_too_short_for_the_copy_is_not_used() {
        let mut cache = PrefixCache::new(1_000_000, 4, Continuation::AtAnyPosition);
        let fifteen = "a".repeat(15);
        stored(&mut cache, "app-a", &format!("{fifteen}|first"), 10);
        assert_eq!(
            positions_found(&cache, "app-a", &format!("{fifteen}|other")),
            Some(16)
        );
        assert_eq!(
            positions_found(&cache, "app-a", &format!("{fifteen}?other")),
            None
        );

        let shared = "s".repeat(31);
        let long_entry = format!("{shared}{}", "x".repeat(2048 - 31));
        stored(&mut cache, "app-b", &long_entry, 10);
        assert_eq!(
            positions_found(&cache, "app-b", &format!("{shared}y")),
            None
        );
        assert_eq!(
            positions_found(&cache, "app-b", &format!("{shared}xy")),
            Some(32)
        );
    }

    #[test]
    fn a_longer_sequence_replaces_the_entry_it_extends() {
        let mut cache = PrefixCache::new(1000, 4, Continuation::AtAnyPosition);
        let first = stored(&mut cache, "app-a", SYSTEM_ONE, 10);
        let grown = stored(&mut cache, "app-a", &format!("{SYSTEM_ONE}answer"), 30);

        assert_eq!(grown.replaced, Some(first.handle));
        assert!(grown.dropped.is_empty());
        assert_eq!(cache.held_bytes(), 30);
        assert_eq!(cache.entry_count(), 1);
        assert_eq!(
            cache.store("app-a", keys(&format!("{SYSTEM_ONE}ans")), 20),
            None
        );
    }

    #[test]
    fn a_full_store_drops_its_least_recently_used_entry() {
        let mut cache = PrefixCache::new(1000, 2, Continuation::AtAnyPosition);
        stored(&mut cache, "app-a", &"a".repeat(20), 10);
        let unused = stored(&mut cache, "app-a", &"b".repeat(20), 10);
        cache.use_prefix("app-a", &keys(&"a".repeat(20)));

        let third = stored(&mut cache, "app-a", &"c".repeat(20), 10);

        assert_eq!(third.dropped, vec![unused.handle]);
        assert!(positions_found(&cache, "app-a", &"b".repeat(20)).is_none());
        assert!(positions_found(&cache, "app-a", &"a".repeat(20)).is_some());
    }

    #[test]
    fn room_is_made_by_bytes_and_a_large_entry_outlives_many_small_ones() {
        let mut cache = PrefixCache::new(1000, 64, Continuation::AtAnyPosition);
        let large_text = "L".repeat(40);
        stored(&mut cache, "app-a", &large_text, 600);
        for request in 0..8 {
            let text = format!("{request}{}", "s".repeat(20));
            stored(&mut cache, "app-a", &text, 40);
            cache.use_prefix("app-a", &keys(&large_text));
        }
        assert_eq!(cache.entry_count(), 9);
        assert!(positions_found(&cache, "app-a", &large_text).is_some());

        let overflowing = stored(&mut cache, "app-a", &"z".repeat(20), 100);
        assert_eq!(overflowing.dropped.len(), 1);
        assert!(positions_found(&cache, "app-a", &large_text).is_some());
        assert!(cache.held_bytes() <= 1000);
    }

    #[test]
    fn a_state_larger_than_the_store_is_not_stored() {
        let mut cache = PrefixCache::new(100, 4, Continuation::AtAnyPosition);
        stored(&mut cache, "app-a", &"a".repeat(20), 60);

        assert_eq!(cache.store("app-a", keys(&"b".repeat(20)), 101), None);
        assert_eq!(cache.entry_count(), 1);
    }

    #[test]
    fn a_principal_that_fills_the_store_replaces_its_own_entry_not_anothers() {
        let mut cache = PrefixCache::new(1000, 2, Continuation::AtAnyPosition);
        stored(&mut cache, "app-b", &"b".repeat(20), 10);
        stored(&mut cache, "app-a", &"a".repeat(20), 10);
        cache.use_prefix("app-a", &keys(&"a".repeat(20)));

        stored(&mut cache, "app-a", &"c".repeat(20), 10);

        assert!(positions_found(&cache, "app-b", &"b".repeat(20)).is_some());
        assert!(positions_found(&cache, "app-a", &"a".repeat(20)).is_none());
        assert!(positions_found(&cache, "app-a", &"c".repeat(20)).is_some());
    }

    #[test]
    fn forgetting_an_owner_drops_its_entries_only() {
        let mut cache = PrefixCache::new(1000, 4, Continuation::AtAnyPosition);
        let dropped = stored(&mut cache, "app-a", &"a".repeat(20), 10);
        let kept = stored(&mut cache, "app-b", &"b".repeat(20), 10);

        assert_eq!(cache.forget_owner("app-a"), vec![dropped.handle]);
        assert!(positions_found(&cache, "app-a", &"a".repeat(20)).is_none());
        assert!(positions_found(&cache, "app-b", &"b".repeat(20)).is_some());

        cache.forget(kept.handle);
        assert_eq!(cache.entry_count(), 0);
    }

    #[test]
    fn a_state_that_serves_only_its_end_is_found_only_by_prompts_that_continue_it() {
        let mut cache = PrefixCache::new(1000, 8, Continuation::AtItsEndOnly);
        let first_prompt = format!("{SYSTEM_ONE}first question");
        let second_prompt = format!("{SYSTEM_ONE}second question");
        let first = stored(&mut cache, "app-a", &format!("{first_prompt} answer"), 10);

        assert_eq!(positions_found(&cache, "app-a", &second_prompt), None);
        assert_eq!(
            cache.fork_position("app-a", &keys(&second_prompt), 0),
            Some(SYSTEM_ONE.len() as u32)
        );
        assert_eq!(cache.fork_position("app-b", &keys(&second_prompt), 0), None);

        let checkpoint = stored(&mut cache, "app-a", SYSTEM_ONE, 10);
        assert!(checkpoint.dropped.is_empty());
        assert_eq!(
            cache.longest_prefix("app-a", &keys(&second_prompt)),
            Some(StoredPrefix {
                handle: checkpoint.handle,
                positions: SYSTEM_ONE.len() as u32,
                entry_positions: SYSTEM_ONE.len() as u32,
            })
        );
        assert_eq!(
            cache.fork_position("app-a", &keys(&second_prompt), SYSTEM_ONE.len() as u32),
            None
        );

        let continued = format!("{first_prompt} answer and a follow-up");
        assert_eq!(
            cache
                .longest_prefix("app-a", &keys(&continued))
                .map(|prefix| prefix.handle),
            Some(first.handle)
        );
        let grown = stored(&mut cache, "app-a", &continued, 10);
        assert!(grown.dropped.is_empty());
        assert_eq!(cache.entry_count(), 3);
        assert_eq!(cache.store("app-a", keys(SYSTEM_ONE), 10), None);
    }

    #[test]
    fn the_same_prompt_again_forks_one_position_before_its_end() {
        let mut cache = PrefixCache::new(1000, 8, Continuation::AtItsEndOnly);
        let prompt = "the very same prompt, asked twice";
        stored(&mut cache, "app-a", &format!("{prompt} and its answer"), 10);

        assert_eq!(
            cache.fork_position("app-a", &keys(prompt), 0),
            Some(prompt.len() as u32 - 1)
        );
        let any_cut: PrefixCache<char> = PrefixCache::new(1000, 8, Continuation::AtAnyPosition);
        assert_eq!(any_cut.fork_position("app-a", &keys(prompt), 0), None);
    }

    #[test]
    fn a_store_without_room_keeps_nothing() {
        let mut no_entries: PrefixCache<char> =
            PrefixCache::new(1000, 0, Continuation::AtAnyPosition);
        assert_eq!(no_entries.store("app-a", keys(SYSTEM_ONE), 10), None);
        let mut no_bytes: PrefixCache<char> = PrefixCache::new(0, 4, Continuation::AtAnyPosition);
        assert_eq!(no_bytes.store("app-a", keys(SYSTEM_ONE), 10), None);
        assert_eq!(no_bytes.held_bytes(), 0);
    }
}

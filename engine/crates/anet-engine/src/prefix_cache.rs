//! The index of the stored prefixes of one model (specs/0065, HPS-2 to
//! HPS-6; specs/0063, PCH-2, PCH-3, PCH-8 and PCH-10). The runtime keeps
//! each finished sequence's state in host memory under a handle; this
//! index says which positions each state holds, whose it is, how large it
//! is and which to drop. The longest stored prefix of a prompt is found by
//! comparing it with each entry, position by position.

/// The fewest equal positions worth restoring a stored state for.
const FEWEST_POSITIONS_WORTH_RESTORING: usize = 16;

/// Restoring copies a whole stored state, whatever part of it the prompt
/// shares, so an equal run shorter than this fraction of the entry is not
/// worth the copy (HPS-4).
const SMALLEST_SHARE_OF_AN_ENTRY_WORTH_RESTORING: usize = 64;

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
/// handles of the states to drop first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Storing {
    pub handle: u64,
    pub dropped: Vec<u64>,
}

#[derive(Debug)]
struct Entry<K> {
    owner: String,
    keys: Vec<K>,
    handle: u64,
    bytes: u64,
    last_used: u64,
    /// A position before the entry's end that the runtime can also
    /// continue the state from (specs/0129, RPR-2).
    rewind_position: Option<usize>,
}

#[derive(Debug)]
pub struct PrefixCache<K> {
    entries: Vec<Entry<K>>,
    /// Bytes the runtime holds for rewind points whose sequences have not
    /// ended, counted against the limit like a stored state (RPR-4).
    pending_bytes: u64,
    byte_limit: u64,
    entry_limit: usize,
    continuation: Continuation,
    next_handle: u64,
    uses: u64,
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

impl<K: PartialEq> PrefixCache<K> {
    /// A store of at most `entry_limit` states and `byte_limit` bytes;
    /// either at 0 keeps nothing.
    pub fn new(byte_limit: u64, entry_limit: u32, continuation: Continuation) -> Self {
        Self {
            entries: Vec::new(),
            pending_bytes: 0,
            byte_limit,
            entry_limit: entry_limit as usize,
            continuation,
            next_handle: 0,
            uses: 0,
        }
    }

    /// The bytes charged for the stored states, their rewind points and
    /// the rewind points still pending.
    pub fn held_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|entry| entry.bytes)
            .sum::<u64>()
            .saturating_add(self.pending_bytes)
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// The longest prefix of `keys` that `owner` has stored and that is
    /// worth restoring (PCH-2, PCH-3, HPS-4).
    pub fn longest_prefix(&self, owner: &str, keys: &[K]) -> Option<StoredPrefix> {
        self.longest_match(owner, keys)
            .map(|(index, positions)| self.stored_prefix(index, positions))
    }

    /// `longest_prefix`, marking the entry as used now.
    pub fn use_prefix(&mut self, owner: &str, keys: &[K]) -> Option<StoredPrefix> {
        let (index, positions) = self.longest_match(owner, keys)?;
        self.uses += 1;
        self.entries[index].last_used = self.uses;
        Some(self.stored_prefix(index, positions))
    }

    fn stored_prefix(&self, index: usize, positions: usize) -> StoredPrefix {
        let entry = &self.entries[index];
        StoredPrefix {
            handle: entry.handle,
            positions: positions as u32,
            entry_positions: entry.keys.len() as u32,
        }
    }

    fn longest_match(&self, owner: &str, keys: &[K]) -> Option<(usize, usize)> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.owner == owner)
            .filter_map(|(index, entry)| {
                let equal_positions = common_prefix(&entry.keys, keys);
                let positions = match self.continuation {
                    Continuation::AtAnyPosition => {
                        is_worth_restoring(equal_positions, entry.keys.len())
                            .then_some(equal_positions)
                    }
                    Continuation::AtItsEndOnly => {
                        Self::end_or_rewind_position(entry, equal_positions, keys.len())
                    }
                }?;
                Some((index, positions))
            })
            .max_by_key(|(_, positions)| *positions)
    }

    /// Where a prompt of `prompt_positions` positions, equal to `entry`
    /// in its first `equal_positions`, can start from an entry that
    /// continues at its end or at its rewind position only. The prompt's
    /// last position is always read, so an entry that is the whole prompt
    /// serves it from its rewind position where it has one (specs/0129,
    /// RPR-3).
    fn end_or_rewind_position(
        entry: &Entry<K>,
        equal_positions: usize,
        prompt_positions: usize,
    ) -> Option<usize> {
        let entry_positions = entry.keys.len();
        let rewind_position = entry.rewind_position.filter(|rewind_position| {
            *rewind_position <= equal_positions && *rewind_position < prompt_positions
        });
        let end_position = (equal_positions == entry_positions).then_some(entry_positions);
        let position = match (end_position, rewind_position) {
            (Some(end_position), Some(rewind_position)) if end_position >= prompt_positions => {
                rewind_position
            }
            (Some(end_position), _) => end_position,
            (None, Some(rewind_position)) => rewind_position,
            (None, None) => return None,
        };
        (position >= FEWEST_POSITIONS_WORTH_RESTORING).then_some(position)
    }

    /// The position at which the state of a sequence reading `keys` is
    /// worth storing on its way (HPS-11): the longest run `keys` shares
    /// with a stored entry of `owner` that the model cannot continue from,
    /// because the run ends inside the entry. The last position of `keys`
    /// is left to read. `None` where the model continues at any position,
    /// or a stored entry already ends at that run or past it.
    pub fn fork_position(&self, owner: &str, keys: &[K]) -> Option<u32> {
        if self.continuation == Continuation::AtAnyPosition {
            return None;
        }
        let most_positions = keys.len().saturating_sub(1);
        let longest_shared_run = self
            .entries
            .iter()
            .filter(|entry| entry.owner == owner)
            .map(|entry| common_prefix(&entry.keys, keys).min(most_positions))
            .max()?;
        let already_restorable = self
            .longest_match(owner, keys)
            .map_or(0, |(_, positions)| positions);
        (longest_shared_run >= FEWEST_POSITIONS_WORTH_RESTORING
            && longest_shared_run > already_restorable)
            .then_some(longest_shared_run as u32)
    }

    /// The handle to keep a sequence of `owner` under, holding `keys` in a
    /// state of `bytes` bytes, or `None` when it is not kept: the store
    /// keeps nothing, the state alone is larger than the store, or the
    /// owner already has all of it stored (HPS-3, HPS-6). An entry of the
    /// owner that the new one extends is replaced by it, where the model
    /// continues at any position. Room is then made
    /// by dropping least recently used entries, the owner's own first, so
    /// one principal cannot push another's out while it has entries of its
    /// own (PCH-10).
    pub fn store(&mut self, owner: &str, keys: Vec<K>, bytes: u64) -> Option<Storing> {
        self.store_with_rewind_point(owner, keys, bytes, None)
    }

    /// As [`Self::store`], for a state the runtime can also continue from
    /// `rewind_position`, a position before its end; `bytes` counts the
    /// rewind point too (specs/0129, RPR-2 and RPR-4).
    pub fn store_with_rewind_point(
        &mut self,
        owner: &str,
        keys: Vec<K>,
        bytes: u64,
        rewind_position: Option<u32>,
    ) -> Option<Storing> {
        if keys.is_empty() || self.entry_limit == 0 || bytes > self.byte_limit {
            return None;
        }
        let rewind_position = rewind_position
            .map(|position| position as usize)
            .filter(|position| *position < keys.len());
        let already_stored = self.entries.iter().any(|entry| {
            entry.owner == owner
                && common_prefix(&entry.keys, &keys) == keys.len()
                && (self.continuation == Continuation::AtAnyPosition
                    || entry.keys.len() == keys.len())
        });
        if already_stored {
            return None;
        }
        let mut dropped = Vec::new();
        // Where a state serves only its end, the entry a longer one
        // extends still serves prompts that part from it there.
        if self.continuation == Continuation::AtAnyPosition {
            let extended = self.entries.iter().position(|entry| {
                entry.owner == owner && common_prefix(&entry.keys, &keys) == entry.keys.len()
            });
            if let Some(index) = extended {
                dropped.push(self.entries.remove(index).handle);
            }
        }
        while self.entries.len() >= self.entry_limit
            || self.held_bytes().saturating_add(bytes) > self.byte_limit
        {
            dropped.push(self.drop_least_recently_used(owner)?);
        }
        self.uses += 1;
        let handle = self.next_handle;
        self.next_handle += 1;
        self.entries.push(Entry {
            owner: owner.to_string(),
            keys,
            handle,
            bytes,
            last_used: self.uses,
            rewind_position,
        });
        Some(Storing { handle, dropped })
    }

    /// Drops the least recently used entry, one of `owner`'s own where it
    /// has any (PCH-10), and returns its handle.
    fn drop_least_recently_used(&mut self, owner: &str) -> Option<u64> {
        let least_recently_used_of = |entries: &[Entry<K>], only_owner: Option<&str>| {
            entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| only_owner.is_none_or(|owner| entry.owner == owner))
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(index, _)| index)
        };
        let dropped_index = least_recently_used_of(&self.entries, Some(owner))
            .or_else(|| least_recently_used_of(&self.entries, None))?;
        Some(self.entries.remove(dropped_index).handle)
    }

    /// Counts `bytes` that the runtime is about to hold for a rewind
    /// point of `owner`'s running request, and returns the handles of the
    /// states to drop first so that they fit. `None`, with nothing
    /// counted, when the store keeps nothing or cannot make the room
    /// (specs/0129, RPR-4).
    pub fn hold_pending(&mut self, owner: &str, bytes: u64) -> Option<Vec<u64>> {
        if self.entry_limit == 0 || bytes > self.byte_limit.saturating_sub(self.pending_bytes) {
            return None;
        }
        let mut dropped = Vec::new();
        while self.held_bytes().saturating_add(bytes) > self.byte_limit {
            dropped.push(self.drop_least_recently_used(owner)?);
        }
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
    }

    /// Drops every entry of `owner` and returns their handles (PCH-8).
    pub fn forget_owner(&mut self, owner: &str) -> Vec<u64> {
        let mut dropped = Vec::new();
        self.entries.retain(|entry| {
            if entry.owner == owner {
                dropped.push(entry.handle);
                return false;
            }
            true
        });
        dropped
    }
}

#[cfg(test)]
#[path = "prefix_cache_rewind_tests.rs"]
mod rewind_tests;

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

        assert_eq!(grown.dropped, vec![first.handle]);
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
            cache.fork_position("app-a", &keys(&second_prompt)),
            Some(SYSTEM_ONE.len() as u32)
        );
        assert_eq!(cache.fork_position("app-b", &keys(&second_prompt)), None);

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
        assert_eq!(cache.fork_position("app-a", &keys(&second_prompt)), None);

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
            cache.fork_position("app-a", &keys(prompt)),
            Some(prompt.len() as u32 - 1)
        );
        let any_cut: PrefixCache<char> = PrefixCache::new(1000, 8, Continuation::AtAnyPosition);
        assert_eq!(any_cut.fork_position("app-a", &keys(prompt)), None);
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

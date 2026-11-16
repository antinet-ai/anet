//! The index of cached prefixes of one model (specs/0063, PCH-1 to PCH-4
//! and PCH-8). Each cached sequence of positions is held in the context by
//! a parking sequence, so the model has at most as many as it has parking
//! sequences, and the longest cached prefix of a prompt is found by
//! comparing it with each, position by position. The runtime moves the
//! cells; this index says which and counts them.

/// What the runtime does to the context for the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eviction {
    /// Remove what `sequence` holds from `from_position` on.
    Truncate { sequence: u32, from_position: u32 },
    /// Remove everything `sequence` holds.
    Drop { sequence: u32 },
}

/// A cached prefix a prompt can start from: `positions` positions held by
/// `sequence`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachedPrefix {
    pub sequence: u32,
    pub positions: u32,
}

/// Where a finished sequence is to be parked, after the evictions that
/// make the parking sequence empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parking {
    pub sequence: u32,
    pub evictions: Vec<Eviction>,
}

#[derive(Debug)]
struct Entry<K> {
    owner: String,
    keys: Vec<K>,
    /// How many of the positions are the prompt; the rest is the answer.
    prompt_positions: u32,
    sequence: u32,
    last_used: u64,
}

#[derive(Debug)]
pub struct PrefixCache<K> {
    entries: Vec<Entry<K>>,
    free_parking_sequences: Vec<u32>,
    uses: u64,
}

fn common_prefix<K: PartialEq>(left: &[K], right: &[K]) -> usize {
    left.iter()
        .zip(right)
        .take_while(|(left_key, right_key)| left_key == right_key)
        .count()
}

impl<K: PartialEq> PrefixCache<K> {
    pub fn new(parking_sequences: Vec<u32>) -> Self {
        Self {
            entries: Vec::new(),
            free_parking_sequences: parking_sequences,
            uses: 0,
        }
    }

    /// The context cells the cached sequences hold. Cells two of them
    /// share are counted for each, so the count never falls short.
    pub fn held_cells(&self) -> u64 {
        self.entries
            .iter()
            .map(|entry| entry.keys.len() as u64)
            .sum()
    }

    /// The longest prefix of `keys` that `owner` has cached (PCH-2, PCH-3).
    pub fn longest_prefix(&self, owner: &str, keys: &[K]) -> Option<CachedPrefix> {
        self.longest_match(owner, keys)
            .map(|(index, positions)| CachedPrefix {
                sequence: self.entries[index].sequence,
                positions: positions as u32,
            })
    }

    /// `longest_prefix`, marking the entry as used now.
    pub fn use_prefix(&mut self, owner: &str, keys: &[K]) -> Option<CachedPrefix> {
        let (index, positions) = self.longest_match(owner, keys)?;
        self.uses += 1;
        self.entries[index].last_used = self.uses;
        Some(CachedPrefix {
            sequence: self.entries[index].sequence,
            positions: positions as u32,
        })
    }

    fn longest_match(&self, owner: &str, keys: &[K]) -> Option<(usize, usize)> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.owner == owner)
            .map(|(index, entry)| (index, common_prefix(&entry.keys, keys)))
            .filter(|(_, positions)| *positions > 0)
            .max_by_key(|(_, positions)| *positions)
    }

    /// Where to park a sequence of `owner` holding `keys`, or `None` when
    /// it is not worth keeping: the model has no parking sequence, or the
    /// owner already has all of it cached. An entry of the owner that the
    /// new one extends gives up its parking sequence to it; otherwise a
    /// free one is used, or the owner's own least recently used entry's,
    /// or, where the owner has none, the least recently used of all.
    pub fn park(&mut self, owner: &str, keys: Vec<K>, prompt_positions: u32) -> Option<Parking> {
        if keys.is_empty() {
            return None;
        }
        let already_cached = self
            .entries
            .iter()
            .any(|entry| entry.owner == owner && common_prefix(&entry.keys, &keys) == keys.len());
        if already_cached {
            return None;
        }
        let extended = self.entries.iter().position(|entry| {
            entry.owner == owner && common_prefix(&entry.keys, &keys) == entry.keys.len()
        });
        let mut evictions = Vec::new();
        let sequence = if let Some(index) = extended {
            let replaced = self.entries.remove(index);
            evictions.push(Eviction::Drop {
                sequence: replaced.sequence,
            });
            replaced.sequence
        } else if let Some(sequence) = self.free_parking_sequences.pop() {
            sequence
        } else {
            // A principal whose prompts fill the cache replaces its own
            // entries, so it cannot push another principal's out.
            let least_recently_used_of = |entries: &[Entry<K>], only_owner: Option<&str>| {
                entries
                    .iter()
                    .enumerate()
                    .filter(|(_, entry)| only_owner.is_none_or(|owner| entry.owner == owner))
                    .min_by_key(|(_, entry)| entry.last_used)
                    .map(|(index, _)| index)
            };
            let replaced_index = least_recently_used_of(&self.entries, Some(owner))
                .or_else(|| least_recently_used_of(&self.entries, None))?;
            let replaced = self.entries.remove(replaced_index);
            evictions.push(Eviction::Drop {
                sequence: replaced.sequence,
            });
            replaced.sequence
        };
        self.uses += 1;
        self.entries.push(Entry {
            owner: owner.to_string(),
            keys,
            prompt_positions,
            sequence,
            last_used: self.uses,
        });
        Some(Parking {
            sequence,
            evictions,
        })
    }

    /// Frees at least `cells` cells where it can (PCH-4): the least
    /// recently used entry first, its answer before its prompt.
    pub fn release(&mut self, cells: u64) -> (u64, Vec<Eviction>) {
        let mut freed = 0u64;
        let mut evictions = Vec::new();
        while freed < cells {
            let Some(index) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(index, _)| index)
            else {
                break;
            };
            let entry = &mut self.entries[index];
            let prompt_positions = entry.prompt_positions as usize;
            if entry.keys.len() > prompt_positions {
                freed += (entry.keys.len() - prompt_positions) as u64;
                entry.keys.truncate(prompt_positions);
                evictions.push(Eviction::Truncate {
                    sequence: entry.sequence,
                    from_position: entry.prompt_positions,
                });
                continue;
            }
            let dropped = self.entries.remove(index);
            freed += dropped.keys.len() as u64;
            self.free_parking_sequences.push(dropped.sequence);
            evictions.push(Eviction::Drop {
                sequence: dropped.sequence,
            });
        }
        (freed, evictions)
    }

    /// Drops every entry of `owner` (PCH-8).
    pub fn forget_owner(&mut self, owner: &str) -> Vec<Eviction> {
        let mut evictions = Vec::new();
        let mut kept = Vec::with_capacity(self.entries.len());
        for entry in self.entries.drain(..) {
            if entry.owner == owner {
                self.free_parking_sequences.push(entry.sequence);
                evictions.push(Eviction::Drop {
                    sequence: entry.sequence,
                });
            } else {
                kept.push(entry);
            }
        }
        self.entries = kept;
        evictions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(text: &str) -> Vec<char> {
        text.chars().collect()
    }

    fn parked(cache: &mut PrefixCache<char>, owner: &str, text: &str, prompt: u32) -> Parking {
        cache
            .park(owner, keys(text), prompt)
            .expect("the sequence is parked")
    }

    #[test]
    fn the_longest_prefix_is_found_at_the_exact_point_where_sequences_part() {
        let mut cache = PrefixCache::new(vec![10, 11]);
        parked(&mut cache, "app-a", "system one. question", 12);
        parked(&mut cache, "app-a", "system two. question", 12);

        assert_eq!(
            cache.longest_prefix("app-a", &keys("system one. another")),
            Some(CachedPrefix {
                sequence: 11,
                positions: 12
            })
        );
        assert_eq!(
            cache.longest_prefix("app-a", &keys("system two")),
            Some(CachedPrefix {
                sequence: 10,
                positions: 10
            })
        );
        assert_eq!(cache.longest_prefix("app-a", &keys("other")), None);
    }

    #[test]
    fn another_owner_finds_nothing_for_the_same_text() {
        let mut cache = PrefixCache::new(vec![10]);
        parked(&mut cache, "app-a", "the same prompt", 15);

        assert_eq!(
            cache.longest_prefix("app-b", &keys("the same prompt")),
            None
        );
        assert!(
            cache
                .longest_prefix("app-a", &keys("the same prompt"))
                .is_some()
        );
    }

    #[test]
    fn a_longer_sequence_takes_over_the_parking_of_the_one_it_extends() {
        let mut cache = PrefixCache::new(vec![10, 11]);
        let first = parked(&mut cache, "app-a", "prompt", 6);
        let grown = parked(&mut cache, "app-a", "prompt answer more", 6);

        assert_eq!(first.sequence, grown.sequence);
        assert_eq!(
            grown.evictions,
            vec![Eviction::Drop {
                sequence: first.sequence
            }]
        );
        assert_eq!(cache.held_cells(), 18);
        assert_eq!(cache.park("app-a", keys("prompt ans"), 6), None);
    }

    #[test]
    fn a_full_cache_replaces_its_least_recently_used_entry() {
        let mut cache = PrefixCache::new(vec![10, 11]);
        parked(&mut cache, "app-a", "aaaa", 4);
        parked(&mut cache, "app-a", "bbbb", 4);
        cache.use_prefix("app-a", &keys("aaaa"));

        let third = parked(&mut cache, "app-a", "cccc", 4);

        assert_eq!(third.evictions.len(), 1);
        assert!(cache.longest_prefix("app-a", &keys("bbbb")).is_none());
        assert!(cache.longest_prefix("app-a", &keys("aaaa")).is_some());
    }

    #[test]
    fn a_principal_that_fills_the_cache_replaces_its_own_entry_not_anothers() {
        let mut cache = PrefixCache::new(vec![10, 11]);
        parked(&mut cache, "app-b", "bbbb", 4);
        parked(&mut cache, "app-a", "aaaa", 4);
        cache.use_prefix("app-a", &keys("aaaa"));

        parked(&mut cache, "app-a", "cccc", 4);

        assert!(cache.longest_prefix("app-b", &keys("bbbb")).is_some());
        assert!(cache.longest_prefix("app-a", &keys("aaaa")).is_none());
        assert!(cache.longest_prefix("app-a", &keys("cccc")).is_some());
    }

    #[test]
    fn release_takes_the_least_recently_used_entry_first_and_its_answer_before_its_prompt() {
        let mut cache = PrefixCache::new(vec![10, 11]);
        let old = parked(&mut cache, "app-a", "old prompt|answer", 11);
        let recent = parked(&mut cache, "app-a", "new prompt|answer", 11);

        let (freed, evictions) = cache.release(1);
        assert_eq!(freed, 6);
        assert_eq!(
            evictions,
            vec![Eviction::Truncate {
                sequence: old.sequence,
                from_position: 11
            }]
        );
        assert!(
            cache
                .longest_prefix("app-a", &keys("old prompt|x"))
                .is_some()
        );

        let (freed, evictions) = cache.release(12);
        assert_eq!(freed, 11 + 6);
        assert_eq!(
            evictions,
            vec![
                Eviction::Drop {
                    sequence: old.sequence
                },
                Eviction::Truncate {
                    sequence: recent.sequence,
                    from_position: 11
                }
            ]
        );
        assert_eq!(cache.held_cells(), 11);

        let (freed, _) = cache.release(1000);
        assert_eq!(freed, 11);
        assert_eq!(cache.release(1), (0, Vec::new()));
    }

    #[test]
    fn forgetting_an_owner_drops_its_entries_only() {
        let mut cache = PrefixCache::new(vec![10, 11]);
        let dropped = parked(&mut cache, "app-a", "first", 5);
        parked(&mut cache, "app-b", "second", 6);

        assert_eq!(
            cache.forget_owner("app-a"),
            vec![Eviction::Drop {
                sequence: dropped.sequence
            }]
        );
        assert!(cache.longest_prefix("app-a", &keys("first")).is_none());
        assert!(cache.longest_prefix("app-b", &keys("second")).is_some());
    }

    #[test]
    fn a_model_without_parking_sequences_caches_nothing() {
        let mut cache: PrefixCache<char> = PrefixCache::new(Vec::new());
        assert_eq!(cache.park("app-a", keys("prompt"), 6), None);
        assert_eq!(cache.held_cells(), 0);
    }
}

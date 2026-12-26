//! Generated traces of completions and chats through two stores that differ
//! in one rule (specs/0172, FIM-56 and FIM-57).

use super::lending_tests::{File, Key, cache, chat, leave, start};
use super::*;

struct Random(u64);

impl Random {
    fn below(&mut self, limit: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % u64::from(limit)) as u32
    }
}

type Shown = Vec<(u64, String, bool, usize, Vec<u64>)>;

fn kept_entries(cache: &PrefixCache<Key>) -> Shown {
    cache
        .entries
        .iter()
        .map(|entry| {
            let held_for = cache
                .holds
                .iter()
                .filter(|(_, held)| *held == entry.handle)
                .map(|(request, _)| request.0)
                .collect();
            let is_chat = entry.kind == EntryKind::Chat;
            (
                entry.handle,
                entry.owner.clone(),
                is_chat,
                entry.keys.len(),
                held_for,
            )
        })
        .collect()
}

/// One trace of completions and chats through two stores. `check` gets both
/// after every step, with what a completion read or a chat did in each.
fn run_together(
    seed: u64,
    stores: &mut [PrefixCache<Key>; 2],
    mut check: impl FnMut(&[PrefixCache<Key>; 2], &Step),
) {
    let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut files: Vec<File> = (0..1 + random.below(4))
        .map(|name| File {
            owner: ["app-a", "app-b"][random.below(2) as usize],
            ..File::new(name, 20 + random.below(90), random.below(25))
        })
        .collect();
    let mut chats: Vec<Vec<Key>> = (0..random.below(4))
        .map(|name| chat(100 + name, 10 + random.below(50)))
        .collect();
    let mut waiting: Vec<u64> = Vec::new();
    for step in 0..100 {
        let kind = random.below(100);
        let done = if kind < 62 || chats.is_empty() {
            let chosen = random.below(files.len() as u32) as usize;
            let prompt = files[chosen].next_prompt();
            let owner = files[chosen].owner;
            let starts = stores.each_mut().map(|store| start(store, owner, &prompt));
            // Both leave the same, or they would not hold the same states.
            let end = if random.below(4) == 0 {
                let started_last = starts[0].max(starts[1]);
                (started_last + random.below(60) as usize).min(prompt.len())
            } else {
                prompt.len()
            };
            for store in stores.iter_mut() {
                leave(store, owner, &prompt[..end]);
            }
            Step::Completion(starts.map(|start| end - start))
        } else if kind < 90 {
            let chosen = random.below(chats.len() as u32) as usize;
            let owner = ["app-a", "app-b", "app-c"][chosen];
            let talk = &mut chats[chosen];
            let started = stores.each_mut().map(|store| {
                store
                    .use_prefix(owner, talk)
                    .map_or(0, |prefix| prefix.positions)
            });
            talk.extend((0..1 + random.below(60)).map(|at| (step, 'n', at)));
            let held_for = (random.below(10) < 3).then_some(RequestId(u64::from(step)));
            let keeping = Keeping {
                held_for,
                ..Keeping::chat()
            };
            let kept = stores.each_mut().map(|store| {
                store.keep(owner, talk.clone(), talk.len() as u64, keeping);
                store.has_stored(owner, EntryKind::Chat, talk)
            });
            let positions = talk.len() as u64;
            if let (Some(request), true) = (held_for, kept[0]) {
                waiting.push(request.0);
            }
            if talk.len() > 380 {
                *talk = chat(1000 + step, 30);
            }
            Step::Chat {
                started,
                kept,
                positions,
            }
        } else {
            waiting.retain(|_| random.below(10) >= 7);
            for store in stores.iter_mut() {
                store.keep_holds_where(|request| waiting.contains(&request.0));
            }
            Step::Done
        };
        for store in stores.iter() {
            assert!(store.held_bytes() <= store.limits.bytes, "seed {seed}");
            assert!(store.entry_count() <= store.limits.entries, "seed {seed}");
        }
        check(stores, &done);
    }
}

#[derive(Debug)]
enum Step {
    Completion([usize; 2]),
    Chat {
        started: [u32; 2],
        kept: [bool; 2],
        positions: u64,
    },
    Done,
}

#[test]
fn the_kept_states_are_those_of_a_store_that_lends_nothing() {
    let (mut steps_with_lent_room, mut read) = (0, [0, 0]);
    for seed in 1..2000 {
        let mut stores = [cache(400), cache(400)];
        stores[0].completion_rules.lends_free_room = false;
        run_together(seed, &mut stores, |[plain, lending], step| {
            assert_eq!(kept_entries(plain), kept_entries(lending), "seed {seed}");
            for claimant in [
                Claimant::Chat,
                Claimant::SuspendedChat,
                Claimant::Completion,
            ] {
                assert_eq!(
                    plain.most_room_for(claimant),
                    lending.most_room_for(claimant)
                );
            }
            assert!(plain.borrowed.is_empty());
            steps_with_lent_room += usize::from(!lending.borrowed.is_empty());
            match step {
                Step::Completion([without, with]) => {
                    assert!(with <= without, "seed {seed}: a completion reads more");
                    read[0] += without;
                    read[1] += with;
                }
                Step::Chat { started, kept, .. } => {
                    assert_eq!(started[0], started[1], "seed {seed}");
                    assert_eq!(kept[0], kept[1], "seed {seed}");
                }
                Step::Done => {}
            }
        });
    }
    assert!(steps_with_lent_room > 50_000, "{steps_with_lent_room}");
    assert!(read[1] * 10 < read[0] * 9, "{read:?}");
}

/// What completions leave differs once a file's own state goes first, so a
/// chat may be kept in one store only, but not while all chats together
/// keep to their three quarters. A state counts beside the held one it
/// extends, as the store counts it.
#[test]
fn chats_within_their_three_quarters_lose_nothing_to_the_new_order() {
    let mut chats_within = 0;
    for seed in 1..2000 {
        let mut stores = [cache(400), cache(400)];
        stores[0].completion_rules.own_file_goes_first = false;
        let mut stored = Tally::default();
        let mut always_within = true;
        run_together(seed, &mut stores, |stores, step| {
            if let Step::Chat {
                started,
                kept,
                positions,
            } = step
            {
                always_within &= stored.bytes + positions <= 300 && stored.entries < 12;
                if always_within {
                    assert_eq!(started[0], started[1], "seed {seed}");
                    assert_eq!(*kept, [true, true], "seed {seed}");
                    chats_within += 1;
                }
            }
            stored = stores[0].tally(|entry| entry.kind == EntryKind::Chat);
        });
    }
    assert!(chats_within > 5_000, "{chats_within}");
}

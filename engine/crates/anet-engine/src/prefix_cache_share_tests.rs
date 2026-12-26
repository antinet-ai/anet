//! Completions and chats in one store, and entries held for waiting
//! requests (specs/0172, FIM-29, FIM-32 and FIM-35).

use super::*;

fn text(name: char) -> Vec<char> {
    std::iter::repeat_n(name, 40).collect()
}

fn cache(bytes: u64, entries: u32) -> PrefixCache<char> {
    PrefixCache::new(bytes, entries, Continuation::AtAnyPosition)
}

fn completion() -> Keeping {
    Keeping {
        kind: EntryKind::Completion,
        ..Keeping::chat()
    }
}

fn held_for(request: u64) -> Keeping {
    Keeping {
        held_for: Some(RequestId(request)),
        ..Keeping::chat()
    }
}

fn suspending(name: char, bytes: u64) -> Suspending<'static, char> {
    Suspending {
        owner: "app-a",
        keys: text(name),
        bytes,
    }
}

fn holds(cache: &PrefixCache<char>, owner: &str, name: char) -> bool {
    cache.longest_prefix(owner, &text(name)).is_some()
}

#[test]
fn a_hundred_completions_leave_a_stored_chat_in_place() {
    let mut cache = cache(1000, 16);
    cache.store("app-a", text('c'), 700).expect("the chat");
    for request in 0..100u32 {
        let name = char::from_u32(0x1000 + request).expect("a character");
        cache
            .keep("app-a", text(name), 100, completion())
            .expect("the completion");
        assert!(holds(&cache, "app-a", name));
    }
    assert!(holds(&cache, "app-a", 'c'));
    assert_eq!(cache.entries.len(), 3);
}

#[test]
fn completions_push_chats_out_only_to_reach_their_share() {
    let mut cache = cache(1000, 16);
    cache.store("app-a", text('1'), 400).expect("a chat");
    cache.store("app-a", text('2'), 400).expect("a chat");
    cache.store("app-a", text('3'), 200).expect("a chat");
    let storing = cache
        .keep("app-b", text('x'), 250, completion())
        .expect("the completion");
    assert_eq!(storing.dropped.len(), 1);
    assert!(!holds(&cache, "app-a", '1'));
    assert_eq!(cache.keep("app-b", text('y'), 251, completion()), None);
    let storing = cache
        .keep("app-b", text('z'), 100, completion())
        .expect("the completion");
    assert!(storing.dropped.is_empty());
    assert_eq!(cache.borrowed.len(), 1, "the completion before it");
    assert!(holds(&cache, "app-a", '2') && holds(&cache, "app-a", '3'));
}

#[test]
fn chats_have_the_whole_store_until_a_completion_is_kept_and_never_push_it_out() {
    let mut cache = cache(1000, 16);
    cache.store("app-a", text('1'), 1000).expect("a chat");
    cache
        .keep("app-a", text('x'), 200, completion())
        .expect("the completion");
    assert_eq!(cache.entry_count(), 1);
    assert_eq!(cache.store("app-a", text('2'), 801), None);
    cache.store("app-a", text('3'), 800).expect("a chat");
    cache.store("app-b", text('4'), 800).expect("a chat");
    assert!(holds(&cache, "app-a", 'x'));
    assert_eq!(cache.hold_pending("app-b", EntryKind::Chat, 801), None);
    assert!(
        holds(&cache, "app-b", '4'),
        "nothing went for room that is not there"
    );
}

#[test]
fn a_model_for_completion_only_gives_them_the_whole_store() {
    let mut cache = cache(1000, 16);
    cache.set_completion_only(true);
    cache
        .keep("app-a", text('x'), 600, completion())
        .expect("the completion");
    cache
        .keep("app-a", text('y'), 400, completion())
        .expect("the completion");
    assert_eq!(cache.entry_count(), 2);
}

#[test]
fn an_owner_keeps_its_last_two_completions() {
    let mut cache = cache(1000, 16);
    cache
        .keep("app-b", text('b'), 10, completion())
        .expect("another owner's");
    for name in ['x', 'y', 'z'] {
        cache
            .keep("app-a", text(name), 10, completion())
            .expect("the completion");
    }
    assert!(!holds(&cache, "app-a", 'x'));
    assert!(holds(&cache, "app-a", 'y') && holds(&cache, "app-a", 'z'));
    assert!(holds(&cache, "app-b", 'b'));
}

#[test]
fn chats_always_have_an_entry_beside_completions() {
    for entries in 1..12 {
        let mut cache = cache(1000, entries);
        for owner in 0..20 {
            cache.keep(&format!("app-{owner}"), text('x'), 10, completion());
        }
        cache.store("app-a", text('c'), 10).expect("the chat");
        assert!(cache.entry_count() <= entries as usize);
    }
}

#[test]
fn what_a_waiting_request_goes_on_from_is_not_pushed_out() {
    let mut cache = cache(1000, 4);
    assert!(cache.can_hold_all(&[suspending('h', 900)]));
    assert!(!cache.can_hold_all(&[suspending('h', 600), suspending('i', 600)]));
    cache
        .keep("app-a", text('h'), 900, held_for(7))
        .expect("the suspended chat");
    assert_eq!(cache.keep("app-a", text('x'), 200, completion()), None);
    assert_eq!(cache.store("app-a", text('c'), 200), None);
    cache
        .keep("app-a", text('y'), 100, completion())
        .expect("the completion");
    assert!(holds(&cache, "app-a", 'h') && holds(&cache, "app-a", 'y'));

    cache.keep_holds_where(|request| request != RequestId(7));
    cache.store("app-a", text('c'), 200).expect("a chat");
    assert!(!holds(&cache, "app-a", 'h'));
}

#[test]
fn a_hold_covers_an_entry_that_was_stored_before_or_replaced_since() {
    let mut cache = cache(1000, 4);
    cache.store("app-a", text('h'), 300).expect("the chat");
    let part: Vec<char> = text('h')[..30].to_vec();
    assert_eq!(cache.keep("app-a", part, 200, held_for(7)), None);
    let mut longer = text('h');
    longer.push('!');
    cache.store("app-a", longer, 400).expect("the longer chat");
    assert_eq!(cache.store("app-a", text('c'), 700), None);
    assert!(holds(&cache, "app-a", 'h'));
    assert_eq!(cache.forget_owner("app-a").len(), 1);
    cache.store("app-a", text('c'), 1000).expect("a chat");
}

/// Two prompts that differ by text typed at the cursor share everything
/// before it.
#[test]
fn a_completion_starts_from_the_one_before_it() {
    let mut cache = cache(1000, 4);
    cache
        .keep(
            "app-a",
            "a function that adds |two|".chars().collect(),
            10,
            completion(),
        )
        .expect("the completion");
    let next: Vec<char> = "a function that adds num|two|".chars().collect();
    assert_eq!(
        cache
            .longest_prefix("app-a", &next)
            .map(|found| found.positions),
        Some(21)
    );
}

/// specs/0172, FIM-29; specs/0176, RDO-11: the save point of a completion
/// that is still read takes only room that is free.
#[test]
fn the_save_point_of_a_completion_pushes_nothing_out() {
    let mut cache = cache(1000, 16);
    cache.store("app-a", text('1'), 400).expect("a chat");
    cache.store("app-a", text('2'), 450).expect("a chat");
    assert_eq!(
        cache.hold_pending("app-a", EntryKind::Completion, 151),
        None,
        "one byte more than is free"
    );
    assert!(holds(&cache, "app-a", '1') && holds(&cache, "app-a", '2'));
    assert_eq!(cache.held_bytes(), 850);
    assert_eq!(
        cache.hold_pending("app-a", EntryKind::Completion, 150),
        Some(Vec::new())
    );
    cache.release_pending(150);

    // A chat's save point makes its room among chats as before.
    let dropped = cache.hold_pending("app-a", EntryKind::Chat, 151);
    assert_eq!(dropped.map(|dropped| dropped.len()), Some(1));
}

/// One larger than the completions' share could never be stored.
#[test]
fn a_save_point_beyond_the_completions_share_is_not_taken() {
    let mut cache = cache(1000, 16);
    assert_eq!(
        cache.hold_pending("app-a", EntryKind::Completion, 251),
        None
    );
    assert_eq!(cache.held_bytes(), 0);
}

/// specs/0172, FIM-55: a chat that waits for a completion pushes stored
/// completions out, after the other chats and its own owner's first.
#[test]
fn a_suspended_chat_pushes_completions_out_only_for_room_it_lacks() {
    let mut cache = cache(1000, 16);
    cache.keep("app-b", text('x'), 100, completion());
    cache.keep("app-a", text('y'), 100, completion());
    cache.store("app-a", text('1'), 300).expect("a chat");
    assert_eq!(cache.store("app-a", text('h'), 801), None);
    assert!(cache.can_hold_all(&[suspending('h', 1000)]));

    cache
        .keep("app-a", text('h'), 800, held_for(7))
        .expect("the suspended chat");
    assert!(!holds(&cache, "app-a", '1'), "the other chat goes first");
    assert!(holds(&cache, "app-b", 'x') && holds(&cache, "app-a", 'y'));

    cache.keep_holds_where(|_| false);
    cache
        .keep("app-a", text('i'), 900, held_for(8))
        .expect("the suspended chat");
    assert!(!holds(&cache, "app-a", 'y'), "its owner's own goes first");
    assert!(holds(&cache, "app-b", 'x'));
    assert_eq!(cache.keep("app-a", text('z'), 101, completion()), None);
}

/// A longer state of the same chat is held in the place of the shorter one.
#[test]
fn a_longer_state_that_is_held_instead_counts_whole() {
    let mut cache = cache(1000, 16);
    cache.store("app-a", text('h'), 600).expect("the chat");
    let beginning = Suspending {
        keys: text('h')[..30].to_vec(),
        ..suspending('h', 450)
    };
    assert!(cache.can_hold_all(&[beginning.clone(), suspending('i', 400)]));
    assert!(!cache.can_hold_all(&[beginning.clone(), suspending('i', 401)]));

    assert_eq!(
        cache.keep("app-a", beginning.keys.clone(), 450, held_for(7)),
        None
    );
    assert!(cache.can_hold_all(&[beginning, suspending('i', 400)]));
}

/// Two conversations with the same beginning serve a third that has read no
/// more than that, and the smaller one may be gone when it is held.
#[test]
fn the_larger_of_two_states_with_the_same_beginning_counts() {
    let mut cache = cache(1000, 16);
    for (tail, bytes) in [('1', 100), ('2', 500)] {
        let keys: Vec<char> = text('h').into_iter().chain(text(tail)).collect();
        cache.store("app-a", keys, bytes).expect("a chat");
    }
    let leaving = |of_the_last| {
        [
            suspending('x', 400),
            suspending('h', 100),
            suspending('y', of_the_last),
        ]
    };
    assert!(!cache.can_hold_all(&leaving(101)));
    assert!(cache.can_hold_all(&leaving(100)));
    for (state, request) in leaving(100).into_iter().zip(1..) {
        cache.keep(state.owner, state.keys, state.bytes, held_for(request));
    }
    assert_eq!(cache.holds.len(), 3);
}

/// A chat whose state was promised a place and did not get one would read
/// everything again (specs/0172, FIM-32 and FIM-55).
#[test]
fn whatever_can_be_held_is_held() {
    let mut random = 0x2545_f491_4f6c_dd1d_u64;
    let mut below = |limit: u64| {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random % limit
    };
    let mut held_together = 0;
    for continuation in [Continuation::AtAnyPosition, Continuation::AtItsEndOnly] {
        for _ in 0..4000 {
            let mut cache = PrefixCache::new(1000, 1 + below(8) as u32, continuation);
            // Few names and lengths, so that states often hold one another
            // or share a beginning.
            let state = |below: &mut dyn FnMut(u64) -> u64| {
                let name = ['a', 'b', 'c'][below(3) as usize];
                let owner = ["app-a", "app-b"][below(2) as usize];
                let length = 20 + 5 * below(5) as usize;
                let bytes = (length as u64) * 10 + below(40);
                let mut keys = text(name)[..length].to_vec();
                if below(2) == 0 {
                    keys.extend(std::iter::repeat_n(['x', 'y'][below(2) as usize], 10));
                }
                (owner, keys, bytes)
            };
            for step in 0..below(10) {
                let (owner, keys, bytes) = state(&mut below);
                match below(4) {
                    0 => cache.keep(owner, keys, bytes / 4, completion()),
                    1 => cache.keep(owner, keys, bytes, held_for(step)),
                    2 => {
                        cache.hold_pending(owner, EntryKind::Chat, below(150));
                        None
                    }
                    _ => cache.store(owner, keys, bytes),
                };
            }
            let leaving: Vec<_> = (0..1 + below(3))
                .map(|_| {
                    let (owner, keys, bytes) = state(&mut below);
                    Suspending { owner, keys, bytes }
                })
                .collect();
            if !cache.can_hold_all(&leaving) {
                continue;
            }
            held_together += usize::from(leaving.len() > 1);
            for (state, request) in leaving.iter().zip(100..) {
                cache.keep(
                    state.owner,
                    state.keys.clone(),
                    state.bytes,
                    held_for(request),
                );
            }
            for (state, request) in leaving.iter().zip(100..) {
                let handle = cache
                    .holds
                    .iter()
                    .find(|(held_for, _)| *held_for == RequestId(request))
                    .map(|(_, handle)| *handle)
                    .expect("the state is held");
                let entry = cache
                    .entries
                    .iter()
                    .find(|entry| entry.handle == handle)
                    .expect("what is held is stored");
                assert!(entry.keys.starts_with(&state.keys), "it goes on from there");
            }
            assert!(cache.held_bytes() <= 1000);
        }
    }
    assert!(held_together > 500, "{held_together} times together");
}

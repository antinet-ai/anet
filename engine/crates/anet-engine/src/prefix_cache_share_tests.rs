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
    assert_eq!(cache.entry_count(), 3);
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
    assert_eq!(storing.dropped.len(), 1, "the completion before it");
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
    assert!(cache.can_hold_all(&[900]));
    assert!(!cache.can_hold_all(&[600, 600]));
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

//! Entries with a rewind position and pending rewind points (specs/0129,
//! RPR-2 to RPR-5).

use super::*;

const OWNER: &str = "app-a";
const PROMPT: &str = "the same long prompt, sent twice.";
const ANSWER: &str = " and its answer";

fn keys(text: &str) -> Vec<char> {
    text.chars().collect()
}

fn rewound_from(rewind_position: u32) -> Keeping {
    Keeping {
        rewind_position: Some(rewind_position),
        ..Keeping::chat()
    }
}

/// A store of a model that continues at an end only, holding the state of
/// `PROMPT` followed by `ANSWER` with a rewind point one position before
/// the prompt's end.
fn store_with_one_answered_prompt() -> (PrefixCache<char>, Storing) {
    let mut cache = PrefixCache::new(1000, 4, Continuation::AtItsEndOnly);
    let rewind_position = PROMPT.len() as u32 - 1;
    let storing = cache
        .keep(
            OWNER,
            keys(&format!("{PROMPT}{ANSWER}")),
            100,
            rewound_from(rewind_position),
        )
        .expect("the state is stored");
    (cache, storing)
}

#[test]
fn the_same_prompt_again_starts_from_the_rewind_position() {
    let (cache, storing) = store_with_one_answered_prompt();

    assert_eq!(
        cache.longest_prefix(OWNER, &keys(PROMPT)),
        Some(StoredPrefix {
            handle: storing.handle,
            positions: PROMPT.len() as u32 - 1,
            entry_positions: (PROMPT.len() + ANSWER.len()) as u32,
        })
    );
    let start = PROMPT.len() as u32 - 1;
    assert_eq!(cache.fork_position(OWNER, &keys(PROMPT), start), None);
}

#[test]
fn a_prompt_that_extends_the_state_starts_from_its_end() {
    let (cache, _) = store_with_one_answered_prompt();
    let continued = format!("{PROMPT}{ANSWER} and a new question");

    assert_eq!(
        cache
            .longest_prefix(OWNER, &keys(&continued))
            .map(|prefix| prefix.positions),
        Some((PROMPT.len() + ANSWER.len()) as u32)
    );
}

#[test]
fn a_prompt_that_is_the_whole_state_starts_from_the_rewind_position() {
    let (cache, _) = store_with_one_answered_prompt();
    let whole = format!("{PROMPT}{ANSWER}");

    assert_eq!(
        cache
            .longest_prefix(OWNER, &keys(&whole))
            .map(|prefix| prefix.positions),
        Some(PROMPT.len() as u32 - 1)
    );
}

#[test]
fn a_prompt_that_parts_before_the_rewind_position_finds_nothing() {
    let (cache, _) = store_with_one_answered_prompt();
    let parted = format!("{} but another ending", &PROMPT[..PROMPT.len() - 2]);
    let ends_at_the_rewind_position = &PROMPT[..PROMPT.len() - 1];

    assert_eq!(cache.longest_prefix(OWNER, &keys(&parted)), None);
    // Nothing would be left to read for the logits.
    assert_eq!(
        cache.longest_prefix(OWNER, &keys(ends_at_the_rewind_position)),
        None
    );
    assert_eq!(cache.longest_prefix("app-b", &keys(PROMPT)), None);
}

#[test]
fn a_rewind_position_at_or_past_the_end_is_not_kept() {
    let mut cache = PrefixCache::new(1000, 4, Continuation::AtItsEndOnly);
    cache
        .keep(OWNER, keys(PROMPT), 100, rewound_from(PROMPT.len() as u32))
        .expect("the state is stored");
    let longer = format!("{PROMPT}!");

    assert_eq!(
        cache
            .longest_prefix(OWNER, &keys(&longer))
            .map(|prefix| prefix.positions),
        Some(PROMPT.len() as u32)
    );
    assert_eq!(
        cache.longest_prefix(OWNER, &keys(PROMPT)),
        None,
        "nothing would be left to read for the logits"
    );
}

#[test]
fn a_model_that_continues_anywhere_ignores_the_rewind_position() {
    let mut cache = PrefixCache::new(1000, 4, Continuation::AtAnyPosition);
    cache
        .keep(
            OWNER,
            keys(&format!("{PROMPT}{ANSWER}")),
            100,
            rewound_from(20),
        )
        .expect("the state is stored");

    assert_eq!(
        cache
            .longest_prefix(OWNER, &keys(PROMPT))
            .map(|prefix| prefix.positions),
        Some(PROMPT.len() as u32)
    );
}

#[test]
fn pending_bytes_are_counted_and_make_room_like_a_stored_state() {
    let mut cache = PrefixCache::new(250, 4, Continuation::AtItsEndOnly);
    let oldest = cache
        .store(OWNER, keys("the first stored prompt"), 100)
        .expect("stored");
    let newest = cache
        .store(OWNER, keys("the second stored prompt"), 100)
        .expect("stored");

    assert_eq!(
        cache.hold_pending(OWNER, EntryKind::Chat, 40),
        Some(Vec::new())
    );
    assert_eq!(cache.held_bytes(), 240);
    assert_eq!(
        cache.hold_pending(OWNER, EntryKind::Chat, 60),
        Some(vec![oldest.handle])
    );
    assert_eq!(cache.held_bytes(), 200);
    assert_eq!(cache.entry_count(), 1);

    // A state is stored within what the pending bytes leave.
    let third = cache
        .store(OWNER, keys("the third stored prompt"), 100)
        .expect("stored");
    assert_eq!(third.dropped, vec![newest.handle]);
    assert_eq!(cache.held_bytes(), 200);

    cache.release_pending(40);
    cache.release_pending(60);
    assert_eq!(cache.held_bytes(), 100);
}

#[test]
fn pending_bytes_that_cannot_fit_are_refused_and_not_counted() {
    let mut cache = PrefixCache::<char>::new(100, 4, Continuation::AtItsEndOnly);
    assert_eq!(cache.hold_pending(OWNER, EntryKind::Chat, 101), None);
    assert_eq!(
        cache.hold_pending(OWNER, EntryKind::Chat, 70),
        Some(Vec::new())
    );
    assert_eq!(cache.hold_pending(OWNER, EntryKind::Chat, 40), None);
    assert_eq!(cache.held_bytes(), 70);

    let mut keeps_nothing = PrefixCache::<char>::new(100, 0, Continuation::AtItsEndOnly);
    assert_eq!(keeps_nothing.hold_pending(OWNER, EntryKind::Chat, 10), None);
    assert_eq!(keeps_nothing.held_bytes(), 0);
}

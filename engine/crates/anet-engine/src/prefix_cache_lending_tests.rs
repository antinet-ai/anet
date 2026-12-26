//! Completions in room that nothing else uses, and the state of a file that
//! goes first (specs/0172, FIM-56 and FIM-57). Every position takes one
//! byte here.

use super::*;

/// The store of a context of 4,096 positions.
const BYTES: u64 = 4092;
const ENTRIES: u32 = 16;
const OWNER: &str = "app-a";

pub(super) type Key = (u32, char, u32);

pub(super) fn cache(bytes: u64) -> PrefixCache<Key> {
    PrefixCache::new(bytes, ENTRIES, Continuation::AtAnyPosition)
}

fn completion() -> Keeping {
    Keeping {
        kind: EntryKind::Completion,
        ..Keeping::chat()
    }
}

/// A file being typed in: one more position before the cursor each time.
#[derive(Clone)]
pub(super) struct File {
    pub(super) name: u32,
    pub(super) owner: &'static str,
    pub(super) before: Vec<Key>,
    pub(super) after: Vec<Key>,
    pub(super) typed: u32,
}

impl File {
    pub(super) fn new(name: u32, before: u32, after: u32) -> Self {
        Self {
            name,
            owner: OWNER,
            before: (0..before).map(|at| (name, 'b', at)).collect(),
            after: (0..after).map(|at| (name, 'a', at)).collect(),
            typed: 0,
        }
    }

    pub(super) fn next_prompt(&mut self) -> Vec<Key> {
        self.typed += 1;
        self.before.push((self.name, 't', self.typed));
        self.before.iter().chain(&self.after).copied().collect()
    }
}

pub(super) fn chat(name: u32, positions: u32) -> Vec<Key> {
    (0..positions).map(|at| (name, 'c', at)).collect()
}

/// Where a completion starts.
pub(super) fn start(cache: &mut PrefixCache<Key>, owner: &str, prompt: &[Key]) -> usize {
    let kept = cache.use_prefix(owner, prompt);
    let kept_positions = kept.map_or(0, |prefix| prefix.positions);
    let served_by = cache
        .longest_borrowed_prefix(owner, prompt, kept_positions)
        .or(kept);
    served_by.map_or(0, |prefix| {
        cache.note_completion_from(prefix.handle);
        (prefix.positions as usize).min(prompt.len() - 1)
    })
}

/// Keeps what a completion leaves, cut to the room there is.
pub(super) fn leave(cache: &mut PrefixCache<Key>, owner: &str, left: &[Key]) {
    let room = cache.most_room_for(EntryKind::Completion) as usize;
    let left = &left[..left.len().min(room)];
    if left.len() >= FEWEST_POSITIONS_WORTH_RESTORING {
        cache.keep(owner, left.to_vec(), left.len() as u64, completion());
    }
    assert!(cache.held_bytes() <= cache.limits.bytes);
    assert!(cache.entry_count() <= cache.limits.entries);
}

/// Answers a completion and returns how much of its prompt it read.
fn complete(cache: &mut PrefixCache<Key>, owner: &str, prompt: &[Key]) -> usize {
    let start = start(cache, owner, prompt);
    leave(cache, owner, prompt);
    prompt.len() - start
}

fn store_chat(cache: &mut PrefixCache<Key>, name: u32, positions: u32) {
    cache
        .store(OWNER, chat(name, positions), u64::from(positions))
        .expect("the chat is kept");
}

/// What each file reads once the turns have settled.
fn read_by_turns(cache: &mut PrefixCache<Key>, files: &mut [File]) -> Vec<usize> {
    let mut read = vec![0; files.len()];
    for _ in 0..6 {
        for (file, read) in files.iter_mut().zip(&mut read) {
            let prompt = file.next_prompt();
            *read = complete(cache, file.owner, &prompt);
        }
    }
    read
}

fn long_and_short() -> [File; 2] {
    [File::new(1, 820, 205), File::new(2, 449, 64)]
}

#[test]
fn a_long_and_a_short_file_by_turns_read_what_follows_the_cursor_where_there_is_room() {
    let after_the_cursor = vec![206, 65];
    let mut empty = cache(BYTES);
    assert_eq!(
        read_by_turns(&mut empty, &mut long_and_short()),
        after_the_cursor
    );

    let mut with_chats = cache(BYTES);
    store_chat(&mut with_chats, 7, 1200);
    store_chat(&mut with_chats, 8, 1100);
    assert_eq!(
        read_by_turns(&mut with_chats, &mut long_and_short()),
        after_the_cursor
    );
    assert!(with_chats.longest_prefix(OWNER, &chat(7, 1200)).is_some());

    let mut full = cache(BYTES);
    store_chat(&mut full, 7, 3069);
    assert_eq!(
        read_by_turns(&mut full, &mut long_and_short()),
        vec![1031, 519]
    );

    let mut without_lending = cache(BYTES);
    without_lending.completion_rules.lends_free_room = false;
    assert_eq!(
        read_by_turns(&mut without_lending, &mut long_and_short()),
        vec![1031, 519]
    );
}

#[test]
fn a_chat_takes_the_lent_room_back_and_the_least_recently_used_goes() {
    let mut cache = cache(BYTES);
    let mut files = [
        File::new(1, 900, 100),
        File::new(2, 900, 100),
        File::new(3, 900, 100),
    ];
    read_by_turns(&mut cache, &mut files);
    assert_eq!(cache.entries.len(), 1);
    let lent: Vec<u32> = cache.borrowed.iter().map(|entry| entry.keys[0].0).collect();
    assert_eq!(lent.len(), 3, "{lent:?}");

    let prompt = files[0].next_prompt();
    let read = complete(&mut cache, OWNER, &prompt);
    assert_eq!(read, 101, "it starts from a borrowed state");
    let before = cache.borrowed.len();
    let storing = cache
        .store(OWNER, chat(9, 2000), 2000)
        .expect("the chat is kept");
    assert_eq!(storing.dropped.len(), before - cache.borrowed.len());
    assert!(cache.held_bytes() <= BYTES);
    assert_eq!(cache.entries.len(), 2, "no kept state went");
    let left: Vec<u32> = cache.borrowed.iter().map(|entry| entry.keys[0].0).collect();
    assert_eq!(left, vec![1], "the state used last stays");

    cache.store(OWNER, chat(10, 1000), 1000).expect("a chat");
    assert!(cache.borrowed.is_empty());
}

#[test]
fn only_completions_of_its_caller_start_from_a_borrowed_state() {
    let mut cache = cache(BYTES);
    let mut files = long_and_short();
    read_by_turns(&mut cache, &mut files);
    let borrowed = cache.borrowed[0].keys.clone();
    let positions = borrowed.len() as u32;
    let found = |owner| {
        cache
            .longest_borrowed_prefix(owner, &borrowed, 0)
            .map(|prefix| prefix.positions)
    };
    assert_eq!(found(OWNER), Some(positions));
    assert_eq!(found("app-b"), None);
    assert_eq!(
        cache.longest_borrowed_prefix(OWNER, &borrowed, positions),
        None,
        "a kept state that holds as much goes first"
    );
    assert!(
        cache
            .longest_prefix(OWNER, &borrowed)
            .is_none_or(|prefix| prefix.positions < positions)
    );
    assert!(!cache.has_stored(OWNER, EntryKind::Completion, &borrowed));
    assert!(
        cache
            .keep(OWNER, borrowed.clone(), borrowed.len() as u64, completion())
            .is_some(),
        "an equal prompt is stored again"
    );
}

#[test]
fn what_a_caller_left_behind_goes_for_others() {
    let mut cache = cache(BYTES);
    let of_someone_else = |mut file: File| {
        file.owner = "app-b";
        file
    };
    read_by_turns(
        &mut cache,
        &mut [
            of_someone_else(File::new(11, 900, 100)),
            of_someone_else(File::new(12, 900, 100)),
            of_someone_else(File::new(13, 900, 100)),
        ],
    );
    assert_eq!(
        read_by_turns(&mut cache, &mut long_and_short()),
        vec![206, 65]
    );
}

#[test]
fn an_owner_that_leaves_takes_its_borrowed_states_along() {
    let mut cache = cache(BYTES);
    read_by_turns(&mut cache, &mut long_and_short());
    let held = cache.entry_count();
    assert!(!cache.borrowed.is_empty());
    assert_eq!(cache.forget_owner(OWNER).len(), held);
    assert_eq!((cache.entry_count(), cache.held_bytes()), (0, 0));

    read_by_turns(&mut cache, &mut long_and_short());
    let borrowed = cache.borrowed[0].handle;
    cache.forget(borrowed);
    assert!(cache.borrowed.iter().all(|entry| entry.handle != borrowed));
}

#[test]
fn a_model_that_continues_at_the_end_only_lends_nothing() {
    let mut cache = PrefixCache::new(BYTES, ENTRIES, Continuation::AtItsEndOnly);
    read_by_turns(&mut cache, &mut long_and_short());
    assert!(cache.borrowed.is_empty());
}

#[test]
fn two_files_by_turns_in_a_full_store_push_out_their_own_state() {
    for sizes in [[(150, 50), (230, 70)], [(150, 205), (230, 205)]] {
        let files = || sizes.map(|(before, after)| File::new(before + after, before, after));
        let after_the_cursor: Vec<usize> =
            sizes.iter().map(|(_, after)| *after as usize + 1).collect();
        let mut full = cache(BYTES);
        store_chat(&mut full, 7, 3069);
        full.completion_rules.lends_free_room = false;
        assert_eq!(read_by_turns(&mut full, &mut files()), after_the_cursor);

        let mut without = cache(BYTES);
        store_chat(&mut without, 7, 3069);
        without.completion_rules.lends_free_room = false;
        without.completion_rules.own_file_goes_first = false;
        assert_ne!(read_by_turns(&mut without, &mut files()), after_the_cursor);
    }
}

#[test]
fn of_two_states_that_share_as_much_the_least_recently_used_goes() {
    let file = chat(1, 100);
    let typed_on = |name| -> Vec<Key> { file.iter().copied().chain(chat(name, 200)).collect() };
    for (used_last, goes) in [(2, 1), (3, 0)] {
        let mut cache = cache(BYTES);
        cache.completion_rules.lends_free_room = false;
        for name in [2, 3] {
            cache
                .keep(OWNER, typed_on(name), 300, completion())
                .expect("the completion");
        }
        assert!(cache.use_prefix(OWNER, &typed_on(used_last)).is_some());
        let storing = cache
            .keep(OWNER, typed_on(4), 500, completion())
            .expect("the completion");
        assert_eq!(storing.dropped, vec![goes]);
    }
}

#[test]
fn files_that_share_a_header_are_two_files() {
    let mut cache = cache(BYTES);
    cache.completion_rules.lends_free_room = false;
    let with_header = |name| -> Vec<Key> {
        let header = (0..20).map(|at| (0, 'h', at));
        header.chain(chat(name, 200)).collect()
    };
    for name in [1, 2] {
        cache
            .keep(OWNER, with_header(name), 220, completion())
            .expect("the completion");
    }
    let storing = cache
        .keep(OWNER, with_header(3), 220, completion())
        .expect("the completion");
    assert_eq!(storing.dropped, vec![0], "the least recently used");

    let mut next = with_header(2)[..150].to_vec();
    next.extend(chat(9, 50));
    let storing = cache
        .keep(OWNER, next, 200, completion())
        .expect("the completion");
    assert_eq!(storing.dropped, vec![1], "the state of the same file");
}

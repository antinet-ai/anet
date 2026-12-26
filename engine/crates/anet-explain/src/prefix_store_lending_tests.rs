//! Completions that stay in room nothing else uses, with the states and the
//! buffers of the engine's own store (specs/0172, FIM-56 and FIM-57).

use super::tests::{
    chat_of, keys_of, read_tokens, StoreBench, ANSWER_END, SEQUENCE, STORE_LIMIT_BYTES,
};
use super::*;
use crate::small_models::{
    model_with_template, window_and_recurrent_model, window_model, SmallKind,
};

const EDITOR: &str = "an editor";
const TEXT: usize = 512;

fn completion_of(owner: &str) -> Stored<'_> {
    Stored {
        owner,
        kind: EntryKind::Completion,
    }
}

/// Leaves `keys` to the store, as a request that ends there does.
fn leave(bench: &mut StoreBench<'_>, stored: Stored<'_>, keys: Vec<PositionKey>) {
    bench.read(&tokens_of(&keys));
    bench
        .store
        .store_leaving(
            Leaving {
                request: RequestId(1),
                stored,
                keys,
                conversation: None,
                prefers_its_save_point: false,
                goes_on: false,
            },
            &mut bench.context,
            SEQUENCE,
        )
        .expect("no room is no error");
    empty(bench);
}

fn tokens_of(keys: &[PositionKey]) -> Vec<i32> {
    keys.iter()
        .map(|key| match key {
            PositionKey::Token(token) => *token,
            PositionKey::Media { .. } => panic!("only text is read here"),
        })
        .collect()
}

fn empty(bench: &mut StoreBench<'_>) {
    bench
        .context
        .remove_from(SEQUENCE, 0)
        .expect("the sequence is emptied");
}

fn start(bench: &mut StoreBench<'_>, stored: Stored<'_>, keys: &[PositionKey]) -> Start {
    let start = bench
        .store
        .restore(
            stored,
            keys,
            keys.len() as u32 - 1,
            &mut bench.context,
            SEQUENCE,
        )
        .expect("the sequence is filled or left empty");
    empty(bench);
    start
}

/// `length` positions of a text of its own for every `name`.
fn text(bench: &StoreBench<'_>, name: usize, length: usize) -> Vec<PositionKey> {
    let all = keys_of(bench, TEXT);
    all[name * 7..name * 7 + 5]
        .iter()
        .chain(&all[..length - 5])
        .cloned()
        .collect()
}

/// Leaves two states of `length` positions, of which the share holds one,
/// to a store with room for more. Returns the text of the borrowed one.
fn one_kept_and_one_borrowed(bench: &mut StoreBench<'_>, length: usize) -> Vec<PositionKey> {
    let [first, second] = [0, 1].map(|name| text(bench, name, length));
    leave(bench, completion_of(EDITOR), first.clone());
    leave(bench, completion_of(EDITOR), second);
    let borrowed = bench.store.index.longest_borrowed_prefix(EDITOR, &first, 0);
    assert_eq!(
        borrowed.map(|prefix| prefix.positions),
        Some(length as u32),
        "the first state is lent its room"
    );
    first
}

#[test]
fn a_completion_starts_from_a_borrowed_state_and_a_chat_does_not() {
    let model = model_with_template(SmallKind::Full, "");
    let state = StoreBench::new(&model, 1 << 20, 4).state_bytes_of(100);
    let mut bench = StoreBench::new(&model, 5 * state, 16);
    let mut borrowed = one_kept_and_one_borrowed(&mut bench, 100);
    borrowed.extend_from_within(20..23);

    assert_eq!(
        start(&mut bench, completion_of(EDITOR), &borrowed).positions,
        100
    );
    assert_eq!(start(&mut bench, chat_of(EDITOR), &borrowed).positions, 0);
    assert_eq!(
        start(&mut bench, completion_of("someone else"), &borrowed).positions,
        0
    );
    // What the order of waiting requests goes by.
    assert_eq!(bench.store.longest_prefix(EDITOR, &borrowed), 0);
}

#[test]
fn a_borrowed_state_that_cannot_be_put_back_costs_what_it_costs_without_it() {
    let model = model_with_template(SmallKind::Full, "");
    let state = StoreBench::new(&model, 1 << 20, 4).state_bytes_of(100);
    for a_kept_state_serves in [true, false] {
        let mut bench = StoreBench::new(&model, 5 * state, 16);
        let mut keys = one_kept_and_one_borrowed(&mut bench, 100);
        if a_kept_state_serves {
            leave(&mut bench, chat_of(EDITOR), keys[..60].to_vec());
        }
        let borrowed = bench
            .store
            .index
            .longest_borrowed_prefix(EDITOR, &keys, 0)
            .expect("the borrowed state")
            .handle;
        bench
            .store
            .spoil_states_where(&window_model(), |handle| handle == borrowed);
        keys.extend_from_within(20..23);

        let started = start(&mut bench, completion_of(EDITOR), &keys);
        let without_it = if a_kept_state_serves {
            Start {
                positions: 60,
                restore_failed: false,
            }
        } else {
            Start::AFTER_A_FAILED_RESTORE
        };
        assert_eq!(started, without_it);
        assert!(!bench.store.states.contains_key(&borrowed), "it is gone");
        assert_eq!(bench.store.charged_bytes(), bench.store.held_bytes());
    }
}

#[test]
fn a_borrowed_state_goes_with_its_caller_and_is_wiped() {
    let model = model_with_template(SmallKind::Full, "");
    let state = StoreBench::new(&model, 1 << 20, 4).state_bytes_of(100);
    let mut bench = StoreBench::new(&model, 5 * state, 16);
    one_kept_and_one_borrowed(&mut bench, 100);
    bench.store.forget_owner(EDITOR);
    assert_eq!(bench.store.entry_count(), 0);
    assert_eq!(bench.store.held_bytes(), 0);
    assert_eq!(bench.store.spare_buffers.len(), 2);
    assert!(bench.store.spare_buffers.iter().all(SeqState::is_wiped));
}

/// HPS-7: a buffer that was wiped and is filled again is wiped again.
#[test]
fn a_buffer_is_wiped_after_each_capture() {
    let model = model_with_template(SmallKind::Full, "");
    let mut bench = StoreBench::new(&model, 1 << 20, 4);
    let tokens = tokens_of(&text(&bench, 0, 60));
    bench.read(&tokens);
    let mut state = SeqState::empty();
    for _ in 0..2 {
        bench
            .context
            .save_sequence_into(SEQUENCE, &mut state)
            .expect("the state is copied");
        assert!(!state.is_wiped());
        state.wipe();
        assert!(state.is_wiped());
    }
}

#[test]
fn a_model_that_continues_at_the_end_only_borrows_nothing() {
    for model in [window_model(), window_and_recurrent_model()] {
        let state = StoreBench::new(&model, STORE_LIMIT_BYTES, 4).state_bytes_of(ANSWER_END);
        let mut bench = StoreBench::new(&model, 8 * state, 16);
        for name in 0..6 {
            let keys = text(&bench, name, ANSWER_END);
            leave(&mut bench, completion_of(EDITOR), keys);
            for earlier in 0..name {
                let keys = text(&bench, earlier, ANSWER_END);
                assert_eq!(
                    bench.store.index.longest_borrowed_prefix(EDITOR, &keys, 0),
                    None
                );
            }
        }
        assert!(bench.store.entry_count() <= 2);
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit as u64) as usize
    }
}

/// Two stores that get the same requests. The first gives lent room back at
/// once, as a store would that lends nothing.
struct SideBySide<'model> {
    stores: [StoreBench<'model>; 2],
    left: Vec<Vec<PositionKey>>,
    limit: u64,
}

impl SideBySide<'_> {
    fn leave(&mut self, stored: Stored<'_>, keys: [Vec<PositionKey>; 2]) {
        for (bench, keys) in self.stores.iter_mut().zip(keys) {
            self.left.push(keys.clone());
            leave(bench, stored, keys);
            bench.assert_within_limit(self.limit, "a request left its sequence");
            assert_eq!(bench.store.charged_bytes(), bench.store.held_bytes());
        }
        let without = &mut self.stores[0].store;
        for keys in &self.left {
            while let Some(borrowed) = without.index.longest_borrowed_prefix(EDITOR, keys, 0) {
                without.index.forget(borrowed.handle);
                without.release(borrowed.handle);
            }
        }
        without.free_spares_beyond_the_limit();
    }

    fn start(&mut self, stored: Stored<'_>, keys: &[PositionKey]) -> [usize; 2] {
        self.stores
            .each_mut()
            .map(|bench| start(bench, stored, keys).positions as usize)
    }
}

#[test]
fn chats_within_their_three_quarters_are_kept_whether_room_is_lent_or_not() {
    const PERSON: &str = "a person";
    let model = model_with_template(SmallKind::Full, "");
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let (mut chats_within, mut kept_in_one_only, mut read) = (0, [0, 0], [0, 0]);
    for _ in 0..60 {
        let limit = StoreBench::new(&model, 1 << 20, 4).state_bytes_of(400);
        let mut both = SideBySide {
            stores: [(); 2].map(|()| StoreBench::new(&model, limit, 16)),
            left: Vec::new(),
            limit,
        };
        let after_the_cursor = keys_of(&both.stores[0], TEXT)[300..312].to_vec();
        let mut lengths = [0, 1, 2, 3].map(|_| 40 + random.below(60));
        let mut chats: Vec<(usize, usize)> = Vec::new();
        for _ in 0..30 {
            if random.below(3) > 0 {
                // Two completions at once. Each may be given up after some
                // positions, so the two stores may be left different states.
                let running = [(); 2].map(|()| {
                    let name = random.below(lengths.len());
                    lengths[name] += 1;
                    let mut keys = text(&both.stores[0], name, lengths[name]);
                    keys.extend_from_slice(&after_the_cursor);
                    let starts = both.start(completion_of(EDITOR), &keys);
                    let given_up = (random.below(4) == 0).then(|| 1 + random.below(40));
                    let ends = starts.map(|start| {
                        given_up.map_or(keys.len(), |after| (start + after).min(keys.len()))
                    });
                    for (read, (start, end)) in read.iter_mut().zip(starts.into_iter().zip(ends)) {
                        *read += end - start;
                    }
                    ends.map(|end| keys[..end].to_vec())
                });
                for keys in running {
                    both.leave(completion_of(EDITOR), keys);
                }
                continue;
            }
            let name = 10 + chats.len();
            let length = 30 + random.below(60);
            let keys = text(&both.stores[0], name, length);
            both.leave(chat_of(PERSON), [keys.clone(), keys]);
            chats.push((name, length));
            // A reused buffer may be charged a quarter more.
            let together: usize = chats.iter().map(|(_, length)| length * 5 / 4).sum();
            for (name, length) in &chats {
                let keys = text(&both.stores[0], *name, *length);
                let kept = both
                    .stores
                    .each_ref()
                    .map(|bench| bench.store.longest_prefix(PERSON, &keys) as usize == *length);
                if together <= 300 && chats.len() <= 12 {
                    assert_eq!(kept, [true, true]);
                    chats_within += 1;
                }
                kept_in_one_only[0] += usize::from(kept == [true, false]);
                kept_in_one_only[1] += usize::from(kept == [false, true]);
            }
        }
    }
    println!(
        "chats seen within three quarters: {chats_within}; beyond, kept without lending only: {}, \
         with it only: {}; positions completions read: {} without, {} with",
        kept_in_one_only[0], kept_in_one_only[1], read[0], read[1]
    );
    assert!(chats_within > 100, "{chats_within}");
    assert!(read[1] < read[0], "{read:?}");
}

/// Run in a release build on a machine with nothing else running:
/// `ANET_TEST_MODEL=<gguf> cargo test --release ... -- --ignored --nocapture`.
#[test]
#[ignore = "a timing, which needs a real model and a quiet machine"]
fn what_giving_lent_room_back_takes() {
    const POSITIONS: usize = 100;
    const TIMES: usize = 20;
    let model = crate::test_utils::load_test_model();
    let state = StoreBench::new(&model, STORE_LIMIT_BYTES, 4).state_bytes_of(POSITIONS);
    let median = |mut times: Vec<f64>| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    };
    let milliseconds = |started: std::time::Instant| started.elapsed().as_secs_f64() * 1000.0;

    let mut bench = StoreBench::new(&model, 8 * state, 16);
    let keys = text(&bench, 0, POSITIONS);
    leave(&mut bench, chat_of("a person"), keys);
    read_tokens(&mut bench, 0, POSITIONS);
    let mut buffer = SeqState::empty();
    let (mut saving, mut wiping) = (Vec::new(), Vec::new());
    for _ in 0..TIMES {
        let started = std::time::Instant::now();
        bench
            .context
            .save_sequence_into(SEQUENCE, &mut buffer)
            .expect("a state");
        saving.push(milliseconds(started));
        // What a state costs that goes and whose buffer is freed.
        let mut gone = buffer.clone();
        let started = std::time::Instant::now();
        gone.wipe();
        drop(gone);
        wiping.push(milliseconds(started));
    }
    empty(&mut bench);
    let (saving, wiping) = (median(saving), median(wiping));
    println!("a state of {state} bytes: saved in {saving:.2} ms, wiped in {wiping:.2} ms");

    // One chat that takes six states' room, in a store full of completions
    // that were lent it and in one full of chats.
    for filled_with in [EntryKind::Completion, EntryKind::Chat] {
        let mut times = Vec::new();
        for _ in 0..TIMES {
            bench.store = PrefixStore::new(&model, 8 * state, 16).expect("the store");
            for name in 0..8 {
                let keys = text(&bench, name, POSITIONS);
                leave(
                    &mut bench,
                    Stored {
                        owner: EDITOR,
                        kind: filled_with,
                    },
                    keys,
                );
            }
            let keys = text(&bench, 9, 5 * POSITIONS);
            bench.read(&tokens_of(&keys));
            let started = std::time::Instant::now();
            bench
                .store
                .store(chat_of("a person"), keys, &bench.context, SEQUENCE)
                .expect("the chat is stored");
            times.push(milliseconds(started));
            empty(&mut bench);
        }
        println!(
            "a chat of {} positions kept in a store full of {filled_with:?} states: {:.2} ms",
            5 * POSITIONS,
            median(times)
        );
    }
    assert!(wiping <= saving, "wiping takes longer than saving");
}

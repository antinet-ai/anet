//! The prefix store's memory on the test model (specs/0128, PSA-1 to
//! PSA-6): what it holds and keeps spare, counted as allocated, stays
//! within its byte limit. The rewind points of a recurrent model are
//! counted the same way (specs/0129, RPR-4 and RPR-5).

use super::*;
use crate::engine_request::PositionKey;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::test_utils;
use std::num::NonZeroU32;

pub(super) const SEQUENCE: u32 = 0;
const CONTEXT_CELLS: u32 = 512;
pub(super) const STORE_LIMIT_BYTES: u64 = 96 << 20;
const STORED_PREFIXES: u32 = 4;

/// One long prompt and then shorter ones, so that the long state's buffer
/// is left spare while short states are stored.
const SHRINKING_TOKEN_COUNTS: [usize; 8] = [400, 100, 110, 120, 130, 140, 150, 160];
/// Prompts that only grow, so no spare fits the next state and every
/// state is saved into a new buffer while spares are kept.
const GROWING_TOKEN_COUNTS: [usize; 8] = [60, 80, 100, 120, 140, 160, 180, 200];

pub(super) fn chat_of(owner: &str) -> Stored<'_> {
    Stored {
        owner,
        kind: EntryKind::Chat,
    }
}

impl PrefixStore {
    /// Puts the state of a model of another shape in the place of every
    /// stored one, which the runtime refuses to restore.
    pub(crate) fn spoil_every_state(&mut self) {
        self.spoil_states_where(&crate::small_models::model_with_tokens(&[]), |_| true);
    }

    pub(super) fn spoil_states_where(
        &mut self,
        model_of_another_shape: &Model,
        is_spoiled: impl Fn(u64) -> bool,
    ) {
        let mut bench = StoreBench::new(model_of_another_shape, STORE_LIMIT_BYTES, STORED_PREFIXES);
        read_tokens(&mut bench, 0, 40);
        let of_another_shape = bench.context.save_sequence(SEQUENCE).expect("a state");
        for (handle, stored) in &mut self.states {
            if is_spoiled(*handle) {
                stored.state = of_another_shape.clone();
            }
        }
    }
}

pub(super) struct StoreBench<'model> {
    pub(super) context: SharedStepContext<'model>,
    pub(super) store: PrefixStore,
    prompt_tokens: Vec<i32>,
}

impl<'model> StoreBench<'model> {
    pub(super) fn new(model: &'model Model, byte_limit: u64, entry_limit: u32) -> Self {
        let context =
            SharedStepContext::new(model, CONTEXT_CELLS, NonZeroU32::MIN).expect("a context");
        let rules = "Pump one feeds the north line and pump two feeds the south line. \
            Pump three is the spare and pump four runs only at night. ";
        let prompt_tokens = context
            .tokens_of_text(&rules.repeat(40))
            .expect("the text is tokenized");
        assert!(prompt_tokens.len() >= CONTEXT_CELLS as usize);
        let store = PrefixStore::new(model, byte_limit, entry_limit).expect("the store");
        Self {
            context,
            store,
            prompt_tokens,
        }
    }

    /// Reads the first `token_count` prompt tokens into the empty
    /// sequence and stores them for `owner`.
    pub(super) fn store_prompt(&mut self, owner: &str, token_count: usize) {
        let tokens = &self.prompt_tokens[..token_count];
        self.context
            .run_step(&[StepEntry {
                sequence: SEQUENCE,
                first_position: 0,
                tokens,
                logits: LogitsWanted::None,
            }])
            .expect("the tokens are read");
        let keys = tokens.iter().copied().map(PositionKey::Token).collect();
        self.store
            .store(chat_of(owner), keys, &self.context, SEQUENCE)
            .expect("the state is stored");
        self.context
            .remove_from(SEQUENCE, 0)
            .expect("the sequence is emptied");
    }

    pub(super) fn state_bytes_of(&mut self, token_count: usize) -> u64 {
        let tokens = &self.prompt_tokens[..token_count];
        self.context
            .run_step(&[StepEntry {
                sequence: SEQUENCE,
                first_position: 0,
                tokens,
                logits: LogitsWanted::None,
            }])
            .expect("the tokens are read");
        let bytes = self.context.sequence_state_bytes(SEQUENCE).expect("a size");
        self.context
            .remove_from(SEQUENCE, 0)
            .expect("the sequence is emptied");
        bytes
    }

    /// Reads `tokens` into the empty sequence.
    pub(super) fn read(&mut self, tokens: &[i32]) {
        self.context
            .run_step(&[StepEntry {
                sequence: SEQUENCE,
                first_position: 0,
                tokens,
                logits: LogitsWanted::None,
            }])
            .expect("the tokens are read");
    }

    pub(super) fn assert_within_limit(&self, byte_limit: u64, after: &str) {
        let held = self.store.held_bytes();
        let spare = self.store.spare_bytes();
        assert!(
            held + spare <= byte_limit,
            "after {after} the store holds {held} bytes and keeps {spare} spare, \
             {} over its limit of {byte_limit}",
            (held + spare).saturating_sub(byte_limit)
        );
    }
}

fn store_in_turn(token_counts: &[usize]) {
    let model = test_utils::load_test_model();
    let mut bench = StoreBench::new(&model, STORE_LIMIT_BYTES, STORED_PREFIXES);
    for (index, &token_count) in token_counts.iter().enumerate() {
        bench.store_prompt(&format!("owner {index}"), token_count);
        bench.assert_within_limit(
            STORE_LIMIT_BYTES,
            &format!("storing {token_count} tokens (store {index})"),
        );
    }
    for index in 0..token_counts.len() {
        bench.store.forget_owner(&format!("owner {index}"));
    }
    assert_eq!(bench.store.entry_count(), 0);
    bench.assert_within_limit(STORE_LIMIT_BYTES, "forgetting every owner");
}

/// PSA-2 and PSA-3: a spare left by a long state is not charged as the
/// short state saved into it.
#[test]
fn a_large_spare_is_not_charged_as_a_small_state() {
    store_in_turn(&SHRINKING_TOKEN_COUNTS);
}

/// PSA-2 and PSA-4: spares kept while there was room are freed before held
/// states grow into new buffers.
#[test]
fn spares_are_freed_when_held_states_grow() {
    store_in_turn(&GROWING_TOKEN_COUNTS);
}

/// PSA-1: what the store's index is charged is what its buffers hold.
#[test]
fn held_states_are_charged_at_their_capacity() {
    let model = test_utils::load_test_model();
    let mut bench = StoreBench::new(&model, STORE_LIMIT_BYTES, STORED_PREFIXES);
    for (index, &token_count) in SHRINKING_TOKEN_COUNTS.iter().enumerate() {
        bench.store_prompt(&format!("owner {index}"), token_count);
        assert_eq!(
            bench.store.charged_bytes(),
            bench.store.held_bytes(),
            "after storing {token_count} tokens (store {index})"
        );
    }
}

/// PSA-3: a spare more than a quarter larger than the state stays spare;
/// one within a quarter holds it.
#[test]
fn only_a_spare_within_a_quarter_of_the_state_is_reused() {
    let model = test_utils::load_test_model();
    let mut bench = StoreBench::new(&model, STORE_LIMIT_BYTES, 1);
    let long_bytes = bench.state_bytes_of(200);
    let short_bytes = bench.state_bytes_of(100);
    let near_bytes = bench.state_bytes_of(180);
    assert!(long_bytes > short_bytes + short_bytes / 4);
    assert!(long_bytes <= near_bytes + near_bytes / 4);

    bench.store_prompt("long", 200);
    bench.store_prompt("short", 100);
    assert_eq!(bench.store.held_bytes(), short_bytes);
    assert_eq!(bench.store.spare_bytes(), long_bytes);

    bench.store_prompt("near", 180);
    assert_eq!(
        bench.store.held_bytes(),
        long_bytes,
        "the 180-token state is held in the 200-token state's buffer"
    );
    assert_eq!(bench.store.spare_bytes(), short_bytes);
}

/// PSA-5: a spare taken for a state the index does not keep goes back.
#[test]
fn a_refused_state_returns_its_buffer_to_the_spares() {
    let model = test_utils::load_test_model();
    let mut bench = StoreBench::new(&model, STORE_LIMIT_BYTES, 1);
    let first_bytes = bench.state_bytes_of(110);
    let second_bytes = bench.state_bytes_of(100);
    assert!(first_bytes <= second_bytes + second_bytes / 4);

    bench.store_prompt("first", 110);
    bench.store_prompt("second", 100);
    assert_eq!(bench.store.spare_bytes(), first_bytes);
    let held_before = bench.store.held_bytes();

    // The same owner and prompt again: the index already has it.
    bench.store_prompt("second", 100);
    assert_eq!(bench.store.entry_count(), 1);
    assert_eq!(bench.store.held_bytes(), held_before);
    assert_eq!(bench.store.spare_bytes(), first_bytes);
}

/// As `store_prompt`, the way a request does it on a model that keeps
/// save points: the point is taken one position before the prompt's end
/// and kept with the state.
fn store_prompt_with_its_rewind_point(bench: &mut StoreBench<'_>, index: u64, token_count: usize) {
    let request = RequestId(index);
    let owner = format!("owner {index}");
    let tokens = bench.prompt_tokens[..token_count].to_vec();
    let rewind_position = token_count - 1;
    let read = |context: &mut SharedStepContext<'_>, first_position: usize, tokens: &[i32]| {
        context
            .run_step(&[StepEntry {
                sequence: SEQUENCE,
                first_position: first_position as u32,
                tokens,
                logits: LogitsWanted::None,
            }])
            .expect("the tokens are read");
    };
    read(&mut bench.context, 0, &tokens[..rewind_position]);
    bench
        .store
        .save_rewind_point(
            request,
            chat_of(&owner),
            rewind_position as u32,
            &bench.context,
            SEQUENCE,
        )
        .expect("the rewind point is saved");
    read(
        &mut bench.context,
        rewind_position,
        &tokens[rewind_position..],
    );
    let keys = tokens.iter().copied().map(PositionKey::Token).collect();
    bench
        .store
        .store_leaving(
            Leaving {
                request,
                stored: chat_of(&owner),
                keys,
                conversation: None,
                prefers_its_save_point: false,
                goes_on: false,
            },
            &mut bench.context,
            SEQUENCE,
        )
        .expect("the state is stored");
    bench
        .context
        .remove_from(SEQUENCE, 0)
        .expect("the sequence is emptied");
}

/// RPR-4: rewind points are charged at what their buffers hold, pending
/// or stored, and the store stays within its limit with them.
#[test]
fn rewind_points_are_counted_within_the_limit() {
    let model = test_utils::load_test_recurrent_model();
    rewind_points_stay_within(&model, STORE_LIMIT_BYTES);
}

/// The same on a model with window layers, in a store with room for fewer
/// states than entries (specs/0176, RDO-11).
#[test]
fn rewind_points_of_a_window_model_are_counted_within_the_limit() {
    let model = crate::small_models::window_model();
    let longest = StoreBench::new(&model, STORE_LIMIT_BYTES, 1).state_bytes_of(400);
    rewind_points_stay_within(&model, longest * 2);
}

fn rewind_points_stay_within(model: &Model, limit: u64) {
    let mut bench = StoreBench::new(model, limit, STORED_PREFIXES);
    assert_eq!(bench.store.save_point_for(Some(99)), Some(99));
    let token_counts = SHRINKING_TOKEN_COUNTS
        .iter()
        .chain(&GROWING_TOKEN_COUNTS)
        .copied();
    for (index, token_count) in token_counts.enumerate() {
        store_prompt_with_its_rewind_point(&mut bench, index as u64, token_count);
        assert_eq!(
            bench.store.charged_bytes(),
            bench.store.held_bytes(),
            "after storing {token_count} tokens (store {index})"
        );
        bench.assert_within_limit(
            limit,
            &format!("storing {token_count} tokens (store {index})"),
        );
        assert_eq!(bench.store.rewind_points.len(), bench.store.entry_count());
    }
    assert!(bench.store.entry_count() > 1);
}

/// RPR-5: the rewind point of a request whose state is not stored leaves
/// the count, and one stored leaves with its state.
#[test]
fn a_rewind_point_leaves_with_its_request_or_its_state() {
    let model = test_utils::load_test_recurrent_model();
    let mut bench = StoreBench::new(&model, STORE_LIMIT_BYTES, 1);
    let cancelled = RequestId(7);
    let tokens = bench.prompt_tokens[..120].to_vec();
    bench
        .context
        .run_step(&[StepEntry {
            sequence: SEQUENCE,
            first_position: 0,
            tokens: &tokens,
            logits: LogitsWanted::None,
        }])
        .expect("the tokens are read");
    bench
        .store
        .save_rewind_point(cancelled, chat_of("owner"), 120, &bench.context, SEQUENCE)
        .expect("the rewind point is saved");
    let pending_bytes = bench.store.held_bytes();
    assert!(pending_bytes > 0, "the model has nothing a cut cannot keep");
    assert_eq!(bench.store.charged_bytes(), pending_bytes);

    bench.store.drop_pending_rewind_point(cancelled);
    assert_eq!(bench.store.held_bytes(), 0);
    assert_eq!(bench.store.charged_bytes(), 0);
    bench
        .context
        .remove_from(SEQUENCE, 0)
        .expect("the sequence is emptied");

    // One entry at most: the second state pushes the first out, and the
    // first's rewind point goes with it.
    store_prompt_with_its_rewind_point(&mut bench, 0, 100);
    store_prompt_with_its_rewind_point(&mut bench, 1, 140);
    assert_eq!(bench.store.entry_count(), 1);
    assert_eq!(bench.store.rewind_points.len(), 1);
    assert_eq!(bench.store.charged_bytes(), bench.store.held_bytes());

    bench.store.forget_owner("owner 1");
    assert_eq!(bench.store.held_bytes(), 0);
    assert_eq!(bench.store.charged_bytes(), 0);
}

/// specs/0176, RDO-2: a model that continues a state at its end only takes
/// save points, and one that continues it anywhere takes none.
#[test]
fn only_models_that_continue_a_state_at_its_end_take_save_points() {
    let store_of =
        |model: &Model| PrefixStore::new(model, STORE_LIMIT_BYTES, 1).expect("the store");
    assert_eq!(
        store_of(&crate::small_models::model_with_tokens(&[])).save_point_for(Some(99)),
        None
    );
    for model in [
        crate::small_models::window_model(),
        crate::small_models::window_and_recurrent_model(),
        crate::small_models::window_and_expert_model(),
    ] {
        assert_eq!(store_of(&model).save_point_for(Some(99)), Some(99));
        assert_eq!(store_of(&model).save_point_for(None), None);
    }
}

pub(super) fn read_tokens(bench: &mut StoreBench<'_>, first_position: usize, end: usize) {
    bench
        .context
        .run_step(&[StepEntry {
            sequence: SEQUENCE,
            first_position: first_position as u32,
            tokens: &bench.prompt_tokens[first_position..end],
            logits: LogitsWanted::None,
        }])
        .expect("the tokens are read");
}

pub(super) fn keys_of(bench: &StoreBench<'_>, end: usize) -> Vec<PositionKey> {
    bench.prompt_tokens[..end]
        .iter()
        .copied()
        .map(PositionKey::Token)
        .collect()
}

pub(super) const MESSAGE_END: usize = 140;
pub(super) const ANSWER_END: usize = 200;

/// Reads a prompt with its save point at [`MESSAGE_END`] and an answer up
/// to [`ANSWER_END`], leaves both to the store, and returns where the same
/// tokens then start.
fn start_after_leaving(
    bench: &mut StoreBench<'_>,
    prefers_its_save_point: bool,
) -> (u32, Option<u32>) {
    let request = RequestId(1);
    read_tokens(bench, 0, MESSAGE_END);
    bench
        .store
        .save_rewind_point(
            request,
            chat_of("owner"),
            MESSAGE_END as u32,
            &bench.context,
            SEQUENCE,
        )
        .expect("the save point is taken");
    read_tokens(bench, MESSAGE_END, ANSWER_END);
    let keys = keys_of(bench, ANSWER_END);
    bench
        .store
        .store_leaving(
            Leaving {
                request,
                stored: chat_of("owner"),
                keys,
                conversation: None,
                prefers_its_save_point,
                goes_on: false,
            },
            &mut bench.context,
            SEQUENCE,
        )
        .expect("the state is stored");
    bench
        .context
        .remove_from(SEQUENCE, 0)
        .expect("the sequence is emptied");
    assert_eq!(bench.store.charged_bytes(), bench.store.held_bytes());
    let answer_came_back = bench
        .store
        .longest_prefix("owner", &keys_of(bench, ANSWER_END + 10));
    let mut changed = keys_of(bench, ANSWER_END + 10);
    changed[MESSAGE_END + 5] = PositionKey::Token(-1);
    let answer_changed = bench.store.longest_prefix("owner", &changed);
    (
        answer_came_back,
        (answer_changed > 0).then_some(answer_changed),
    )
}

/// specs/0176, RDO-4: with room for both, the state's end and its save
/// point are starts; with room for one of them, the conversation decides
/// which it is.
#[test]
fn a_store_without_room_for_both_keeps_the_state_or_cuts_it() {
    for model in [
        crate::small_models::window_model(),
        crate::small_models::window_and_recurrent_model(),
    ] {
        let mut bench = StoreBench::new(&model, STORE_LIMIT_BYTES, 4);
        read_tokens(&mut bench, 0, MESSAGE_END);
        let cut_state = bench.context.sequence_state_bytes(SEQUENCE).expect("size");
        let save_point = bench.context.rewind_point_bytes(SEQUENCE).expect("size");
        read_tokens(&mut bench, MESSAGE_END, ANSWER_END);
        let state = bench.context.sequence_state_bytes(SEQUENCE).expect("size");
        assert!(save_point > 0 && cut_state < state);
        drop(bench);

        let message_end = MESSAGE_END as u32;
        let answer_end = ANSWER_END as u32;
        let with_limit = |limit: u64, prefers_its_save_point: bool| {
            let mut bench = StoreBench::new(&model, limit, 4);
            start_after_leaving(&mut bench, prefers_its_save_point)
        };
        let both = state + save_point;
        for prefers in [false, true] {
            assert_eq!(
                with_limit(both, prefers),
                (answer_end, Some(message_end)),
                "both are kept"
            );
        }
        assert_eq!(with_limit(both - 1, false), (answer_end, None));
        assert_eq!(with_limit(both - 1, true), (message_end, Some(message_end)));
        assert_eq!(
            with_limit(state - 1, false),
            (message_end, Some(message_end)),
            "the whole state fits no longer"
        );
    }
}

/// specs/0176, RDO-3: where a state cannot be put back, the sequence is
/// left empty and the caller is told.
#[test]
fn a_state_that_cannot_be_restored_leaves_an_empty_sequence() {
    let model = crate::small_models::window_model();
    let mut bench = StoreBench::new(&model, STORE_LIMIT_BYTES, 4);
    bench.store_prompt("owner", MESSAGE_END);
    bench.store.spoil_every_state();

    let keys = keys_of(&bench, ANSWER_END);
    let start = bench
        .store
        .restore(
            chat_of("owner"),
            &keys,
            ANSWER_END as u32 - 1,
            &mut bench.context,
            SEQUENCE,
        )
        .expect("the prompt can be read anew");

    assert_eq!(start.positions, 0);
    assert!(start.restore_failed);
    read_tokens(&mut bench, 0, ANSWER_END);
}

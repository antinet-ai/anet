//! What the prefix store keeps of a leaving request beside what may not be
//! pushed out, and save points it hands on (specs/0176, RDO-4 and RDO-12).

use super::tests::{
    chat_of, keys_of, read_tokens, StoreBench, ANSWER_END, MESSAGE_END, SEQUENCE, STORE_LIMIT_BYTES,
};
use super::*;
use crate::small_models::{window_and_recurrent_model, window_model};

const LEAVING: RequestId = RequestId(1);
const RUNNING: RequestId = RequestId(2);

struct Sizes {
    state: u64,
    save_point: u64,
}

fn sizes_of(model: &Model) -> Sizes {
    let mut bench = StoreBench::new(model, STORE_LIMIT_BYTES, 4);
    read_tokens(&mut bench, 0, MESSAGE_END);
    let save_point = bench.context.rewind_point_bytes(SEQUENCE).expect("a size");
    read_tokens(&mut bench, MESSAGE_END, ANSWER_END);
    let state = bench
        .context
        .sequence_state_bytes(SEQUENCE)
        .expect("a size");
    Sizes { state, save_point }
}

/// Reads up to [`MESSAGE_END`] and takes a save point there for `request`.
fn read_to_a_save_point(bench: &mut StoreBench<'_>, request: RequestId) {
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
}

fn leave(bench: &mut StoreBench<'_>) {
    read_tokens(bench, MESSAGE_END, ANSWER_END);
    let keys = keys_of(bench, ANSWER_END);
    bench
        .store
        .store_leaving(
            Leaving {
                request: LEAVING,
                stored: chat_of("owner"),
                keys,
                conversation: None,
                prefers_its_save_point: false,
                goes_on: false,
            },
            &mut bench.context,
            SEQUENCE,
        )
        .expect("the state is stored");
    empty(bench);
    assert_eq!(bench.store.charged_bytes(), bench.store.held_bytes());
}

fn empty(bench: &mut StoreBench<'_>) {
    bench
        .context
        .remove_from(SEQUENCE, 0)
        .expect("the sequence is emptied");
}

/// The save point of a request that still runs cannot be pushed out, so
/// the room is less than the store's limit, and one of the two is kept.
#[test]
fn beside_a_save_point_that_must_stay_one_of_the_two_is_kept() {
    for model in [window_model(), window_and_recurrent_model()] {
        let Sizes { state, save_point } = sizes_of(&model);
        for (limit, start) in [
            (state + 2 * save_point, ANSWER_END),
            (state + 2 * save_point - 1, ANSWER_END),
            (state + save_point, ANSWER_END),
            (state + save_point - 1, MESSAGE_END),
        ] {
            let mut bench = StoreBench::new(&model, limit, 4);
            read_to_a_save_point(&mut bench, RUNNING);
            empty(&mut bench);
            read_to_a_save_point(&mut bench, LEAVING);
            leave(&mut bench);
            let next = keys_of(&bench, ANSWER_END + 10);
            assert_eq!(
                bench.store.longest_prefix("owner", &next),
                start as u32,
                "{} bytes for a state of {state} and save points of {save_point}",
                limit
            );
        }
    }
}

/// Where the lender has to go for the room, its save point is moved.
#[test]
fn a_save_point_is_handed_on_with_and_without_room_for_two() {
    for model in [window_model(), window_and_recurrent_model()] {
        let Sizes { state, save_point } = sizes_of(&model);
        for (limit, entries_left) in [(state + 2 * save_point, 1), (state + save_point, 0)] {
            let mut bench = StoreBench::new(&model, limit, 4);
            read_to_a_save_point(&mut bench, LEAVING);
            leave(&mut bench);
            assert_eq!(bench.store.held_bytes(), state + save_point);

            let keys = keys_of(&bench, ANSWER_END + 10);
            let took_over = |bench: &mut StoreBench<'_>, owner: &str| {
                bench.store.take_over_rewind_point(
                    RUNNING,
                    chat_of(owner),
                    &keys,
                    MESSAGE_END as u32,
                )
            };
            assert!(!took_over(&mut bench, "another owner"));
            assert!(took_over(&mut bench, "owner"));
            assert_eq!(bench.store.entry_count(), entries_left);
            let states_left = entries_left as u64 * (state + save_point);
            assert_eq!(bench.store.held_bytes(), states_left + save_point);
            assert_eq!(bench.store.charged_bytes(), bench.store.held_bytes());

            bench.store.drop_pending_rewind_point(RUNNING);
            assert_eq!(bench.store.held_bytes(), states_left);
            assert_eq!(bench.store.charged_bytes(), states_left);
        }
    }
}

/// specs/0172, FIM-29: a completion beside a chat that fills the store
/// takes no save point, and the chat stays however the completion ends.
#[test]
fn a_completion_leaves_a_chat_that_fills_the_store_in_place() {
    for model in [window_model(), window_and_recurrent_model()] {
        let Sizes { state, save_point } = sizes_of(&model);
        let mut bench = StoreBench::new(&model, state + save_point, 4);
        read_to_a_save_point(&mut bench, LEAVING);
        leave(&mut bench);
        let chat = keys_of(&bench, ANSWER_END + 10);
        let completion = Stored {
            owner: "owner",
            kind: EntryKind::Completion,
        };

        read_tokens(&mut bench, 0, MESSAGE_END);
        bench
            .store
            .save_rewind_point(
                RUNNING,
                completion,
                MESSAGE_END as u32,
                &bench.context,
                SEQUENCE,
            )
            .expect("no room is no error");
        assert_eq!(bench.store.held_bytes(), state + save_point);
        bench
            .store
            .store_leaving(
                Leaving {
                    request: RUNNING,
                    stored: completion,
                    keys: keys_of(&bench, MESSAGE_END),
                    conversation: None,
                    prefers_its_save_point: false,
                    goes_on: false,
                },
                &mut bench.context,
                SEQUENCE,
            )
            .expect("no room is no error");
        empty(&mut bench);
        assert_eq!(
            bench.store.longest_prefix("owner", &chat),
            ANSWER_END as u32,
            "the chat was pushed out"
        );
    }
}

/// specs/0172, FIM-29: until a completion has kept something, a chat finds
/// the whole store, also beside the save point of one that still runs.
#[test]
fn the_save_point_of_a_running_completion_gives_way_to_a_chat() {
    for model in [window_model(), window_and_recurrent_model()] {
        let Sizes { state, save_point } = sizes_of(&model);
        for (spare_room, is_dropped) in [(save_point, false), (save_point - 1, true)] {
            // The point has to fit the completions' quarter of the store.
            let limit = (4 * save_point).max(state + save_point) + spare_room;
            let mut bench = StoreBench::new(&model, limit, 8);
            let completion = Stored {
                owner: "owner",
                kind: EntryKind::Completion,
            };
            read_tokens(&mut bench, 0, MESSAGE_END);
            bench
                .store
                .save_rewind_point(
                    RUNNING,
                    completion,
                    MESSAGE_END as u32,
                    &bench.context,
                    SEQUENCE,
                )
                .expect("the save point is taken");
            assert_eq!(bench.store.held_bytes(), save_point, "it was taken");

            let wanted = limit - spare_room;
            bench
                .store
                .give_a_chat_the_room(EntryKind::Completion, limit);
            assert_eq!(bench.store.held_bytes(), save_point);
            bench.store.give_a_chat_the_room(EntryKind::Chat, wanted);
            let left = if is_dropped { 0 } else { save_point };
            assert_eq!(bench.store.held_bytes(), left);
            assert_eq!(bench.store.charged_bytes(), left);
        }
    }
}

/// The same through a chat that ends beside the completion.
#[test]
fn a_chat_is_kept_whole_beside_a_running_completion() {
    for model in [window_model(), window_and_recurrent_model()] {
        let Sizes { state, save_point } = sizes_of(&model);
        let limit = (4 * save_point).max(state + save_point);
        let mut bench = StoreBench::new(&model, limit, 8);
        read_tokens(&mut bench, 0, MESSAGE_END);
        let completion = Stored {
            owner: "another owner",
            kind: EntryKind::Completion,
        };
        bench
            .store
            .save_rewind_point(
                RUNNING,
                completion,
                MESSAGE_END as u32,
                &bench.context,
                SEQUENCE,
            )
            .expect("the save point is taken");
        empty(&mut bench);
        // Other chats, as long as the leaving one finds room beside them
        // once the completion gives way.
        let of_another_chat = bench.state_bytes_of(MESSAGE_END);
        while bench.store.held_bytes() + of_another_chat + state <= limit {
            let owner = format!("owner {}", bench.store.entry_count());
            bench.store_prompt(&owner, MESSAGE_END);
        }
        assert!(bench.store.held_bytes() + state + save_point > limit);
        let entries = bench.store.entry_count();

        read_to_a_save_point(&mut bench, LEAVING);
        leave(&mut bench);
        assert_eq!(bench.store.entry_count(), entries + 1);
        let next = keys_of(&bench, ANSWER_END + 10);
        assert_eq!(
            bench.store.longest_prefix("owner", &next),
            ANSWER_END as u32
        );
        let mut with_another_answer = next;
        with_another_answer[MESSAGE_END + 5] = PositionKey::Token(-1);
        assert_eq!(
            bench.store.longest_prefix("owner", &with_another_answer),
            MESSAGE_END as u32
        );
    }
}

//! What the prefix store holds while it keeps the beginnings of completions
//! that are too long for it (specs/0172, FIM-54; specs/0128, PSA-1).

use super::tests::{
    chat_of, keys_of, read_tokens, StoreBench, ANSWER_END, MESSAGE_END, SEQUENCE, STORE_LIMIT_BYTES,
};
use super::*;
use crate::small_models::{
    model_with_template, window_and_recurrent_model, window_model, SmallKind,
};

#[test]
fn cut_completions_stay_within_the_limit_and_are_charged_as_held() {
    let model = model_with_template(SmallKind::Full, "");
    let limit = 4 * StoreBench::new(&model, 1 << 20, 4).state_bytes_of(100);
    let mut bench = StoreBench::new(&model, limit, 16);
    bench.store_prompt("a chat", 290);
    let chat = keys_of(&bench, 291);
    for round in 0..60_usize {
        let positions = 40 + round * 137 % 400;
        let owner = format!("owner {}", round % 3);
        read_tokens(&mut bench, 0, positions);
        let keys = keys_of(&bench, positions);
        bench
            .store
            .store_leaving(
                Leaving {
                    request: RequestId(round as u64),
                    stored: Stored {
                        owner: &owner,
                        kind: EntryKind::Completion,
                    },
                    keys,
                    conversation: None,
                    prefers_its_save_point: round % 2 == 0,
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
        let after = format!("a completion of {positions} positions");
        bench.assert_within_limit(limit, &after);
        assert_eq!(bench.store.charged_bytes(), bench.store.held_bytes());
        assert_eq!(
            bench
                .store
                .longest_prefix(&owner, &keys_of(&bench, positions + 1)),
            positions.min(100) as u32,
            "{after}"
        );
        assert_eq!(bench.store.longest_prefix("a chat", &chat), 290, "{after}");
    }
}

/// FIM-55: a stored completion goes for the state of a chat that waits, and
/// stays where only the chat's save point lacks room.
#[test]
fn a_completion_goes_for_a_waiting_chats_state_and_not_for_its_save_point() {
    const COMPLETION_END: usize = 20;
    for model in [window_model(), window_and_recurrent_model()] {
        let mut roomy = StoreBench::new(&model, STORE_LIMIT_BYTES, 4);
        let of_the_completion = roomy.state_bytes_of(COMPLETION_END);
        let of_the_chat = roomy.state_bytes_of(ANSWER_END);
        assert!(4 * of_the_completion <= of_the_chat);
        for (limit, completion_stays) in [
            (of_the_chat, false),
            (of_the_chat + of_the_completion - 1, false),
            (of_the_chat + of_the_completion, true),
        ] {
            let mut bench = StoreBench::new(&model, limit, 4);
            read_tokens(&mut bench, 0, COMPLETION_END);
            let completion = keys_of(&bench, COMPLETION_END);
            bench
                .store
                .store(
                    Stored {
                        owner: "an editor",
                        kind: EntryKind::Completion,
                    },
                    completion,
                    &bench.context,
                    SEQUENCE,
                )
                .expect("the completion is stored");
            bench
                .context
                .remove_from(SEQUENCE, 0)
                .expect("the sequence is emptied");

            read_tokens(&mut bench, 0, MESSAGE_END);
            let request = RequestId(1);
            bench
                .store
                .save_rewind_point(
                    request,
                    chat_of("a person"),
                    MESSAGE_END as u32,
                    &bench.context,
                    SEQUENCE,
                )
                .expect("the save point is taken");
            read_tokens(&mut bench, MESSAGE_END, ANSWER_END);
            let keys = keys_of(&bench, ANSWER_END);
            bench
                .store
                .store_leaving(
                    Leaving {
                        request,
                        stored: chat_of("a person"),
                        keys,
                        conversation: None,
                        prefers_its_save_point: false,
                        goes_on: true,
                    },
                    &mut bench.context,
                    SEQUENCE,
                )
                .expect("the chat is stored");

            let longer = keys_of(&bench, ANSWER_END + 1);
            assert_eq!(
                bench.store.longest_prefix("a person", &longer),
                ANSWER_END as u32
            );
            assert_eq!(
                bench.store.longest_prefix("an editor", &longer) > 0,
                completion_stays
            );
            assert_eq!(bench.store.charged_bytes(), bench.store.held_bytes());
        }
    }
}

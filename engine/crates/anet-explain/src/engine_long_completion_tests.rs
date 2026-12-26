//! Completions larger than the room the store has for completions, on small
//! models whose tokens are single characters (specs/0172, FIM-54, FIM-55).

use std::time::Duration;

use super::start_log_tests::{lines_with, log_with, number_of, Asked, Asking};
use super::tight_store_tests::bytes_of;
use super::*;
use crate::llm::Model;
use crate::small_models::{model_with_template, SmallKind};
use crate::text_prompt::TextPrompt;

const TEMPLATE: &str = "{% for message in messages %}[{{ message.role }}]{{ message.content }}\n{% endfor %}{% if add_generation_prompt %}answer={% endif %}";
const CONTEXT: u32 = 1024;
/// What a quarter of the store holds.
const SHARE: u32 = 200;
const CUT: &str = "A completion was cut to the room";
const NOT_KEPT: &str = "A state was not kept";

/// `length` characters that belong to `file` alone.
fn text_of(file: char, length: usize) -> String {
    let line = format!("{file}.line.{file}{file}.of.this.file.is.here.");
    line.chars().cycle().take(length).collect()
}

fn completion(prompt: &str, max_response_tokens: u32) -> TextCompletionRequest {
    TextCompletionRequest {
        owner: OWNER.to_string(),
        prompt: TextPrompt::Raw {
            text: prompt.to_string(),
        },
        sampler_config: SamplerPresets::greedy(),
        max_response_tokens,
        fresh_context: false,
    }
}

fn settings_with_store(prefix_store_bytes: u64) -> EngineSettings {
    EngineSettings {
        stored_prefixes: 16,
        prefix_store_bytes,
        ..settings(CONTEXT, 1)
    }
}

/// Settings whose store gives completions room for [`SHARE`] tokens and not
/// for one more.
fn settings_with_share(model: &Model) -> EngineSettings {
    settings_with_store(4 * bytes_of(model, SHARE).0)
}

fn answer(asking: &mut Asking<'_>, request: TextCompletionRequest) -> CompletionStart {
    let mut asked = asking.submit_text(request);
    let start = asking.start_of(&mut asked);
    while asking.thread.step() {}
    start
}

fn answer_chat(asking: &mut Asking<'_>, request: CompletionRequest) -> CompletionStart {
    let mut asked = asking.submit(request);
    let start = asking.start_of(&mut asked);
    while asking.thread.step() {}
    start
}

/// Steps until `asked` has ended.
fn end_of(asking: &mut Asking<'_>, asked: &mut Asked) {
    while asked.text_if_ended().is_none() {
        assert!(
            asking.thread.step(),
            "the engine ended without an answer to it"
        );
    }
}

#[test]
fn a_completion_larger_than_its_share_leaves_the_longest_beginning() {
    let model = model_with_template(SmallKind::Full, TEMPLATE);
    let after = text_of('z', 100);
    // Before the cursor less than the share holds, and more.
    for cursor in [150, 300] {
        for output_limit in [0, 8] {
            let before = text_of('a', cursor);
            let log = log_with(&model, &settings_with_share(&model), |asking| {
                answer(
                    asking,
                    completion(&format!("{before}{after}"), output_limit),
                );
                let typed = format!("{before}typed{after}");
                let next = answer(asking, completion(&typed, output_limit));
                let tokens_before = next.prompt_tokens - ("typed".len() + after.len()) as u32;
                assert_eq!(next.cached_tokens, tokens_before.min(SHARE));
                // The second is the first where the cut lies before the cursor.
                // Otherwise the first stays in room nothing needs (FIM-56).
                let stored = if tokens_before < SHARE { 2 } else { 1 };
                assert_eq!(asking.stats().stored_prefixes, stored);
            });
            let cuts = lines_with(&log, CUT);
            assert_eq!(cuts.len(), 2, "{log}");
            assert!(number_of(cuts[0], "positions") >= cursor as u32 + 100);
            assert_eq!(number_of(cuts[0], "kept_positions"), SHARE);
            assert!(
                !log.contains(&before[..40]),
                "the log holds a prompt's text"
            );
        }
    }
}

#[test]
fn a_cancelled_completion_and_a_whole_store_are_cut_the_same_way() {
    let model = model_with_template(SmallKind::Full, TEMPLATE);
    let prompt = text_of('a', 300);
    log_with(&model, &settings_with_share(&model), |asking| {
        let mut asked = asking.submit_text(completion(&prompt, 50));
        asking.start_of(&mut asked);
        asking.thread.handle(Command::Cancel(asked.id));
        while asking.thread.step() {}
        let next = answer(asking, completion(&format!("{prompt}typed"), 1));
        assert_eq!(next.cached_tokens, SHARE);
    });

    let for_completion_only = EngineSettings {
        completion_only: true,
        ..settings_with_store(bytes_of(&model, 250).0)
    };
    log_with(&model, &for_completion_only, |asking| {
        answer(asking, completion(&prompt, 8));
        let next = answer(asking, completion(&format!("{prompt}typed"), 1));
        assert_eq!(next.cached_tokens, 250);
    });
}

#[test]
fn a_beginning_too_short_to_start_from_is_not_kept() {
    let model = model_with_template(SmallKind::Full, TEMPLATE);
    for (share, is_kept) in [(15, false), (16, true)] {
        let settings = settings_with_store(4 * bytes_of(&model, share).0);
        let log = log_with(&model, &settings, |asking| {
            answer(asking, completion(&text_of('a', 300), 1));
            let next = answer(asking, completion(&text_of('a', 310), 1));
            assert_eq!(next.cached_tokens, if is_kept { 16 } else { 0 });
        });
        assert_eq!(log.contains(CUT), is_kept, "{log}");
        assert_eq!(log.contains(NOT_KEPT), !is_kept, "{log}");
    }
}

#[test]
fn a_chat_within_three_quarters_outlives_a_hundred_long_completions() {
    let model = model_with_template(SmallKind::Full, TEMPLATE);
    log_with(&model, &settings_with_share(&model), |asking| {
        let question = text_of('q', 560);
        let first = answer_chat(asking, request(&question, 2));
        for number in 0..100u32 {
            let file = char::from_u32('a' as u32 + number % 13).expect("a letter");
            let prompt = format!("{number}{}", text_of(file, 300));
            answer(asking, completion(&prompt, 1));
        }
        let again = answer_chat(asking, request(&question, 2));
        assert_eq!(again.cached_tokens, first.prompt_tokens - 1);
    });
}

#[test]
fn of_chats_that_exceed_three_quarters_the_oldest_goes() {
    let model = model_with_template(SmallKind::Full, TEMPLATE);
    log_with(&model, &settings_with_share(&model), |asking| {
        let questions = ['q', 'r', 's'].map(|name| request(&text_of(name, 230), 2));
        let first = questions
            .clone()
            .map(|question| answer_chat(asking, question).prompt_tokens);
        assert_eq!(asking.stats().stored_prefixes, 3);
        answer(asking, completion(&text_of('a', 300), 1));
        assert_eq!(asking.stats().stored_prefixes, 3);
        for index in [1, 2] {
            let again = answer_chat(asking, questions[index].clone());
            assert_eq!(again.cached_tokens, first[index] - 1);
        }
        let of_the_oldest = answer_chat(asking, questions[0].clone());
        assert!(of_the_oldest.cached_tokens < 20);
    });
}

/// What the design says is lost where chats leave no room: a cut beginning
/// fills the share, so a shorter completion goes, the caller's own and
/// another's.
#[test]
fn a_long_completion_takes_the_place_of_shorter_ones() {
    let model = model_with_template(SmallKind::Full, TEMPLATE);
    let (long, short) = (text_of('a', 300), text_of('b', 80));
    log_with(&model, &settings_with_share(&model), |asking| {
        let of_another = |prompt: &str| TextCompletionRequest {
            owner: OTHER_OWNER.to_string(),
            ..completion(prompt, 1)
        };
        answer_chat(asking, request(&text_of('q', 570), 2));
        for _ in 0..3 {
            assert_eq!(answer(asking, completion(&short, 1)).cached_tokens, 0);
            assert_eq!(answer(asking, of_another(&short)).cached_tokens, 0);
            for again in [completion(&short, 1), of_another(&short)] {
                let start = answer(asking, again);
                assert_eq!(start.cached_tokens, start.prompt_tokens - 1);
            }
            assert_eq!(answer(asking, completion(&long, 1)).cached_tokens, 0);
            assert_eq!(answer(asking, completion(&long, 1)).cached_tokens, SHARE);
        }
    });
}

/// FIM-56: with room that no chat uses, two files and two callers take turns
/// and each goes on from its own state. A chat then gets its room back.
#[test]
fn completions_by_turns_keep_their_states_in_room_no_chat_uses() {
    let model = model_with_template(SmallKind::Full, TEMPLATE);
    let (long, short) = (text_of('a', 300), text_of('b', 80));
    log_with(&model, &settings_with_share(&model), |asking| {
        let of_another = TextCompletionRequest {
            owner: OTHER_OWNER.to_string(),
            ..completion(&short, 1)
        };
        let turns = [completion(&long, 1), completion(&short, 1), of_another];
        for turn in &turns {
            assert_eq!(answer(asking, turn.clone()).cached_tokens, 0);
        }
        for _ in 0..3 {
            for turn in &turns {
                let start = answer(asking, turn.clone());
                assert_eq!(start.cached_tokens, (start.prompt_tokens - 1).min(SHARE));
            }
        }
        let question = text_of('q', 570);
        let first = answer_chat(asking, request(&question, 2));
        let again = answer_chat(asking, request(&question, 2));
        assert_eq!(again.cached_tokens, first.prompt_tokens - 1);
    });
}

/// FIM-56: a request whose file has only a borrowed state waits its turn as
/// one that has nothing stored. One with a kept state goes before both.
#[test]
fn the_order_of_waiting_completions_does_not_depend_on_a_borrowed_state() {
    let model = model_with_template(SmallKind::Full, TEMPLATE);
    let (borrowed, kept, new) = (text_of('a', 80), text_of('b', 300), text_of('c', 90));
    let mut started_at = 0;
    let log = log_with(&model, &settings_with_share(&model), |asking| {
        started_at = answer(asking, completion(&borrowed, 1)).prompt_tokens - 1;
        answer(asking, completion(&kept, 1));
        assert_eq!(asking.stats().stored_prefixes, 2);
        let mut waiting =
            [&new, &borrowed, &kept].map(|prompt| asking.submit_text(completion(prompt, 4)));
        let mut order = Vec::new();
        while asking.thread.step() {
            for (index, asked) in waiting.iter_mut().enumerate() {
                if let Some(start) = asked.start() {
                    order.push((index, start.cached_tokens));
                }
            }
        }
        assert_eq!(order, vec![(2, SHARE), (0, 0), (1, started_at)]);
    });
    let starts = lines_with(&log, "The request took its sequence");
    let from_the_borrowed: Vec<&&str> = starts
        .iter()
        .filter(|line| number_of(line, "started_at") == started_at)
        .collect();
    assert_eq!(from_the_borrowed.len(), 1);
    let shared = number_of(from_the_borrowed[0], "longest_shared_run");
    assert!(shared >= started_at, "{shared} of {started_at}");
}

#[test]
fn a_model_that_continues_at_its_end_only_cuts_nothing_and_loses_no_chat() {
    for kind in SmallKind::AT_ITS_END_ONLY {
        let model = model_with_template(kind, TEMPLATE);
        let question = text_of('q', 300);
        let (state, save_point) = bytes_of(&model, 340);
        let log = log_with(&model, &settings_with_store(state + save_point), |asking| {
            let first = answer_chat(asking, request(&question, 2));
            for file in ['a', 'b', 'c'] {
                answer(asking, completion(&text_of(file, 600), 8));
            }
            let again = answer_chat(asking, request(&question, 2));
            assert_eq!(
                again.cached_tokens,
                first.prompt_tokens - "answer=".len() as u32,
                "{kind:?}"
            );
        });
        assert!(!log.contains(CUT), "{kind:?}: {log}");
    }
}

/// FIM-55: a completion's state fills its share, and a chat that needs more
/// than the rest still makes room for the next completions.
#[test]
fn a_chat_above_three_quarters_still_makes_room_for_completions() {
    let model = model_with_template(SmallKind::Full, TEMPLATE);
    let settings = EngineSettings {
        sequence_count: NonZeroU32::new(2).expect("non-zero"),
        ..settings_with_share(&model)
    };
    let question = CompletionRequest {
        user_message: text_of('q', 700),
        ..request_that_runs_to_its_limit(120)
    };
    let mut alone = None;
    log_with(&model, &settings, |asking| {
        let mut chat = asking.submit(question.clone());
        while asking.thread.step() {}
        alone = chat.text_if_ended();
    });
    let log = log_with(&model, &settings, |asking| {
        answer(asking, completion(&text_of('a', 300), 1));
        let mut chat = asking.submit(question);
        asking.start_of(&mut chat);
        for length in [310, 320] {
            for _ in 0..20 {
                assert!(asking.thread.step());
            }
            // A chat that went on after a completion first computes for two
            // seconds, and the last step's time counts up to the next one.
            std::thread::sleep(Duration::from_millis(2100));
            let mut asked = asking.submit_text(completion(&text_of('a', length), 8));
            end_of(asking, &mut asked);
            assert_eq!(chat.text_if_ended(), None, "it waited for the chat");
        }
        while asking.thread.step() {}
        assert_eq!(chat.text_if_ended(), alone);
    });
    let resumed = lines_with(&log, "The request goes on after it was suspended");
    assert_eq!(resumed.len(), 2, "{log}");
    for line in resumed {
        assert_eq!(
            number_of(line, "started_at"),
            number_of(line, "positions_to_read") - 1,
            "{log}"
        );
    }
    let cuts = lines_with(&log, CUT);
    assert_eq!(number_of(cuts[0], "kept_positions"), SHARE);
    assert!(
        number_of(cuts[1], "kept_positions") < SHARE,
        "beside the held chat: {log}"
    );
}

/// The same on a model that lets a chat wait only while it reads its prompt.
#[test]
fn a_chat_that_reads_its_prompt_makes_room_on_every_model() {
    for kind in SmallKind::AT_ITS_END_ONLY {
        let model = model_with_template(kind, TEMPLATE);
        let settings = EngineSettings {
            sequence_count: NonZeroU32::new(2).expect("non-zero"),
            ..settings_with_store(bytes_of(&model, 512).0)
        };
        let log = log_with(&model, &settings, |asking| {
            answer(asking, completion(&text_of('a', 20), 1));
            assert_eq!(asking.stats().stored_prefixes, 1, "{kind:?}");
            let mut chat = asking.submit(request(&text_of('q', 900), 2));
            assert!(asking.thread.step());
            assert!(chat.start().is_none(), "it read its prompt in one step");
            let mut asked = asking.submit_text(completion(&text_of('b', 200), 8));
            end_of(asking, &mut asked);
            assert_eq!(chat.text_if_ended(), None, "it waited for the chat");
            while asking.thread.step() {}
            assert!(chat.text_if_ended().is_some());
        });
        let resumed = lines_with(&log, "The request goes on after it was suspended");
        assert_eq!(resumed.len(), 1, "{kind:?}: {log}");
        assert_eq!(number_of(resumed[0], "started_at"), 512, "{kind:?}: {log}");
    }
}

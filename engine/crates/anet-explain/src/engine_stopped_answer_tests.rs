//! Answers their caller found complete and requests whose caller left, on
//! models of every kind (specs/0172, FIM-27 and FIM-28). What a stopped
//! answer leaves is compared with what the same answer leaves that ended by
//! itself, at its limit, after as many tokens.

use super::start_log_tests::{log_with, Asked, Asking};
use super::tight_store_tests::bytes_of;
use super::*;
use crate::llm::Model;
use crate::small_models::{model_with_template, SmallKind};
use crate::text_prompt::TextPrompt;

const TEMPLATE: &str = "{% for message in messages %}[{{ message.role }}]{{ message.content }}\n{% endfor %}{% if add_generation_prompt %}answer={% endif %}";
const OPENING: &str = "answer=";
const LINE: &str = "dock.one.takes.the.morning.freight.and.dock.two.the.evening.freight.";
const CONTEXT: u32 = 2048;
const ROOMY: u64 = 256 << 20;

const EVERY_KIND: [SmallKind; 4] = [
    SmallKind::Full,
    SmallKind::Window,
    SmallKind::WindowAndRecurrent,
    SmallKind::WindowAndExperts,
];

/// Longer than the small models' window.
fn long_text() -> String {
    LINE.repeat(5)
}

fn settings_with_store(prefix_store_bytes: u64) -> EngineSettings {
    EngineSettings {
        stored_prefixes: 16,
        prefix_store_bytes,
        ..settings(CONTEXT, 1)
    }
}

fn chat(user_message: &str, most_answer_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        user_message: user_message.to_string(),
        ..request_that_runs_to_its_limit(most_answer_tokens)
    }
}

fn completion(prompt: &str, most_answer_tokens: u32) -> TextCompletionRequest {
    let CompletionRequest {
        owner,
        sampler_config,
        ..
    } = request_that_runs_to_its_limit(most_answer_tokens);
    TextCompletionRequest {
        owner,
        prompt: TextPrompt::Raw {
            text: prompt.to_string(),
        },
        sampler_config,
        max_response_tokens: most_answer_tokens,
        fresh_context: false,
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Ending {
    AtItsLimit,
    StoppedByItsCaller,
}

/// What an ended request left in the store, and where the same prompt and
/// one that goes on from it start afterwards.
#[derive(Debug, PartialEq)]
pub(super) struct Left {
    stored_prefixes: u64,
    stored_prefix_bytes: u64,
    pub(super) same_prompt: (u32, u32),
    longer_prompt: (u32, u32),
}

fn cached_and_prompt_tokens(asking: &mut Asking<'_>, mut asked: Asked) -> (u32, u32) {
    let start = asking.start_of(&mut asked);
    while asking.thread.step() {}
    (start.cached_tokens, start.prompt_tokens)
}

/// What a request leaves that ended after `answer_tokens` tokens of its
/// answer were computed. `submit` sends it with a limit of answer tokens and
/// with what is added to its text.
pub(super) fn left_after(
    model: &Arc<Model>,
    settings: &EngineSettings,
    answer_tokens: u32,
    ending: Ending,
    submit: impl Fn(&mut Asking<'_>, u32, &str) -> Asked,
) -> Left {
    let mut left = None;
    log_with(model, settings, |asking| {
        let limit = match ending {
            Ending::AtItsLimit => answer_tokens,
            Ending::StoppedByItsCaller => answer_tokens + 100,
        };
        let mut asked = submit(asking, limit, "");
        asking.start_of(&mut asked);
        for _ in 0..answer_tokens {
            assert!(asking.thread.step(), "the answer ended early");
        }
        if let Ending::StoppedByItsCaller = ending {
            assert_eq!(asked.text_if_ended(), None, "the answer ended by itself");
            asking.thread.handle(Command::Finish(asked.id));
        }
        assert!(!asking.thread.step(), "{ending:?}: it was computed further");
        assert!(
            asked.text_if_ended().is_some(),
            "{ending:?}: no whole answer"
        );
        let stats = asking.stats();
        let same_prompt = submit(asking, 1, "");
        let same_prompt = cached_and_prompt_tokens(asking, same_prompt);
        let longer_prompt = submit(asking, 1, "typed");
        left = Some(Left {
            stored_prefixes: stats.stored_prefixes,
            stored_prefix_bytes: stats.stored_prefix_bytes,
            same_prompt,
            longer_prompt: cached_and_prompt_tokens(asking, longer_prompt),
        });
    });
    left.expect("the engine ran")
}

/// FIM-27, for a chat and a completion, in a store with room for everything
/// and in one that holds the state without its save point.
#[test]
fn a_stopped_answer_leaves_what_one_that_ended_by_itself_leaves() {
    for kind in EVERY_KIND {
        let model = model_with_template(kind, TEMPLATE);
        let submit_chat = |asking: &mut Asking<'_>, limit: u32, added: &str| {
            asking.submit(chat(&format!("{}{added}", long_text()), limit))
        };
        let submit_completion = |asking: &mut Asking<'_>, limit: u32, added: &str| {
            asking.submit_text(completion(&format!("{}{added}", long_text()), limit))
        };
        for answer_tokens in [1, 3, 160] {
            let chat_in = |store_bytes| {
                let settings = settings_with_store(store_bytes);
                let after =
                    |ending| left_after(&model, &settings, answer_tokens, ending, submit_chat);
                let stopped = after(Ending::StoppedByItsCaller);
                let what = format!("{kind:?}, {answer_tokens} tokens, {store_bytes} bytes");
                assert_eq!(stopped, after(Ending::AtItsLimit), "a chat, {what}");
                stopped
            };
            let what = format!("{kind:?}, {answer_tokens} tokens");
            let (cached, prompt) = chat_in(ROOMY).same_prompt;
            let unread = match kind {
                SmallKind::Full => 1,
                _ => OPENING.len() as u32,
            };
            assert_eq!(cached, prompt - unread, "a chat, {what}");
            let (state, _) = bytes_of(&model, prompt + answer_tokens);
            let without_its_save_point = chat_in(state);
            assert_eq!(without_its_save_point.stored_prefixes, 1, "{what}");
            assert_eq!(without_its_save_point.stored_prefix_bytes, state, "{what}");

            let settings = settings_with_store(ROOMY);
            let after =
                |ending| left_after(&model, &settings, answer_tokens, ending, submit_completion);
            let stopped = after(Ending::StoppedByItsCaller);
            assert_eq!(stopped, after(Ending::AtItsLimit), "a completion, {what}");
            let (cached, prompt) = stopped.same_prompt;
            assert_eq!(cached, prompt - 1, "a completion, {what}");
        }
    }
}

/// FIM-28, for a request cancelled after each piece of its prompt.
#[test]
fn a_request_cancelled_after_any_piece_is_continued_from_there_on_every_model() {
    let prompt = LINE.repeat(24);
    for kind in EVERY_KIND {
        let model = model_with_template(kind, TEMPLATE);
        log_with(&model, &settings_with_store(ROOMY), |asking| {
            let mut kept_before = 0;
            for pieces in 1.. {
                let mut leaving = asking.submit(chat(&prompt, 1));
                for _ in 0..pieces {
                    assert!(asking.thread.step(), "{kind:?}: nothing was left to read");
                }
                if leaving.start().is_some() {
                    assert!(
                        pieces > 2,
                        "{kind:?}: the prompt was read in {pieces} steps"
                    );
                    return;
                }
                asking.thread.handle(Command::Cancel(leaving.id));
                assert!(!asking.thread.step(), "{kind:?}: it was computed further");
                let again = asking.submit(chat(&prompt, 1));
                let (cached, prompt_tokens) = cached_and_prompt_tokens(asking, again);
                assert!(
                    cached > kept_before && cached < prompt_tokens - 1,
                    "{kind:?}: {cached} of {prompt_tokens} after {pieces} pieces, {kept_before} before"
                );
                kept_before = cached;
                asking
                    .thread
                    .handle(Command::ForgetOwner(OWNER.to_string()));
                assert_eq!(asking.stats().stored_prefixes, 0, "{kind:?}");
            }
        });
    }
}

/// FIM-28, for a request cancelled after each token of its answer, and for
/// one whose caller only stops reading.
#[test]
fn a_request_cancelled_inside_its_answer_keeps_its_prompt_on_every_model() {
    for kind in EVERY_KIND {
        let model = model_with_template(kind, TEMPLATE);
        let unread = match kind {
            SmallKind::Full => 1,
            _ => OPENING.len() as u32,
        };
        log_with(&model, &settings_with_store(ROOMY), |asking| {
            for (answer_tokens, is_cancelled) in
                [(0, true), (1, true), (2, true), (150, true), (2, false)]
            {
                let mut leaving = asking.submit(chat(&long_text(), 200));
                asking.start_of(&mut leaving);
                for _ in 0..answer_tokens {
                    assert!(asking.thread.step(), "{kind:?}: the answer ended early");
                }
                if is_cancelled {
                    asking.thread.handle(Command::Cancel(leaving.id));
                    assert!(!asking.thread.step(), "{kind:?}: it was computed further");
                } else {
                    drop(leaving);
                    while asking.thread.step() {}
                }
                let again = asking.submit(chat(&long_text(), 1));
                let (cached, prompt_tokens) = cached_and_prompt_tokens(asking, again);
                assert_eq!(
                    cached,
                    prompt_tokens - unread,
                    "{kind:?} after {answer_tokens} tokens, cancelled {is_cancelled}"
                );
                asking
                    .thread
                    .handle(Command::ForgetOwner(OWNER.to_string()));
                assert_eq!(asking.stats().stored_prefixes, 0, "{kind:?}");
            }
        });
    }
}

/// FIM-27 on a trained model with a sliding window and its own template.
#[test]
fn a_stopped_answer_of_a_trained_window_model_is_kept_whole() {
    let model = test_utils::load_test_sliding_window_model();
    assert!(model.shape().has_window_layers(), "the model has no window");
    let question = format!(
        "{} Which tray is empty?",
        "Tray one holds letters, tray two holds parcels and tray three is empty. ".repeat(60)
    );
    let left = [Ending::StoppedByItsCaller, Ending::AtItsLimit].map(|ending| {
        left_after(
            &model,
            &settings_with_store(ROOMY),
            5,
            ending,
            |asking, limit, added| asking.submit(chat(&format!("{question}{added}"), limit)),
        )
    });
    assert_eq!(left[0], left[1]);
    let (cached, prompt) = left[0].same_prompt;
    assert!(
        cached > model.shape().window_tokens() && cached + 16 > prompt,
        "{cached} of {prompt} tokens were kept"
    );
}

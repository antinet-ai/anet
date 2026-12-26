//! A stop string beside a refused call (specs/0170, TCL-18). The service
//! looks for it in the text it is sent, and finishes the request some steps
//! later, which can be at any of the closing tokens.

use super::*;
use crate::engine_loop::Command;
use crate::llm::WriteOutput;
use crate::small_models::NORMAL_TOKEN;

/// Text the caller sees, `Q`, and then a call.
const TEXT_THEN_CALL: [&[&str]; 11] = [
    &["<|channel|>"],
    &["commentary"],
    &["<|message|>"],
    &["Q"],
    &["<|end|>"],
    &["<|start|>"],
    &["assistant"],
    &[" to="],
    &["f"],
    &["Z"],
    &["<|return|>"],
];

fn model_with_words() -> Arc<Model> {
    let words = ["commentary", "assistant", " to="].map(|word| (word, NORMAL_TOKEN));
    let tokens: Vec<(&str, i32)> = CHANNEL_TOKENS.into_iter().chain(words).collect();
    model_with_tokens(&tokens)
}

/// The text sent since the last look.
fn text_sent(output: &mut Output) -> String {
    let mut sent = String::new();
    while let Ok(written) = output.try_recv() {
        match written {
            WriteOutput::Token(text) | WriteOutput::HeldText(text) => sent.push_str(&text),
            WriteOutput::Reasoning(text) => assert_eq!(text, "", "reasoning was sent"),
            _ => {}
        }
    }
    sent
}

fn stored_prefixes(engine: &mut Stepped<'_>) -> u64 {
    let (reply, stats) = tokio::sync::oneshot::channel();
    engine.thread.handle(Command::Stats(reply));
    stats
        .blocking_recv()
        .expect("the engine answers")
        .stored_prefixes
}

/// The model's own answer to the same question, which starts from what is
/// stored of the one before.
fn next_answer(engine: &mut Stepped<'_>) -> Ran {
    let request = CompletionRequest {
        fresh_context: false,
        ..long_request(SamplerPresets::greedy())
    };
    let (ran, _) = run(engine, request, None);
    assert!(ran.tokens.len() > FIRST_REFUSAL, "{ran:?}");
    ran
}

/// TCL-18: no closing token is sent, so no stop string can be found in one,
/// and an answer finished at any of them, or after them, ends there, is kept
/// and leaves nothing behind that changes the next answer.
#[test]
fn an_answer_finished_at_any_closing_token_ends_there_and_is_kept() {
    let model = model_with_words();
    let language_model = &model.language_model;
    let undisturbed = next_answer(&mut channel_engine(&model));
    let mut finished_while_closing = 0;
    let mut finished_after_closing = 0;
    for steps_until_finished in 0.. {
        let mut engine = channel_engine(&model);
        let mut output = engine.submit_request(FIRST, long_request(SamplerPresets::greedy()));
        let mut choices = TEXT_THEN_CALL.iter();
        while text_sent(&mut output) != "Q" {
            scripted_step(&mut engine, language_model, &mut choices).expect("text before the end");
        }
        let mut sent = String::new();
        let mut has_closed = false;
        for _ in 0..steps_until_finished {
            has_closed |= scripted_step(&mut engine, language_model, &mut choices) == Some(true);
            sent.push_str(&text_sent(&mut output));
        }
        let Some(active) = engine.thread.active.get(&FIRST) else {
            assert_eq!(sent, "Z", "after {steps_until_finished} steps");
            break;
        };
        if active.token_selector.sets_the_next_token() {
            finished_while_closing += 1;
            assert_eq!(sent, "", "after {steps_until_finished} steps");
        } else if has_closed {
            finished_after_closing += 1;
        }

        engine.thread.handle(Command::Finish(FIRST));

        assert!(!engine.thread.step(), "after {steps_until_finished} steps");
        assert!(engine.thread.active.is_empty());
        assert_eq!(text_sent(&mut output), "");
        assert_eq!(stored_prefixes(&mut engine), 1);
        assert_eq!(
            next_answer(&mut engine),
            undisturbed,
            "after {steps_until_finished} steps"
        );
    }
    assert!(finished_while_closing >= 6, "{finished_while_closing}");
    assert!(finished_after_closing >= 2, "{finished_after_closing}");
}

//! Refused starts of a call in the formats that mark one with a token, and
//! which tokens those are (specs/0170, TCL-16, TCL-17 and TCL-19).

use super::*;
use crate::own_tool_format::{call_starts_among, CallTrigger};

fn thinking_model() -> Arc<Model> {
    model_with_tokens(&[
        ("<think>", USER_DEFINED_TOKEN),
        ("</think>", USER_DEFINED_TOKEN),
        ("<tool_call>", USER_DEFINED_TOKEN),
    ])
}

#[test]
fn a_call_marker_is_refused_in_the_thinking_block_and_in_the_answer() {
    let model = thinking_model();
    let mut answer = Scripted::in_think_blocks(&model, true);
    answer.choose_each(&["W"]);
    answer.choose(&["<tool_call>", "X"]);
    answer.choose(&["</think>"]);
    answer.choose(&["<tool_call>", "</s>", "T"]);
    answer.choose(&["</s>"]);
    assert_eq!(
        (answer.reasoning.as_str(), answer.answer.as_str()),
        ("WX", "T")
    );
    assert!(answer.ended);
    assert_eq!(answer.rule.refused(), 2);
}

#[test]
fn an_end_in_the_thinking_block_closes_it_for_good() {
    let model = thinking_model();
    let mut answer = Scripted::in_think_blocks(&model, true);
    answer.choose(&["<tool_call>", "</s>"]);
    assert_eq!(answer.written, "</think>");
    answer.choose(&["<think>", "</s>", " "]);
    answer.choose(&["</s>", "T"]);
    answer.choose(&["<think>", "U"]);
    answer.choose(&["</s>"]);
    assert_eq!(answer.answer, " TU");
    assert!(answer.ended);
}

#[test]
fn after_sixteen_tokens_without_text_only_text_is_chosen() {
    let model = thinking_model();
    let mut answer = Scripted::in_think_blocks(&model, false);
    answer.choose(&["<tool_call>", " ", "T"]);
    for _ in 1..MOST_SILENT_TOKENS {
        answer.choose(&[" ", "T"]);
    }
    assert_eq!(answer.answer, " ".repeat(MOST_SILENT_TOKENS as usize));
    answer.choose(&[" ", "<think>", "</think>", "</s>", "T"]);
    assert_eq!(answer.answer.trim_start(), "T");
    answer.choose(&[" "]);
    assert!(answer.answer.ends_with("T "));
}

#[test]
fn text_before_a_refused_marker_is_text_enough() {
    let model = thinking_model();
    let mut answer = Scripted::in_think_blocks(&model, false);
    answer.choose(&["T"]);
    answer.choose(&["<tool_call>", "</s>"]);
    assert!(answer.ended);
    assert_eq!(answer.answer, "T");
}

#[test]
fn an_answer_without_a_call_marker_is_left_alone() {
    let model = thinking_model();
    for choices in [
        &["</s>"][..],
        &["<think>", "W", "</s>"],
        &["<think>", "</think>", "<think>", "W", "</think>", "T"],
        &["<", "t", "o", "o", "l", "_", "c", "a", "l", "l", ">"],
    ] {
        let mut answer = Scripted::in_think_blocks(&model, false);
        answer.choose_each(choices);
        assert_eq!(answer.written, choices.concat());
        assert_eq!(answer.rule.refused(), 0);
    }
    let mut spaces = Scripted::in_think_blocks(&model, false);
    for _ in 0..3 * MOST_SILENT_TOKENS {
        spaces.choose(&[" ", "T"]);
    }
    assert_eq!(spaces.answer.trim(), "");
}

/// TCL-16: a marker that ordinary text may hold starts nothing.
#[test]
fn only_control_and_user_defined_tokens_start_a_call() {
    let format = OwnToolFormat::of(crate::tool_templates::MARKED_TEMPLATE, "<s>", "</s>", None)
        .expect("a tool format");
    for (token_type, starts_calls) in [
        (CONTROL_TOKEN, true),
        (USER_DEFINED_TOKEN, true),
        (NORMAL_TOKEN, false),
    ] {
        let model = model_with_tokens(&[("<tool_call>", token_type)]);
        let model = &model.language_model;
        let starts = CallStarts::of(model, None, Some(&format)).expect("a vocabulary");
        let expected = starts_calls.then(|| CallStarts::Tokens {
            starts: vec![token(model, "<tool_call>")],
            thinking: None,
        });
        assert_eq!(starts, expected, "{token_type}");
    }
    let model = model_with_tokens(&[]);
    let starts = CallStarts::of(&model.language_model, None, None).expect("a vocabulary");
    assert_eq!(starts, None);
}

/// TCL-16: a word that ordinary text also holds is not refused.
#[test]
fn only_a_marker_starts_a_call_and_no_ordinary_word_does() {
    let ordinary_word = "\u{2581}\u{2020}";
    let model = model_with_tokens(&[
        (ordinary_word, NORMAL_TOKEN),
        ("<tool_call>", USER_DEFINED_TOKEN),
        ("<|call|>", CONTROL_TOKEN),
    ]);
    let model = &model.language_model;
    let single_token = |word: &str| {
        let tokens = model.str_to_token(word, AddBos::Never).expect("tokens");
        assert_eq!(tokens.len(), 1, "{word}");
        tokens[0]
    };
    single_token("\u{2020}");
    let triggers = ["\u{2020}", "<tool_call>", "<|call|>"].map(|word| CallTrigger {
        word: Some(word.to_string()),
        pattern: String::new(),
    });
    assert_eq!(
        call_starts_among(model, &triggers).expect("a vocabulary"),
        [single_token("<tool_call>"), single_token("<|call|>")]
    );
}

/// The start of a call in a real vocabulary, which the tests above cannot
/// show. Prints it for the record of the check.
#[test]
#[ignore = "needs a model file"]
fn the_starts_of_a_model_file_are_control_or_user_defined_tokens() {
    let path = std::env::var_os("ANET_TEST_CALL_FORMAT_MODEL")
        .expect("Set ANET_TEST_CALL_FORMAT_MODEL to a chat model's GGUF file");
    let parameters = anet_lm::model::params::LmModelParams::default().with_vocab_only(true);
    let model =
        LmModel::load_from_file(&crate::llm::LM_BACKEND, path, &parameters).expect("a vocabulary");
    let template = model
        .chat_template(None)
        .expect("a chat template")
        .to_string()
        .expect("the template is text");
    let thinking = ThinkingMarkers::of(&model).expect("a vocabulary");
    let format = ReasoningFormat::of(&model, &template, thinking).expect("a vocabulary");
    let tools = OwnToolFormat::of(&template, "", "", Some(&model)).expect("a tool format");
    let starts = CallStarts::of(&model, format, Some(&tools))
        .expect("a vocabulary")
        .expect("the format starts calls");
    match &starts {
        CallStarts::Channel(channel) => {
            let closing: String = channel
                .closing
                .iter()
                .map(|token| written_text(&model, *token))
                .collect();
            assert_eq!(closing, CLOSING);
            assert_eq!(
                channel.closing,
                model.str_to_token(CLOSING, AddBos::Never).expect("tokens")
            );
            assert!(channel.call.is_some_and(|call| model.is_eog_token(call)));
            assert!(model.is_eog_token(channel.answer_return));
            assert!(!model.is_eog_token(channel.end));
        }
        CallStarts::Tokens { starts, .. } => {
            for start in starts {
                println!("{} starts a call", written_text(&model, *start));
            }
        }
    }
}

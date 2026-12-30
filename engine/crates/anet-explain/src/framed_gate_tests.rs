//! The place of an answer towards thinking between marks of the model's own,
//! token by token (specs/0190, THK-8).

use super::*;
use crate::small_models::{vocabulary_with, USER_DEFINED_TOKEN};
use crate::thinking_marks::tests::side_marks;

pub(crate) fn vocabulary() -> LmModel {
    vocabulary_with(&[
        ("<in>", USER_DEFINED_TOKEN),
        ("</in>", USER_DEFINED_TOKEN),
        ("<call>", USER_DEFINED_TOKEN),
    ])
}

pub(crate) fn token(model: &LmModel, text: &str) -> LmToken {
    let tokens = model.str_to_token(text, AddBos::Never).expect("a text");
    *tokens.last().expect("a token")
}

pub(crate) fn gate(model: &LmModel, opened_by_the_prompt: bool, disabled: bool) -> FramedGate {
    let words = CallWords::of(model, &["<call>".to_string()])
        .expect("a vocabulary")
        .map(Rc::new);
    let marks = side_marks(opened_by_the_prompt);
    FramedGate::new(model, &marks, words, disabled).expect("a gate")
}

#[test]
fn thinking_begins_at_the_opening_and_ends_at_the_closing() {
    let model = vocabulary();
    let mut gate = gate(&model, false, false);
    assert_eq!(gate.place(), FramedPlace::BeforeThinking);
    assert!(gate.may_open_with(&model, token(&model, "<in>")));
    assert!(!gate.may_open_with(&model, token(&model, "a")));
    assert!(!gate.may_open_with(&model, token(&model, "<call>")));
    gate.note(&model, token(&model, "<in>"));
    assert_eq!(gate.place(), FramedPlace::Thinking);
    gate.note(&model, token(&model, "a"));
    assert_eq!(gate.place(), FramedPlace::Thinking);
    gate.note(&model, token(&model, "</in>"));
    assert_eq!(gate.place(), FramedPlace::AfterThinking);
}

#[test]
fn thinking_ends_at_the_start_of_a_call_too() {
    let model = vocabulary();
    let mut gate = gate(&model, true, false);
    assert_eq!(gate.place(), FramedPlace::Thinking);
    let word = gate.note(&model, token(&model, "a"));
    assert_eq!(word, FramedStep::GoesOn);
    let call = gate.note(&model, token(&model, "<call>"));
    assert_eq!(call, FramedStep::StartsACall);
    assert_eq!(gate.place(), FramedPlace::AfterThinking);
}

/// Some templates open the thinking whatever they are told, and what the
/// prompt opened is open.
#[test]
fn a_model_told_not_to_think_is_past_its_thinking_unless_the_prompt_opened_it() {
    let model = vocabulary();
    assert_eq!(
        gate(&model, false, true).place(),
        FramedPlace::AfterThinking
    );
    assert_eq!(gate(&model, true, true).place(), FramedPlace::Thinking);
}

#[test]
fn a_long_thinking_is_not_kept() {
    let model = vocabulary();
    let mut gate = gate(&model, true, false);
    for _ in 0..1_000 {
        gate.note(&model, token(&model, "a"));
        assert!(gate.written.text.len() <= "</in>".len());
    }
}

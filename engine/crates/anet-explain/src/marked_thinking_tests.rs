//! The place of an answer towards thinking between marks of the model's own,
//! token by token, and how the engine ends it (specs/0190, THK-8 to THK-13).

use anet_lm::model::AddBos;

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

/// The follower of an answer that may hold calls, which end its thinking.
pub(crate) fn following(
    model: &LmModel,
    opened_by_the_prompt: bool,
    limit: Option<u32>,
) -> MarkedThinking {
    let calls = CallWords::of(model, &["<call>".to_string()])
        .expect("a vocabulary")
        .map(Rc::new);
    let asked = AskedOfThinking {
        limit,
        calls,
        calls_end_it: true,
        may_call: true,
        ..AskedOfThinking::default()
    };
    MarkedThinking::new(model, &side_marks(opened_by_the_prompt), asked).expect("a follower")
}

fn write(marked: &mut MarkedThinking, model: &LmModel, texts: &[&str]) -> MarkedStep {
    let mut step = MarkedStep::GoesOn;
    for text in texts {
        step = marked.note(model, token(model, text));
    }
    step
}

#[test]
fn thinking_begins_at_the_opening_and_ends_at_the_closing() {
    let model = vocabulary();
    let mut marked = following(&model, false, None);
    assert_eq!(marked.place(), MarkedPlace::BeforeThinking);
    assert!(marked.may_open_with(&model, token(&model, "<in>")));
    assert!(!marked.may_open_with(&model, token(&model, "a")));
    assert!(!marked.may_open_with(&model, token(&model, "<call>")));
    write(&mut marked, &model, &["<in>"]);
    assert_eq!(marked.place(), MarkedPlace::Thinking);
    write(&mut marked, &model, &["a"]);
    assert_eq!(marked.place(), MarkedPlace::Thinking);
    write(&mut marked, &model, &["</in>"]);
    assert_eq!(marked.place(), MarkedPlace::AfterThinking);
}

#[test]
fn thinking_ends_at_the_start_of_a_call_and_none_begins_in_it() {
    let model = vocabulary();
    let mut marked = following(&model, true, None);
    assert_eq!(write(&mut marked, &model, &["a"]), MarkedStep::GoesOn);
    assert_eq!(
        write(&mut marked, &model, &["<call>"]),
        MarkedStep::StartsACall
    );
    write(&mut marked, &model, &["<in>", "a"]);
    assert_eq!(marked.place(), MarkedPlace::PastAllThinking);
}

/// Some templates open the thinking whatever they are told, and what the
/// prompt opened is open until the engine closes it.
#[test]
fn a_model_told_not_to_think_is_past_its_thinking_unless_the_prompt_opened_it() {
    let model = vocabulary();
    for (opened, place) in [
        (false, MarkedPlace::AfterThinking),
        (true, MarkedPlace::Thinking),
    ] {
        let asked = AskedOfThinking {
            limit: Some(9),
            is_switched_off: true,
            ..AskedOfThinking::default()
        };
        let mut marked =
            MarkedThinking::new(&model, &side_marks(opened), asked).expect("a follower");
        assert_eq!(marked.place(), place);
        assert_eq!(marked.limit_is_reached(), opened);
        if !opened {
            write(&mut marked, &model, &["<in>"]);
            assert!(marked.limit_is_reached());
        }
    }
}

/// THK-10: several thinkings of one answer share one limit, and no mark
/// counts.
#[test]
fn the_limit_counts_every_thinking_of_the_answer_without_its_marks() {
    let model = vocabulary();
    let mut marked = following(&model, false, Some(3));
    write(
        &mut marked,
        &model,
        &["<in>", "a", "b", "</in>", "c", "<in>"],
    );
    assert!(!marked.limit_is_reached());
    write(&mut marked, &model, &["d"]);
    assert!(marked.limit_is_reached());
    assert_eq!(marked.ways_to_end()[0], [token(&model, "</in>")]);
}

/// A closing of several tokens is known only by its last one, and none of them
/// counts.
#[test]
fn a_closing_of_several_tokens_does_not_count() {
    let model = vocabulary_with(&[("<in>", USER_DEFINED_TOKEN), ("<call>", USER_DEFINED_TOKEN)]);
    let mut marked = following(&model, false, Some(3));
    write(&mut marked, &model, &["<in>", "a", "<", "/", "i", "n"]);
    assert!(marked.limit_is_reached());
    write(&mut marked, &model, &[">"]);
    assert_eq!(marked.place(), MarkedPlace::AfterThinking);
    write(&mut marked, &model, &["c", "<in>", "b"]);
    assert!(!marked.limit_is_reached());
    write(&mut marked, &model, &["c"]);
    assert!(marked.limit_is_reached());
}

/// THK-26: where no call may come, what starts one is text or thinking.
#[test]
fn a_start_of_a_call_that_may_not_come_is_not_followed() {
    let model = vocabulary();
    let calls = CallWords::of(&model, &["<call>".to_string()])
        .expect("a vocabulary")
        .map(Rc::new);
    let asked = AskedOfThinking {
        limit: Some(2),
        calls,
        calls_end_it: true,
        ..AskedOfThinking::default()
    };
    let mut marked = MarkedThinking::new(&model, &side_marks(true), asked).expect("a follower");
    assert_eq!(write(&mut marked, &model, &["<call>"]), MarkedStep::GoesOn);
    assert_eq!(marked.place(), MarkedPlace::Thinking);
    write(&mut marked, &model, &["a"]);
    assert!(marked.limit_is_reached());
}

/// THK-11 and THK-13: after the limit the model may neither think again nor
/// end the answer before it holds text.
#[test]
fn after_the_limit_the_answer_owes_text_and_no_other_thinking_begins() {
    let model = vocabulary();
    let mut marked = following(&model, true, Some(1));
    write(&mut marked, &model, &["a"]);
    let [whole, _] = marked.ways_to_end();
    marked.end_with(whole);
    assert!(marked.sets_the_next_token());
    let closing = marked.next_settled_token().expect("the closing");
    marked.note(&model, closing);
    let (end, opening) = (model.token_eos(), token(&model, "<in>"));
    assert!(!marked.allows(&model, end) && !marked.allows(&model, opening));
    write(&mut marked, &model, &[" "; MOST_SILENT_TOKENS as usize]);
    assert!(!marked.allows(&model, token(&model, " ")));
    assert!(marked.allows(&model, token(&model, "c")));
    write(&mut marked, &model, &["c"]);
    assert!(marked.allows(&model, end) && marked.allows(&model, token(&model, " ")));
    assert!(!marked.allows(&model, opening));
}

#[test]
fn a_long_thinking_is_not_kept() {
    let model = vocabulary();
    let mut marked = following(&model, true, None);
    for _ in 0..1_000 {
        write(&mut marked, &model, &["a"]);
        assert!(marked.tail.text.len() <= "</in>".len());
        assert!(marked.last_tokens.len() <= 1);
    }
}

/// A vocabulary that puts a space into the word after a control token spells
/// the marks in another way than the template, so the engine neither ends such
/// thinking nor holds a form back until it is over.
#[test]
fn thinking_whose_marks_are_spelled_otherwise_is_left_as_it_is() {
    let asked = || AskedOfThinking {
        limit: Some(0),
        ..AskedOfThinking::default()
    };
    for (word, can_be_ended) in [("</in>", true), (" </in>", false)] {
        let model = vocabulary_with(&[("<in>", USER_DEFINED_TOKEN), (word, USER_DEFINED_TOKEN)]);
        let marks = side_marks(true);
        let closing = [token(&model, "</in>")];
        let spelled = is_spelled_as_it_is(&model, "</in>").expect("a vocabulary");
        assert!(spelled || !can_be_ended, "{word:?}");
        let marked = MarkedThinking::new(&model, &marks, asked()).expect("a follower");
        assert_eq!(marked.limit_is_reached(), spelled, "{word:?} {closing:?}");
        let form = marked.held_to_a_form(&model, &marks).expect("a follower");
        assert_eq!(form.is_some(), spelled, "{word:?}");
    }
}

//! The start of a call, followed token by token (specs/0190, THK-7).

use super::*;
use crate::small_models::{vocabulary_with, USER_DEFINED_TOKEN};

fn vocabulary() -> LmModel {
    vocabulary_with(&[
        ("<call>", USER_DEFINED_TOKEN),
        ("|mark|", USER_DEFINED_TOKEN),
        ("x<", USER_DEFINED_TOKEN),
    ])
}

fn token(model: &LmModel, text: &str) -> LmToken {
    (0..model.n_vocab())
        .rev()
        .map(LmToken)
        .find(|token| token_text(model, *token) == text.as_bytes())
        .unwrap_or_else(|| panic!("no token is {text:?}"))
}

/// The texts of the tokens a call is started with, and how many tokens it
/// took to get there.
fn started(words: &[&str], written: &[&str]) -> Option<(usize, Vec<String>)> {
    let model = vocabulary();
    let words: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
    let starts = CallWords::of(&model, &words)
        .expect("a vocabulary")
        .expect("a start");
    let mut watch = CallStartWatch::new(Rc::new(starts));
    written.iter().enumerate().find_map(|(index, text)| {
        let tokens = watch.note(&model, token(&model, text))?;
        let texts = tokens
            .iter()
            .map(|token| String::from_utf8(token_text(&model, *token)).expect("text"))
            .collect();
        Some((index + 1, texts))
    })
}

fn at(count: usize, texts: &[&str]) -> Option<(usize, Vec<String>)> {
    Some((
        count,
        texts.iter().map(|text| (*text).to_string()).collect(),
    ))
}

#[test]
fn a_start_of_one_token_is_that_token_and_no_text_that_spells_it() {
    assert_eq!(started(&["<call>\n"], &["a", "<call>"]), at(2, &["<call>"]));
    let spelled = ["<", "c", "a", "l", "l", ">"];
    assert_eq!(started(&["<call>"], &spelled), None);
}

#[test]
fn a_start_of_several_tokens_is_found_when_its_last_one_comes() {
    let word = ["<|mark|go>"];
    let written = ["a", "<", "|mark|", "g", "o", ">", "b"];
    assert_eq!(
        started(&word, &written),
        at(6, &["<", "|mark|", "g", "o", ">"])
    );
    // It may begin inside a token.
    let inside = ["x<", "|mark|", "g", "o", ">"];
    assert_eq!(started(&word, &inside), at(5, &inside));
    // A start that is broken off can begin again.
    let twice = ["<", "|mark|", "<", "|mark|", "g", "o", ">"];
    assert_eq!(started(&word, &twice), at(7, &twice[2..]));
    assert_eq!(started(&word, &["<", "|mark|", "g", "x", "o", ">"]), None);
}

/// Nothing grows with the length of the thinking.
#[test]
fn only_as_much_is_kept_as_a_start_can_take() {
    let model = vocabulary();
    let starts = CallWords::of(&model, &["<|mark|go>".to_string()])
        .expect("a vocabulary")
        .expect("a start");
    let mut watch = CallStartWatch::new(Rc::new(starts));
    for _ in 0..1_000 {
        assert_eq!(watch.note(&model, token(&model, "a")), None);
        assert!(watch.recent.len() <= "<|mark|go>".len());
    }
}

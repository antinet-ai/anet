//! Refused starts of a call, by scripted choices (specs/0170, TCL-16 to
//! TCL-19), without a model's own choices.

use super::*;
use crate::llm::Model;
use crate::reasoning_split::{AnswerContent, ReasoningReader, TokenPlace};
use crate::small_models::{model_with_tokens, CONTROL_TOKEN, NORMAL_TOKEN, USER_DEFINED_TOKEN};

/// What closes a header with a call and opens the final message.
const CLOSING: &str = "<|message|><|end|><|start|>assistant<|channel|>final<|message|>";
const ANALYSIS: [&str; 6] = [
    "<|channel|>",
    "analysis",
    "<|message|>",
    "W",
    "<|end|>",
    "<|start|>",
];
const PREAMBLE: [&str; 6] = [
    "<|channel|>",
    "commentary",
    "<|message|>",
    "W",
    "<|end|>",
    "<|start|>",
];
const FINAL: [&str; 3] = ["<|channel|>", "final", "<|message|>"];

fn channel_model() -> Arc<Model> {
    let markers = [
        "<|start|>",
        "<|channel|>",
        "<|message|>",
        "<|end|>",
        "<|return|>",
        "<|call|>",
        "<|constrain|>",
    ];
    let words = [
        "assistant",
        "analysis",
        "commentary",
        "final",
        "json",
        " to",
        " to=",
        "=functions",
        " to=functions.read",
        " to=assistant",
        "as",
    ];
    let tokens: Vec<(&str, i32)> = markers
        .iter()
        .map(|text| (*text, CONTROL_TOKEN))
        .chain(words.iter().map(|text| (*text, NORMAL_TOKEN)))
        .collect();
    model_with_tokens(&tokens)
}

/// The closing tokens as GPT-OSS's vocabulary writes them. The small one puts
/// a space before each word that follows a marker.
fn without_spaces(written: &str) -> String {
    written.replace(' ', "")
}

/// The token whose whole text is `text`.
fn token(model: &LmModel, text: &str) -> LmToken {
    (0..model.n_vocab())
        .rev()
        .map(LmToken)
        .find(|token| written_text(model, *token) == text)
        .unwrap_or_else(|| panic!("no token is {text:?}"))
}

/// An answer whose tokens the test chooses, each as a list the model would
/// go down if the tokens before it were taken away.
struct Scripted<'model> {
    model: &'model LmModel,
    rule: RefusedCalls,
    reader: ReasoningReader,
    written: String,
    answer: String,
    reasoning: String,
    ended: bool,
}

impl<'model> Scripted<'model> {
    fn new(model: &'model LmModel, starts: CallStarts, reader: ReasoningReader) -> Self {
        Self {
            model,
            rule: RefusedCalls::new(Arc::new(starts), reader.is_in_thinking_block()),
            reader,
            written: String::new(),
            answer: String::new(),
            reasoning: String::new(),
            ended: false,
        }
    }

    fn in_channels(model: &'model Model) -> Self {
        let model = &model.language_model;
        let format = ReasoningFormat::of(model, CHANNEL_TEXT, None).expect("a vocabulary");
        let starts = CallStarts::of(model, format, None)
            .expect("a vocabulary")
            .expect("the format starts calls");
        let reader = ReasoningReader::for_prompt(model, format, AnswerContent::Text, &[]);
        Self::new(model, starts, reader)
    }

    fn in_think_blocks(model: &'model Model, prompt_opened_the_block: bool) -> Self {
        let model = &model.language_model;
        let markers = ThinkingMarkers::of(model)
            .expect("a vocabulary")
            .expect("markers");
        let starts = CallStarts::Tokens {
            starts: vec![token(model, "<tool_call>")],
            thinking: Some(markers),
        };
        let tail: &[LmToken] = if prompt_opened_the_block {
            &[markers.open()]
        } else {
            &[]
        };
        let format = Some(ReasoningFormat::Think(markers));
        let reader = ReasoningReader::for_prompt(model, format, AnswerContent::Text, tail);
        Self::new(model, starts, reader)
    }

    fn write(&mut self, token: LmToken, is_closing: bool) {
        assert!(!self.ended, "written after the end");
        let written = written_text(self.model, token);
        self.written.push_str(&written);
        if self.model.is_eog_token(token) {
            self.ended = true;
            return;
        }
        let kind = self.reader.kind_of(token);
        let place = if is_closing {
            self.reader.read_closing_token(kind)
        } else {
            self.reader.read(kind, &written).expect("a readable answer")
        };
        match place {
            TokenPlace::Answer => self.answer.push_str(&written),
            TokenPlace::Reasoning => self.reasoning.push_str(&written),
            TokenPlace::Hidden | TokenPlace::Call => {}
        }
    }

    /// Writes what comes of the first of `preferences` the rule lets stand,
    /// and the closing tokens that follow it.
    fn choose(&mut self, preferences: &[&str]) {
        let tokens: Vec<LmToken> = preferences
            .iter()
            .map(|text| token(self.model, text))
            .collect();
        let mut choice = tokens[0];
        for _ in 0..=tokens.len() {
            match self.rule.judge(self.model, choice) {
                Verdict::ChooseAgain => {
                    choice = *tokens
                        .iter()
                        .find(|token| self.rule.allows(self.model, **token))
                        .expect("one of the preferences is allowed");
                    continue;
                }
                Verdict::MessageClosed(first) => {
                    self.write(first, true);
                    while let Some(token) = self.rule.next_closing_token() {
                        self.write(token, true);
                    }
                    return;
                }
                Verdict::Stands => {}
                Verdict::Replaced(replacement) => choice = replacement,
            }
            self.rule.note(self.model, choice);
            self.write(choice, false);
            return;
        }
        panic!("the rule never settled on a token");
    }

    fn choose_each(&mut self, choices: &[&str]) {
        for choice in choices {
            self.choose(&[choice]);
        }
    }
}

/// What the header of a call may look like, up to the token that makes it
/// one.
const CALL_HEADERS: &[&[&str]] = &[
    &[" to=functions.read"],
    &[" to", "=functions"],
    &[" to=", "f"],
    &[" to=", "as", "k"],
    &[" to=assistant", "s"],
    &[" to=", "<|channel|>"],
    &[" to=", " "],
    &[" to=", "<|message|>"],
    &["<|channel|>", "analysis", " to", "=functions"],
    &["<|channel|>", "commentary", " to=functions.read"],
    &["<|channel|>", "final", " to=", "f"],
    &[
        "<|channel|>",
        "commentary",
        " ",
        "<|constrain|>",
        "json",
        " to=",
        "f",
    ],
    &[
        "<|channel|>",
        "commentary",
        "<|channel|>",
        "analysis",
        " to=functions.read",
    ],
    &["<|call|>"],
    &["<|channel|>", "<|call|>"],
    &["<|channel|>", "analysis", "<|call|>"],
    &[" to", "<|call|>"],
];

#[test]
fn a_call_in_a_header_is_closed_and_the_final_message_opened() {
    let model = channel_model();
    let befores: [&[&str]; 3] = [&[], &ANALYSIS, &PREAMBLE];
    for before in befores {
        for header in CALL_HEADERS {
            let mut answer = Scripted::in_channels(&model);
            answer.choose_each(before);
            if !before.is_empty() {
                answer.choose(&["assistant"]);
            }
            let shown_before = answer.answer.clone();
            let (refused, kept) = header.split_last().expect("a header");
            answer.choose_each(kept);
            assert_eq!(answer.rule.refused(), 0, "{header:?}");
            let written_before = answer.written.clone();
            answer.choose(&[refused]);

            assert_eq!(answer.rule.refused(), 1, "{header:?}");
            assert_eq!(
                answer
                    .written
                    .strip_prefix(&written_before)
                    .map(without_spaces),
                Some(CLOSING.to_string()),
                "{header:?} after {before:?}"
            );
            assert_eq!(answer.answer, shown_before, "{header:?}");
            answer.choose_each(&["T", "<|return|>"]);
            assert_eq!(answer.answer, format!("{shown_before}T"), "{header:?}");
            assert!(answer.ended);
        }
    }
}

#[test]
fn a_call_token_in_or_between_messages_is_closed_from_there() {
    let model = channel_model();
    let from_a_message = CLOSING.strip_prefix("<|message|>").unwrap();
    let between_messages = from_a_message.strip_prefix("<|end|>").unwrap();
    for (before, closing) in [
        (&ANALYSIS[..4], from_a_message),
        (&PREAMBLE[..4], from_a_message),
        (&FINAL[..], from_a_message),
        (&ANALYSIS[..5], between_messages),
        (&PREAMBLE[..5], between_messages),
    ] {
        let mut answer = Scripted::in_channels(&model);
        answer.choose_each(before);
        let written_before = answer.written.clone();
        let shown_before = answer.answer.clone();
        answer.choose(&["<|call|>"]);
        assert_eq!(
            answer
                .written
                .strip_prefix(&written_before)
                .map(without_spaces),
            Some(closing.to_string()),
            "{before:?}"
        );
        assert_eq!(answer.answer, shown_before, "{before:?}");
        answer.choose_each(&["T", "<|return|>"]);
        assert_eq!(answer.answer, format!("{shown_before}T"), "{before:?}");
    }
}

/// Without the token that ends a call the runtime ends the answer at the end
/// of a message, so nothing could be written after it.
#[test]
fn a_format_whose_messages_end_the_answer_has_no_rule() {
    let model = model_with_tokens(&[
        ("<|start|>", USER_DEFINED_TOKEN),
        ("<|channel|>", USER_DEFINED_TOKEN),
        ("<|message|>", USER_DEFINED_TOKEN),
        ("<|end|>", CONTROL_TOKEN),
        ("<|return|>", CONTROL_TOKEN),
    ]);
    let model = &model.language_model;
    let format = ReasoningFormat::of(model, CHANNEL_TEXT, None).expect("a vocabulary");
    assert!(format.is_some());
    assert_eq!(CallStarts::of(model, format, None), Ok(None));
}

#[test]
fn reasoning_closed_by_the_rule_is_counted_with_its_markers() {
    let model = channel_model();
    let mut closed_by_the_model = Scripted::in_channels(&model);
    closed_by_the_model.choose_each(&ANALYSIS[..5]);
    let mut closed_by_the_rule = Scripted::in_channels(&model);
    closed_by_the_rule.choose_each(&ANALYSIS[..4]);
    closed_by_the_rule.choose(&["<|call|>"]);
    assert_eq!(closed_by_the_rule.reasoning, "W");
    assert_eq!(
        closed_by_the_rule.reader.reasoning_tokens(),
        closed_by_the_model.reader.reasoning_tokens()
    );
}

#[test]
fn nothing_ends_the_final_message_before_it_has_text() {
    let model = channel_model();
    let mut answer = Scripted::in_channels(&model);
    answer.choose(&[" to=functions.read"]);
    let markers = [
        "<|call|>",
        "<|end|>",
        "<|return|>",
        "<|start|>",
        "<|channel|>",
        "<|message|>",
        "<|constrain|>",
    ];
    for marker in markers {
        answer.choose(&[marker, " "]);
    }
    for _ in 0..9 {
        answer.choose(&["<|call|>", " "]);
    }
    assert_eq!(answer.answer.trim(), "");
    assert_eq!(answer.answer.len(), markers.len() + 9);
    answer.choose(&[" ", "<|return|>", "T"]);
    assert_eq!(
        answer.answer.trim(),
        "T",
        "16 tokens of white space are enough"
    );
    answer.choose_each(&[" ", "<|return|>"]);
    assert!(answer.ended);
    assert_eq!(answer.rule.refused(), 11);
}

#[test]
fn a_call_after_the_final_text_ends_the_answer() {
    let model = channel_model();
    for call in [
        &[" to=functions.read"][..],
        &["<|channel|>", "commentary", " to=", "f"],
    ] {
        let mut answer = Scripted::in_channels(&model);
        answer.choose_each(&FINAL);
        answer.choose_each(&["T", "<|end|>", "<|start|>", "assistant"]);
        answer.choose_each(call);
        assert!(answer.ended, "{call:?}");
        assert!(answer.written.ends_with("<|return|>"), "{}", answer.written);
        assert_eq!(answer.answer, "T");
        assert_eq!(answer.rule.refused(), 1);
    }
    let mut answer = Scripted::in_channels(&model);
    answer.choose_each(&FINAL);
    answer.choose_each(&["T", "<|call|>"]);
    assert!(answer.ended);
    assert_eq!(answer.rule.refused(), 0);
}

#[test]
fn what_is_no_call_in_the_channel_format_is_left_alone() {
    let model = channel_model();
    for choices in [
        &[
            "<|channel|>",
            "commentary",
            " to=assistant",
            "<|channel|>",
            "final",
            "<|message|>",
            "T",
        ][..],
        &[
            "<|channel|>",
            "commentary",
            " to=",
            "as",
            "s",
            "i",
            "s",
            "t",
            "a",
            "n",
            "t",
            "<|channel|>",
            "final",
            "<|message|>",
            "T",
        ],
        &[
            "<|channel|>",
            "analysis",
            "<|message|>",
            " to=functions.read",
            "<|end|>",
            "<|start|>",
            "assistant",
            "<|channel|>",
            "final",
            "<|message|>",
            " to=functions.read",
        ],
        &[
            "<|channel|>",
            "commentary",
            "<|message|>",
            " to",
            "=functions",
            "<|end|>",
        ],
        &["<|channel|>", "final", "<|message|>", " ", "<|return|>"],
        &["<|channel|>", "analysis", "<|return|>"],
    ] {
        let mut answer = Scripted::in_channels(&model);
        answer.choose_each(choices);
        assert_eq!(answer.written, choices.concat());
        assert_eq!(answer.rule.refused(), 0, "{choices:?}");
    }
}

#[path = "refused_marker_tests.rs"]
mod marker_tests;

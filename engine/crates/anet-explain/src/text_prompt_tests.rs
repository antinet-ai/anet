use super::*;
use crate::llm::Model;
use crate::small_models::{model_with_tokens, CONTROL_TOKEN, USER_DEFINED_TOKEN};
use crate::test_utils::load_test_model;
use std::sync::Arc;

/// The small models' vocabulary holds single characters and bytes, so the
/// expected tokens can be written as text.
fn spelled(model: &Model, tokens: &[LmToken]) -> Vec<String> {
    tokens
        .iter()
        .map(|token| {
            model
                .language_model
                .token_text(*token)
                .expect("the token has a text")
                .to_string()
        })
        .collect()
}

fn read(model: &Model, prompt: &TextPrompt) -> Result<Vec<String>, TokenizationError> {
    let marks = VocabularyMarks::of(&model.language_model).unwrap();
    let reader = TextPromptReader {
        model: &model.language_model,
        marks: &marks,
    };
    reader.tokens(prompt).map(|tokens| spelled(model, &tokens))
}

fn raw(text: &str) -> TextPrompt {
    TextPrompt::Raw {
        text: text.to_string(),
    }
}

fn around(before: &str, after: &str, format: &str) -> TextPrompt {
    TextPrompt::Around {
        before: before.to_string(),
        after: after.to_string(),
        format: InfillFormat::named(format).unwrap(),
    }
}

fn is_refused(result: Result<Vec<String>, TokenizationError>) -> bool {
    matches!(
        result,
        Err(TokenizationError::Refused(Refusal::ControlTokenInContent))
    )
}

fn model_with(marks: &[&str], token_type: i32) -> Arc<Model> {
    let tokens: Vec<(&str, i32)> = marks.iter().map(|mark| (*mark, token_type)).collect();
    model_with_tokens(&tokens)
}

/// FIM-13, FIM-14 and FIM-16 for one family: the same tokens from both
/// forms, whether its file calls the marks control tokens or not.
fn assert_family(name: &str, marks: [&str; 3], as_an_editor_writes_it: &str) {
    for token_type in [CONTROL_TOKEN, USER_DEFINED_TOKEN] {
        let model = model_with(&marks, token_type);
        let [prefix, suffix, middle] = marks;
        let expected = ["<s>", prefix, "a", "\u{2581}", suffix, "b", middle];
        assert_eq!(read(&model, &around("a ", "b", name)).unwrap(), expected);
        assert_eq!(
            read(&model, &raw(as_an_editor_writes_it)).unwrap(),
            expected
        );
    }
}

#[test]
fn every_family_with_an_infill_format_gives_its_exact_tokens() {
    let bars = ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"];
    let angles = ["<fim_prefix>", "<fim_suffix>", "<fim_middle>"];
    let deepseek = ["<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"];
    let code_llama = ["▁<PRE>", "▁<SUF>", "▁<MID>"];
    let mut tested = Vec::new();
    for (name, marks, written) in [
        (
            "qwen-coder",
            bars,
            "<|fim_prefix|>a <|fim_suffix|>b<|fim_middle|>",
        ),
        (
            "granite-4",
            bars,
            "<|fim_prefix|>a <|fim_suffix|>b<|fim_middle|>",
        ),
        (
            "codegemma",
            bars,
            "<|fim_prefix|>a <|fim_suffix|>b<|fim_middle|>",
        ),
        (
            "starcoder2",
            angles,
            "<fim_prefix>a <fim_suffix>b<fim_middle>",
        ),
        (
            "granite-3.3",
            angles,
            "<fim_prefix>a <fim_suffix>b<fim_middle>",
        ),
        (
            "deepseek-coder",
            deepseek,
            "<｜fim▁begin｜>a <｜fim▁hole｜>b<｜fim▁end｜>",
        ),
        ("code-llama", code_llama, "<PRE> a  <SUF>b <MID>"),
    ] {
        assert_family(name, marks, written);
        tested.push(name);
    }
    assert_eq!(tested, InfillFormat::names());
}

#[test]
fn families_that_read_the_suffix_first_give_their_exact_tokens_from_a_raw_prompt() {
    for (marks, written, expected) in [
        (
            vec!["[SUFFIX]", "[PREFIX]"],
            "[SUFFIX]b[PREFIX]a",
            vec!["<s>", "[SUFFIX]", "b", "[PREFIX]", "a"],
        ),
        (
            vec!["<[fim-suffix]>", "<[fim-prefix]>", "<[fim-middle]>"],
            "<[fim-suffix]>b<[fim-prefix]>a<[fim-middle]>",
            vec![
                "<s>",
                "<[fim-suffix]>",
                "b",
                "<[fim-prefix]>",
                "a",
                "<[fim-middle]>",
            ],
        ),
        (
            vec!["<filename>", "<fim_suffix>", "<fim_prefix>", "<fim_middle>"],
            "<filename>x\n<fim_suffix>b<fim_prefix>a<fim_middle>",
            vec![
                "<s>",
                "<filename>",
                "x",
                "<0x0A>",
                "<fim_suffix>",
                "b",
                "<fim_prefix>",
                "a",
                "<fim_middle>",
            ],
        ),
    ] {
        let model = model_with(&marks, CONTROL_TOKEN);
        assert_eq!(read(&model, &raw(written)).unwrap(), expected);
    }
}

#[test]
fn the_text_around_a_cursor_stays_text_whatever_it_spells() {
    let marks = ["▁<PRE>", "▁<SUF>", "▁<MID>"];
    for token_type in [CONTROL_TOKEN, USER_DEFINED_TOKEN] {
        let model = model_with(&marks, token_type);
        let before = "x ▁<PRE></s>";
        let after = " <MID>";
        let tokens = read(&model, &around(before, after, "code-llama")).unwrap();
        for mark in marks {
            assert_eq!(tokens.iter().filter(|token| *token == mark).count(), 1);
        }
        assert!(!tokens.contains(&"</s>".to_string()));
        let text = tokens[2..tokens.len() - 1].concat();
        assert_eq!(text, "x▁▁<PRE></s>▁<SUF>▁<MID>");
    }
}

#[test]
fn a_mark_of_two_spellings_is_read_from_either() {
    let model = model_with(&["▁<PRE>", "▁<SUF>", "▁<MID>"], CONTROL_TOKEN);
    let expected = ["<s>", "▁<PRE>", "a", "▁<SUF>", "b", "▁<MID>"];
    for written in ["<PRE> a <SUF>b <MID>", "▁<PRE>a▁<SUF>b▁<MID>"] {
        assert_eq!(read(&model, &raw(written)).unwrap(), expected);
    }
}

#[test]
fn a_raw_prompt_with_a_mark_keeps_other_control_tokens_as_text() {
    let model = model_with(
        &["<fim_prefix>", "<fim_suffix>", "<fim_middle>"],
        CONTROL_TOKEN,
    );
    let tokens = read(&model, &raw("</s><fim_prefix><s>")).unwrap();
    assert_eq!(tokens.concat(), "<s>▁</s><fim_prefix><s>");
    assert_eq!(tokens.iter().filter(|token| *token == "<s>").count(), 1);
    assert_eq!(tokens.iter().filter(|token| *token == "</s>").count(), 0);
}

#[test]
fn a_raw_prompt_without_a_mark_is_plain_text_or_refused() {
    let model = model_with(&["<fim_prefix>"], CONTROL_TOKEN);
    assert_eq!(read(&model, &raw("ab")).unwrap(), ["<s>", "▁", "a", "b"]);
    assert!(is_refused(read(&model, &raw("a</s>b"))));
    assert!(is_refused(read(&model, &raw("<s>ab"))));
}

/// The space a vocabulary puts before a text completes the mark here, and no
/// other place of the text spells it.
#[test]
fn a_mark_that_only_the_vocabularys_own_space_completes_stays_text() {
    const NORMAL_TOKEN: i32 = 1;
    let merged = ["▁<", "▁<P", "▁<PR", "▁<PRE", "▁<PRE>", "▁<SUF>", "▁<MID>"];
    let model = model_with(&merged, NORMAL_TOKEN);
    let vocabulary = &model.language_model;
    let unread = vocabulary.tokenize("<PRE>a", false, false).unwrap();
    assert_eq!(spelled(&model, &unread), ["▁<PRE>", "a"]);
    let tokens = read(&model, &raw("<PRE>a <SUF>b")).unwrap();
    assert!(!tokens.contains(&"▁<PRE>".to_string()), "{tokens:?}");
    assert_eq!(tokens.concat(), "<s>▁<PRE>a▁<SUF>b");
}

#[test]
fn a_format_whose_mark_the_vocabulary_lacks_is_an_error() {
    let model = model_with(&["<fim_prefix>", "<fim_suffix>"], CONTROL_TOKEN);
    assert!(matches!(
        read(&model, &around("a", "b", "starcoder2")),
        Err(TokenizationError::MarkMissing {
            mark: "<fim_middle>"
        })
    ));
}

/// A published vocabulary whose tokens are whole words.
#[test]
fn a_real_vocabulary_reads_both_forms_as_its_own_tokenizer_does() {
    let model = load_test_model();
    let vocabulary = &model.language_model;
    let written =
        "<|fim_prefix|>def add(a, b):\n    return <|fim_suffix|>\n\nprint(add(1, 2))<|fim_middle|>";
    let expected = vocabulary.tokenize(written, true, true).unwrap();
    let marks = VocabularyMarks::of(vocabulary).unwrap();
    let reader = TextPromptReader {
        model: vocabulary,
        marks: &marks,
    };
    assert_eq!(reader.tokens(&raw(written)).unwrap(), expected);
    let around = around(
        "def add(a, b):\n    return ",
        "\n\nprint(add(1, 2))",
        "qwen-coder",
    );
    assert_eq!(reader.tokens(&around).unwrap(), expected);
    assert!(matches!(
        reader.tokens(&raw("<|im_start|>user\nhi<|im_end|>")),
        Err(TokenizationError::Refused(Refusal::ControlTokenInContent))
    ));
}

#[test]
fn a_prompt_of_nothing_but_marks_is_read_once_through() {
    let model = model_with(
        &["<fim_prefix>", "<fim_suffix>", "<fim_middle>"],
        CONTROL_TOKEN,
    );
    let marks = VocabularyMarks::of(&model.language_model).unwrap();
    let text = "<fim_prefix>".repeat(100_000);
    let started = std::time::Instant::now();
    assert_eq!(marks.pieces(&text).len(), 200_001);
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
}

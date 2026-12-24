use super::*;
use crate::small_model_file::Value;
use crate::small_models::{header_with, CONTROL_TOKEN, USER_DEFINED_TOKEN};

const BARS: [&str; 3] = ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"];
const ANGLES: [&str; 3] = ["<fim_prefix>", "<fim_suffix>", "<fim_middle>"];

fn text(key: &str, value: &str) -> (String, Value) {
    (key.to_string(), Value::Text(value.to_string()))
}

fn facts_of(
    marks: &[&'static str],
    values: Vec<(String, Value)>,
    stated: Option<InfillFormat>,
) -> InfillFacts {
    let tokens: Vec<(&str, i32)> = marks.iter().map(|mark| (*mark, CONTROL_TOKEN)).collect();
    infill_facts(&header_with(&tokens, values), stated)
}

fn format_name(facts: InfillFacts) -> Result<&'static str, CannotFillIn> {
    facts.format.map(InfillFormat::name)
}

#[test]
fn marks_alone_state_no_format() {
    let facts = facts_of(&BARS, vec![text("general.name", "Qwen3 0.6B")], None);
    assert!(facts.holds_marks);
    assert_eq!(format_name(facts), Err(CannotFillIn::NotStated));
}

#[test]
fn a_model_without_marks_has_no_format_whatever_states_one() {
    let named = vec![text("general.name", "Qwen2.5 Coder 7B")];
    let facts = facts_of(&BARS[..2], named, None);
    assert!(!facts.holds_marks);
    assert_eq!(format_name(facts), Err(CannotFillIn::MarksMissing));
    let facts = facts_of(&ANGLES, vec![], InfillFormat::named("qwen-coder"));
    assert!(facts.holds_marks);
    assert_eq!(format_name(facts), Err(CannotFillIn::MarksMissing));
}

#[test]
fn a_file_names_its_family_in_any_of_its_names_and_tags() {
    let tags = Value::Texts(vec!["code".to_string(), "qwen-coder".to_string()]);
    for values in [
        vec![text("general.name", "Qwen2.5 Coder 7B")],
        vec![text("general.basename", "Qwen3-Coder")],
        vec![text("general.base_model.0.name", "Qwen2.5-Coder 1.5B")],
        vec![
            text("general.name", "Models"),
            ("general.tags".to_string(), tags),
        ],
    ] {
        assert_eq!(
            format_name(facts_of(&BARS, values, None)),
            Ok("qwen-coder")
        );
    }
}

#[test]
fn a_family_is_found_as_whole_words_with_the_marks_it_uses() {
    let named = |marks: &[&'static str], name: &str| {
        format_name(facts_of(marks, vec![text("general.name", name)], None))
    };
    assert_eq!(named(&BARS, "Granite 4.0 350M Base"), Ok("granite-4"));
    assert_eq!(named(&ANGLES, "granite-3.3-2b-base"), Ok("granite-3.3"));
    assert_eq!(named(&ANGLES, "Granite 4.0"), Err(CannotFillIn::NotStated));
    assert_eq!(named(&BARS, "Granite 40"), Err(CannotFillIn::NotStated));
    assert_eq!(named(&ANGLES, "StarCoder2 3B"), Ok("starcoder2"));
}

#[test]
fn a_family_that_reads_the_suffix_first_gets_no_format() {
    let facts = facts_of(&ANGLES, vec![text("general.name", "Mellum 4b Base")], None);
    assert!(facts.holds_marks);
    assert_eq!(format_name(facts), Err(CannotFillIn::SuffixFirst));
    let facts = facts_of(
        &["[SUFFIX]", "[PREFIX]"],
        vec![text("general.name", "Codestral 22B v0.1")],
        None,
    );
    assert!(facts.holds_marks);
    assert_eq!(format_name(facts), Err(CannotFillIn::SuffixFirst));
}

#[test]
fn what_the_site_or_the_catalog_states_goes_before_the_files_names() {
    let marks: Vec<(&str, i32)> = BARS
        .iter()
        .chain(&ANGLES)
        .map(|mark| (*mark, USER_DEFINED_TOKEN))
        .collect();
    let header = header_with(&marks, vec![text("general.name", "StarCoder2 3B")]);
    let stated = InfillFormat::named("qwen-coder");
    assert_eq!(infill_facts(&header, stated).format.ok(), stated);
    assert_eq!(
        format_name(infill_facts(&header, None)),
        Ok("starcoder2")
    );
}

#[test]
fn a_format_travels_by_its_name_and_only_known_ones_arrive() {
    let format = InfillFormat::named("code-llama").unwrap();
    let written = serde_json::to_string(&format).unwrap();
    assert_eq!(written, "\"code-llama\"");
    assert_eq!(serde_json::from_str::<InfillFormat>(&written).unwrap(), format);
    for refused in ["\"mellum\"", "\"codestral\"", "\"\"", "3"] {
        assert!(serde_json::from_str::<InfillFormat>(refused).is_err());
    }
}

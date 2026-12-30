//! The marks of published chat templates (specs/0190, THK-1), read from the
//! folder `ANET_TEST_TOOL_TEMPLATES` names, so that no model's own text is
//! copied into the repository.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anet_lm::model::AddBos;

use super::*;
use crate::chat::Message;
use crate::sampler_config::ReasoningEffort;
use crate::small_models::{vocabulary_with, USER_DEFINED_TOKEN};
use crate::template::ChatTemplate;
use crate::token_selection::ThinkingMarkers;

/// The marks in a template: what stands between signs that no prose uses.
pub(crate) fn marks_in(template: &str) -> BTreeSet<String> {
    let mut marks = BTreeSet::new();
    for (open, close) in [('<', '>'), ('[', ']')] {
        for (at, _) in template.match_indices(open) {
            let rest = &template[at..];
            let Some(end) = rest.find(close) else {
                continue;
            };
            let mark = &rest[..=end];
            let is_a_mark = mark.len() > 3
                && mark.len() < 40
                && !mark.contains(char::is_whitespace)
                && !mark[1..].contains(open)
                && !mark.contains(['\'', '"', '=', '{', '%', ':'])
                && (open == '<' || mark.chars().any(|sign| sign.is_ascii_uppercase()));
            if is_a_mark {
                marks.insert(mark.to_string());
            }
        }
    }
    // Hy3 names its model in each mark.
    for word in ["<think:opensource>", "</think:opensource>"] {
        if template.contains("think:opensource") || template.contains(":opensource") {
            marks.insert(word.to_string());
        }
    }
    // K2 Horizon writes the closing from the name of its opening.
    if template.contains("<ifm|think>") {
        for word in ["</ifm|think>", "</ifm|think_fast>", "</ifm|think_faster>"] {
            marks.insert(word.to_string());
        }
    }
    marks
}

/// A vocabulary of single characters and the marks of `template`.
fn vocabulary_of(template: &str) -> LmModel {
    let marks = marks_in(template);
    let tokens: Vec<(&str, i32)> = marks
        .iter()
        .map(|mark| (mark.as_str(), USER_DEFINED_TOKEN))
        .collect();
    vocabulary_with(&tokens)
}

fn format_of(model: &LmModel, template: &str) -> (Option<ThinkingFormat>, ThinkingKind) {
    let markers = ThinkingMarkers::of(model).expect("a vocabulary");
    let known = ReasoningFormat::of(model, template, markers).expect("a vocabulary");
    ThinkingFormat::of(model, template, "<s>", "</s>", known)
}

/// What a template should be read as.
#[derive(Debug, PartialEq, Eq)]
struct Expected {
    kind: ThinkingKind,
    /// What the model writes to begin its thinking, what ends it, and what
    /// leads to the answer, with thinking switched on.
    marks: Option<(String, String, String)>,
}

fn marked(opening: &str, closing: &str, bridge: &str) -> Expected {
    Expected {
        kind: ThinkingKind::MarksOfItsOwn,
        marks: Some((opening.into(), closing.into(), bridge.into())),
    }
}

/// Written by hand from the templates. Those not named here are read as
/// before.
fn expected_marks() -> BTreeMap<&'static str, Expected> {
    let cannot_be_read = || Expected {
        kind: ThinkingKind::CannotBeRead,
        marks: None,
    };
    let messages_with_recipients = || {
        marked(
            " to=self<|message|>",
            "<|eom|>",
            "<|start|>assistant to=user<|message|>",
        )
    };
    BTreeMap::from([
        (
            "ByteDance-Seed-OSS",
            marked("<seed:think>", "</seed:think>", "\n"),
        ),
        (
            "Cohere2MoE",
            marked("", "<|END_THINKING|>", "<|START_TEXT|>"),
        ),
        ("IFM-K2-Horizon", marked("", "</ifm|think>", "")),
        (
            "Kimi-K3",
            marked("", "<|close|>think<|sep|>", "<|open|>response<|sep|>"),
        ),
        ("MiniMax-M3", marked("<mm:think>", "</mm:think>", "")),
        (
            "google-gemma-4-31B-it",
            marked("<|channel>thought\n", "<channel|>", ""),
        ),
        (
            "mistralai-Ministral-3-14B-Reasoning-2512",
            marked("[THINK]", "[/THINK]", ""),
        ),
        (
            "unsloth-mistral-Devstral-Small-2507",
            marked("[THINK]", "[/THINK]", ""),
        ),
        ("muse-glimmer", messages_with_recipients()),
        ("muse-spark", messages_with_recipients()),
        ("Apriel-1.6-15b-Thinker-fixed", cannot_be_read()),
        (
            "CohereForAI-c4ai-command-r7b-12-2024-tool_use",
            cannot_be_read(),
        ),
    ])
}

/// The opening the engine finds after a prompt it renders itself.
fn opening_after_our_prompt(
    model: &LmModel,
    format: &ThinkingFormat,
    template: &str,
    thinks: Option<bool>,
    effort: Option<ReasoningEffort>,
) -> Option<FramedThinking> {
    let variables = thinks.map(|on| HashMap::from([(THINKING_VARIABLE.to_string(), on)]));
    let settings = TemplateSettings {
        variables: variables.as_ref(),
        reasoning_effort: effort.map(ReasoningEffort::word),
        ..TemplateSettings::none()
    };
    let prompt = ChatTemplate::new(template, "<s>", "</s>")
        .expect("the template compiles")
        .render(&[Message::new_user("Hello".to_string())], &settings)
        .expect("the conversation is rendered");
    let tokens = model
        .str_to_token(&prompt, AddBos::Never)
        .expect("the prompt's tokens");
    format.for_prompt(model, &settings, &tokens)
}

pub(crate) fn published_template(name: &str) -> String {
    let folder = std::env::var_os("ANET_TEST_TOOL_TEMPLATES")
        .expect("Set ANET_TEST_TOOL_TEMPLATES to a folder of .jinja files");
    std::fs::read_to_string(std::path::Path::new(&folder).join(format!("{name}.jinja")))
        .expect("the template")
}

#[test]
#[ignore = "needs a folder of chat templates"]
fn the_marks_of_published_templates_are_learned() {
    for (name, expected) in expected_marks() {
        let template = published_template(name);
        let model = vocabulary_of(&template);
        let (format, kind) = format_of(&model, &template);
        let marks = format.map(|format| {
            for thinks in [None, Some(false)] {
                let opening = opening_after_our_prompt(&model, &format, &template, thinks, None);
                assert!(opening.is_some(), "{name}, thinking {thinks:?}");
            }
            opening_after_our_prompt(&model, &format, &template, Some(true), None)
                .expect("an opening the library knows")
                .marks
                .as_texts()
        });
        assert_eq!(Expected { kind, marks }, expected, "{name}");
    }
}

/// Every other published template is read as it was before.
#[test]
#[ignore = "needs a folder of chat templates"]
fn no_other_published_template_is_read_in_a_new_way() {
    /// Their vocabularies hold `<think>`, which their templates do not name.
    const NAMED_BY_THE_LIBRARY_ALONE: [&str; 4] = [
        "Kimi-K2-Instruct",
        "moonshotai-Kimi-K2",
        "LFM2-8B-A1B",
        "LFM2.5-Instruct",
    ];
    let folder = std::env::var_os("ANET_TEST_TOOL_TEMPLATES")
        .expect("Set ANET_TEST_TOOL_TEMPLATES to a folder of .jinja files");
    let expected = expected_marks();
    let mut read = 0;
    for entry in std::fs::read_dir(folder).expect("the folder") {
        let path = entry.expect("a file").path();
        let name = path
            .file_stem()
            .expect("a name")
            .to_string_lossy()
            .into_owned();
        let is_known = expected.contains_key(name.as_str())
            || NAMED_BY_THE_LIBRARY_ALONE.contains(&name.as_str())
            || name == "tencent-Hy3";
        if path
            .extension()
            .is_none_or(|extension| extension != "jinja")
            || is_known
            || name.starts_with('.')
        {
            continue;
        }
        let template = std::fs::read_to_string(&path).expect("the template");
        let (format, kind) = format_of(&vocabulary_of(&template), &template);
        assert!(format.is_none(), "{name}: {kind:?}");
        assert_ne!(kind, ThinkingKind::CannotBeRead, "{name}");
        read += 1;
    }
    assert!(read > 50, "only {read} templates");
}

/// The prompt of this family opens the thinking only for some efforts, and
/// closes it for a request that names none.
#[test]
#[ignore = "needs a folder of chat templates"]
fn the_effort_decides_whether_a_prompt_opens_the_thinking() {
    let template = published_template("tencent-Hy3");
    let model = vocabulary_of(&template);
    let format = format_of(&model, &template).0.expect("marks of its own");
    let opening = |effort| {
        opening_after_our_prompt(&model, &format, &template, None, effort)
            .expect("an opening the library knows")
            .marks
    };
    assert!(opening(None).prompt_closes_thinking);
    for effort in [ReasoningEffort::Low, ReasoningEffort::High] {
        let marks = opening(Some(effort));
        assert!(!marks.prompt_closes_thinking, "{effort:?}: {marks:?}");
        assert!(marks.prompt_opens_thinking, "{effort:?}: {marks:?}");
    }
}

/// One mark for each effort.
#[test]
#[ignore = "needs a folder of chat templates"]
fn the_effort_can_change_the_marks() {
    let template = published_template("IFM-K2-Horizon");
    let model = vocabulary_of(&template);
    let format = format_of(&model, &template).0.expect("marks of its own");
    for (effort, closing) in [
        (ReasoningEffort::Low, "</ifm|think_faster>"),
        (ReasoningEffort::Medium, "</ifm|think_fast>"),
        (ReasoningEffort::High, "</ifm|think>"),
    ] {
        let framed = opening_after_our_prompt(&model, &format, &template, None, Some(effort))
            .expect("an opening the library knows");
        assert_eq!(framed.marks.as_texts().1, closing, "{effort:?}");
    }
}

/// A caller or a site can switch a template to an opening after which the
/// model answers at once.
#[test]
#[ignore = "needs a folder of chat templates"]
fn a_prompt_that_already_opened_the_answer_is_no_unknown_one() {
    let template = published_template("Kimi-K3");
    let model = vocabulary_of(&template);
    let format = format_of(&model, &template).0.expect("marks of its own");
    let variables = HashMap::from([("thinking".to_string(), false)]);
    let settings = TemplateSettings {
        variables: Some(&variables),
        ..TemplateSettings::none()
    };
    let prompt = ChatTemplate::new(&template, "<s>", "</s>")
        .expect("the template compiles")
        .render(&[Message::new_user("Hello".to_string())], &settings)
        .expect("the conversation is rendered");
    let tokens = model.str_to_token(&prompt, AddBos::Never).expect("tokens");
    let Some(framed) = format.for_prompt(&model, &settings, &tokens) else {
        panic!("{prompt:?}");
    };
    assert!(framed.marks.prompt_closes_thinking);
}

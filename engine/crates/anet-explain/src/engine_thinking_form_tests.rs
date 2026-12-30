//! Answers held to a form by models that think between marks of their own or
//! in channel messages (specs/0190, THK-14 to THK-19), on small models whose
//! every token the test chooses.

use std::collections::HashMap;
use std::num::NonZeroU32;

use serde_json::json;

use super::drafter_harness::FIRST;
use super::framed_thinking_tests::Kind;
use super::thinking_limit_tests::{every_kind, model_of};
use super::written_answers::*;
use crate::chat::CompletionRequest;
use crate::framed_thinking::tests::{marks_in, published_template};
use crate::grammar_engine::GrammarSource;
use crate::llm::Model;
use crate::sampler_config::SamplerConfig;
use crate::small_models::{model_with_tokens_and_template, USER_DEFINED_TOKEN};

const FORM: &str = "{\"word\": \"oak\"}";

fn schema() -> GrammarSource {
    GrammarSource::JsonSchema(json!({
        "type": "object",
        "properties": { "word": { "type": "string" } },
        "required": ["word"],
        "additionalProperties": false
    }))
}

fn in_the_form(sampler_config: SamplerConfig, most_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        sampler_config: sampler_config.with_grammar(schema()),
        ..asked(most_tokens)
    }
}

fn free() -> SamplerConfig {
    SamplerConfig::greedy().keeping_room_to_answer()
}

/// `text` of a kind with the form in place of its answer.
fn with_the_form(text: &str) -> String {
    text.replace("It is 4.", FORM)
}

/// The kind's text up to its thought, and from the thought's end up to the
/// answer.
fn around_the_thought(kind: &Kind) -> (&'static str, &'static str) {
    let (before, after) = kind.thinks.split_once("two and two").expect("the thought");
    (before, after.strip_suffix("It is 4.").expect("the answer"))
}

fn count(model: &Model, text: &str) -> usize {
    tokens_of(&model.language_model, text).len()
}

/// THK-14 and THK-15: a model thinks before the form or goes to it at once.
#[test]
fn a_form_begins_after_the_thinking() {
    for kind in every_kind() {
        let model = model_of(kind.template);
        let written = whole(&with_the_form(kind.thinks));
        for sampler_config in [free(), SamplerConfig::greedy()] {
            let answer = received(&model, in_the_form(sampler_config, 200), &written);
            assert_eq!(answer.reasoning, "two and two", "{}: {answer:?}", kind.name);
            assert_eq!(
                answer.end,
                Some(Ok(FORM.to_string())),
                "{}: {answer:?}",
                kind.name
            );
        }
        let written = whole(&with_the_form(kind.answers_at_once));
        let answer = received(&model, in_the_form(free(), 200), &written);
        assert_eq!(answer.reasoning, "", "{}: {answer:?}", kind.name);
        assert_eq!(answer.text, FORM, "{}: {answer:?}", kind.name);
    }
}

/// THK-14: whatever the model would rather write, the text after its thinking
/// fits, and the grammar moves through the tokens of the form alone.
#[test]
fn the_grammar_counts_the_tokens_of_the_form_alone() {
    for kind in every_kind() {
        let model = model_of(kind.template);
        let language_model = &model.language_model;
        let mut engine = engine_of(&model);
        let mut output = engine.submit_request(FIRST, in_the_form(free(), 200));
        let tokens = tokens_of(language_model, &whole(&with_the_form(kind.thinks)));
        let mut advances = 0;
        for token in tokens {
            let Some(active) = engine.thread.active.get_mut(&FIRST) else {
                break;
            };
            active
                .token_selector
                .replace_chain(always(language_model, token));
            engine.thread.step();
            if let Some(active) = engine.thread.active.get(&FIRST) {
                advances = active.token_selector.counts().grammar_advances;
            }
        }
        while output.try_recv().is_ok() {}
        assert_eq!(advances, count(&model, FORM) as u64, "{}", kind.name);
    }
}

/// THK-16: every way to switch thinking off leads straight to the form,
/// whatever the model would rather do.
#[test]
fn a_form_without_thinking_begins_at_once() {
    let off = Some(HashMap::from([("enable_thinking".to_string(), false)]));
    for kind in every_kind() {
        let model = model_of(kind.template);
        for (budget, variables) in [(Some(0), None), (None, off.clone())] {
            let mut request = in_the_form(free(), 200);
            request.sampler_config.thinking_budget = budget;
            request.template_variables = variables;
            let way = kind.answers_at_once.strip_suffix("It is 4.").expect("it");
            let written = ["z".repeat(count(&model, way)), FORM.to_string()].concat();
            let answer = received(&model, request, &whole(&written));
            assert_eq!(answer.reasoning, "", "{}: {answer:?}", kind.name);
            assert_eq!(answer.text, FORM, "{}: {answer:?}", kind.name);
        }
    }
}

/// THK-11 and THK-17: a limit, an end of the answer and a mark that has no
/// place there each end the thinking, and the form follows.
#[test]
fn what_ends_the_thinking_leads_to_the_form() {
    for kind in every_kind() {
        let model = model_of(kind.template);
        let (opening, way) = around_the_thought(&kind);
        let after_the_first = |first: &str| {
            let rest = count(&model, way) - 1;
            [first, &"z".repeat(rest)].concat()
        };
        for instead in ["z", "</s>", "<|user|>", "<|stop|>"] {
            let limit = if instead == "z" { 3 } else { 100 };
            let sampler_config = SamplerConfig::greedy().with_thinking_budget(limit);
            let written = [opening, "two", &after_the_first(instead), FORM].concat();
            let answer = received(&model, in_the_form(sampler_config, 300), &whole(&written));
            let context = format!("{}, {instead}: {answer:?}", kind.name);
            assert_eq!(answer.reasoning, "two", "{context}");
            assert_eq!(answer.end, Some(Ok(FORM.to_string())), "{context}");
        }
    }
}

/// THK-18: some marks are tokens with ordinary text, which a grammar takes for
/// the text of a string.
#[test]
fn no_mark_stands_inside_the_form() {
    for kind in every_kind() {
        let model = model_of(kind.template);
        let written = with_the_form(kind.thinks).replace("oak", "o<reason>k");
        for sampler_config in [
            free(),
            // This one asks the grammar before it asks the model.
            SamplerConfig {
                top_k: Some(400),
                draw: crate::sampler_config::TokenDraw::Random,
                ..free()
            },
        ] {
            let answer = received(&model, in_the_form(sampler_config, 300), &whole(&written));
            let is_a_mark_here = kind.template.contains("<reason>");
            assert_eq!(
                answer.text.contains("<reason>"),
                !is_a_mark_here,
                "{}: {answer:?}",
                kind.name
            );
            assert_eq!(answer.reasoning, "two and two", "{}: {answer:?}", kind.name);
        }
    }
}

/// THK-19: wherever the answer is cut, it holds the beginning of the thinking
/// and of the form and no mark.
#[test]
fn an_answer_cut_before_its_form_is_empty() {
    for kind in every_kind() {
        let model = model_of(kind.template);
        let written = with_the_form(kind.thinks);
        let all = count(&model, &written) as u32;
        for limit in 1..all {
            let request = CompletionRequest {
                max_response_tokens: NonZeroU32::new(limit),
                ..in_the_form(SamplerConfig::greedy(), limit)
            };
            let cut = received(&model, request, &written);
            let context = format!("{} cut after {limit}: {cut:?}", kind.name);
            assert!("two and two".starts_with(&cut.reasoning), "{context}");
            assert!(FORM.starts_with(&cut.text), "{context}");
            assert_eq!(cut.end, Some(Ok(cut.text.clone())), "{context}");
            assert_eq!(cut.tokens, limit, "{context}");
        }
    }
}

/// The published formats that mark thinking in ways of their own or in channel
/// messages, each with thinking and switched off.
#[test]
#[ignore = "needs a folder of chat templates"]
fn published_formats_think_before_their_form() {
    for name in [
        "ByteDance-Seed-OSS",
        "Cohere2MoE",
        "IFM-K2-Horizon",
        "Kimi-K3",
        "MiniMax-M3",
        "google-gemma-4-31B-it",
        "mistralai-Ministral-3-14B-Reasoning-2512",
        "muse-glimmer",
        "muse-spark",
        "openai-gpt-oss-120b",
    ] {
        let template = published_template(name);
        let marks = marks_in(&template);
        let tokens: Vec<(&str, i32)> = marks
            .iter()
            .map(|mark| (mark.as_str(), USER_DEFINED_TOKEN))
            .collect();
        let model = model_with_tokens_and_template(&tokens, &template);
        let marks = {
            let engine = engine_of(&model);
            let format = engine.thread.thinking_format.as_ref();
            let format = format.or(engine.thread.channel_marks.as_ref());
            let settings = crate::template::TemplateSettings::none();
            let format = format.unwrap_or_else(|| panic!("{name}: no marks"));
            let framed = format.first_opening(&model.language_model, &settings);
            framed.expect("an opening").marks
        };
        for thinks in [true, false] {
            let request = CompletionRequest {
                template_variables: Some(HashMap::from([("enable_thinking".to_string(), thinks)])),
                ..in_the_form(free(), 300)
            };
            let way = [marks.closing().text(), marks.bridge()].concat();
            let opening = marks.opening_by_the_model().text();
            let written = if thinks {
                [opening, "I add.", &way, FORM].concat()
            } else {
                FORM.to_string()
            };
            let answer = received(&model, request, &whole(&written));
            let context = format!("{name}, thinks {thinks}: {answer:?}");
            assert_eq!(
                answer.reasoning.trim(),
                if thinks { "I add." } else { "" },
                "{context}"
            );
            let Some(Ok(text)) = &answer.end else {
                panic!("{context}");
            };
            assert!(text.starts_with('{'), "{context}");
            // Where the engine closes what the prompt opened, the model's own
            // choices no longer stand where the test put them.
            if thinks {
                // Beside a mark of Gemma 4 the runtime takes this token for
                // ordinary text, though the small model ends with it.
                let form = text.trim_end_matches("</s>");
                assert_eq!(form, FORM, "{context}");
            }
        }
    }
}

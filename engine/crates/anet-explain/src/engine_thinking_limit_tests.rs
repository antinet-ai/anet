//! Limits on thinking between marks of the model's own and in channel
//! messages, and thinking that is switched off (specs/0190, THK-10 to
//! THK-13), on small models whose every token the test chooses.

use std::collections::HashMap;
use std::sync::Arc;

use anet_lm::token::LmToken;
use serde_json::json;

use super::calls_in_thinking_tests::{MARKS as SECTION_MARKS, SECTIONS};
use super::drafter_harness::FIRST;
use super::framed_thinking_tests::{Kind, KINDS, MARKS};
use super::written_answers::*;
use crate::chat::CompletionRequest;
use crate::framed_thinking::tests::{marks_in, published_template};
use crate::llm::Model;
use crate::own_tool_format::{trial_messages, trial_tools};
use crate::sampler_config::{ReasoningEffort, SamplerConfig};
use crate::small_models::{model_with_tokens_and_template, CONTROL_TOKEN, USER_DEFINED_TOKEN};
use crate::tool_conversation::{ToolCall, ToolChoice, ToolConversation};

/// Messages in channels.
pub(super) const CHANNELS: &str = "{%- for tool in tools or [] %}{{- tool | tojson }}{%- endfor %}{%- for message in messages %}{%- if message.role == 'assistant' %}{%- if message.thinking %}{{- '<|start|>assistant<|channel|>analysis<|message|>' + message.thinking + '<|end|>' }}{%- endif %}{%- if message.tool_calls %}{{- '<|start|>assistant<|channel|>commentary to=functions.' + message.tool_calls[0].function.name + ' <|constrain|>json<|message|>' + (message.tool_calls[0].function.arguments | tojson) + '<|call|>' }}{%- else %}{{- '<|start|>assistant<|channel|>final<|message|>' + message.content + '<|return|>' }}{%- endif %}{%- else %}{{- '<|start|>' + message.role + '<|message|>' + message.content + '<|end|>' }}{%- endif %}{%- endfor %}{%- if add_generation_prompt %}{{- '<|start|>assistant' }}{%- endif %}";

pub(super) const CHANNEL_KIND: Kind = Kind {
    name: "channel messages",
    template: CHANNELS,
    thinks: "<|channel|>analysis<|message|>two and two<|end|><|start|>assistant<|channel|>final<|message|>It is 4.",
    answers_at_once: "<|channel|>final<|message|>It is 4.",
    thinking_tokens: 22,
    opening_tokens: 10,
};

const CHANNEL_MARKS: [(&str, i32); 5] = [
    ("<|channel|>", CONTROL_TOKEN),
    ("<|end|>", CONTROL_TOKEN),
    ("<|return|>", CONTROL_TOKEN),
    ("<|call|>", CONTROL_TOKEN),
    ("<|constrain|>", CONTROL_TOKEN),
];

pub(super) fn model_of(template: &str) -> Arc<Model> {
    let mut marks = MARKS.to_vec();
    marks.extend(CHANNEL_MARKS);
    model_with_tokens_and_template(&marks, template)
}

pub(super) fn every_kind() -> impl Iterator<Item = Kind> {
    KINDS.into_iter().chain([CHANNEL_KIND])
}

/// What the model writes to begin its thinking.
fn opening_of(kind: &Kind) -> &'static str {
    let at = kind.thinks.find("two and two").expect("the thought");
    &kind.thinks[..at]
}

/// What stands between the thinking and the answer.
fn way_to_the_answer(kind: &Kind) -> &'static str {
    let from = kind.thinks.find("two and two").expect("the thought") + "two and two".len();
    let to = kind.thinks.rfind("It is 4.").expect("the answer");
    &kind.thinks[from..to]
}

/// As many letters as `text` has tokens: what the model would rather write
/// where the engine writes `text`.
fn instead_of(model: &Model, text: &str) -> String {
    "z".repeat(tokens_of(&model.language_model, text).len())
}

fn with(sampler_config: SamplerConfig, most_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        sampler_config,
        ..asked(most_tokens)
    }
}

/// THK-10 and THK-11: thinking that never ends, with each source of a number.
#[test]
fn thinking_that_never_ends_is_ended_at_its_limit() {
    for kind in every_kind() {
        let model = model_of(kind.template);
        let (opening, way) = (opening_of(&kind), way_to_the_answer(&kind));
        let greedy = SamplerConfig::greedy;
        for (sampler_config, room, limit) in [
            (greedy().with_thinking_budget(9), 200, 9),
            (
                greedy().with_thinking_budget(9).keeping_room_to_answer(),
                200,
                9,
            ),
            (
                greedy().with_thinking_budget(90).keeping_room_to_answer(),
                80,
                60,
            ),
            (greedy().keeping_room_to_answer(), 80, 60),
        ] {
            let written = [
                opening,
                &"a".repeat(limit),
                &instead_of(&model, way),
                "It is 4.",
            ]
            .concat();
            let answer = received(&model, with(sampler_config, room), &whole(&written));
            let context = format!("{}, {limit}: {answer:?}", kind.name);
            assert_eq!(answer.reasoning, "a".repeat(limit), "{context}");
            if room == 200 {
                assert_eq!(answer.end, Some(Ok("It is 4.".to_string())), "{context}");
            } else {
                assert!("It is 4.".starts_with(&answer.text), "{context}");
            }
        }
        // Without a limit of any kind the model thinks as long as it likes.
        let written = [opening, &"a".repeat(80)].concat();
        let answer = received(&model, with(SamplerConfig::greedy(), 80), &written);
        assert!(answer.reasoning.len() > 60, "{}: {answer:?}", kind.name);
    }
}

/// A closing of several tokens, of which the model may have written the first.
#[test]
fn a_closing_of_several_tokens_is_written_once() {
    let model = model_with_tokens_and_template(&SECTION_MARKS, SECTIONS);
    let closing = "<|close|>think<|sep|>";
    let bridge = "<|open|>response<|sep|>";
    for begun in ["", "<|close|>", "<|close|>th"] {
        let begun_tokens = tokens_of(&model.language_model, begun).len();
        let limit = (4 + begun_tokens) as u32;
        let request = with(SamplerConfig::greedy().with_thinking_budget(limit), 200);
        let way = [closing, bridge].concat();
        let rest = instead_of(&model, way.strip_prefix(begun).expect("its beginning"));
        let written = whole(&["aaaa", begun, &rest, "It is 4."].concat());
        let answer = received(&model, request, &written);
        assert_eq!(answer.reasoning, "aaaa", "{begun:?}: {answer:?}");
        assert_eq!(answer.text, "It is 4.", "{begun:?}: {answer:?}");
    }
}

/// THK-8: the engine starts an owed call itself, so after the limit it writes
/// nothing of that start twice.
#[test]
fn an_owed_call_is_started_once_after_the_limit() {
    let model = model_with_tokens_and_template(&SECTION_MARKS, SECTIONS);
    let language_model = &model.language_model;
    let request = offered(
        ToolChoice::Required,
        SamplerConfig::greedy().with_thinking_budget(4),
    );
    let mut engine = engine_of(&model);
    let _output = engine.submit_request(FIRST, request);
    let mut written = String::new();
    while engine.thread.step() {
        if let Some(active) = engine.thread.active.get_mut(&FIRST) {
            let letter = tokens_of(language_model, "a")[0];
            active
                .token_selector
                .replace_chain(always(language_model, letter));
            written = active
                .tokens_so_far()
                .iter()
                .filter_map(|token| {
                    let text = language_model.token_to_piece_bytes(LmToken(*token), 64, true, None);
                    String::from_utf8(text.ok()?).ok()
                })
                .collect();
        }
    }
    let start = "<|close|>think<|sep|><|open|>tools<|sep|>";
    assert!(written.contains(start), "{written}");
}

/// THK-9 and THK-10: thinking within its limit is written as without one.
#[test]
fn a_limit_that_is_not_reached_changes_nothing() {
    for kind in every_kind() {
        let model = model_of(kind.template);
        for written in [kind.thinks, kind.answers_at_once] {
            let free = received(&model, asked(200), &whole(written));
            let bound = SamplerConfig::greedy().with_thinking_budget(11);
            let limited = received(&model, with(bound, 200), &whole(written));
            assert_eq!(limited, free, "{}", kind.name);
            assert_eq!(limited.text, "It is 4.", "{}", kind.name);
        }
    }
}

/// THK-10: the thinkings of one answer share a limit.
#[test]
fn several_thinking_messages_share_one_limit() {
    let model = model_of(CHANNELS);
    let message = |thought: &str| format!("<|channel|>analysis<|message|>{thought}");
    let next = "<|end|><|start|>assistant";
    let way = way_to_the_answer(&CHANNEL_KIND);
    let written = [
        &message("abc"),
        next,
        &message("de"),
        &instead_of(&model, way),
        "It is 4.",
    ]
    .concat();
    let request = with(SamplerConfig::greedy().with_thinking_budget(5), 200);
    let answer = received(&model, request, &whole(&written));
    assert_eq!(answer.reasoning, "abcde", "{answer:?}");
    assert_eq!(answer.text, "It is 4.", "{answer:?}");
}

/// THK-11: the model may not go back to thinking after its limit.
#[test]
fn no_thinking_begins_after_the_limit() {
    for kind in every_kind() {
        let model = model_of(kind.template);
        let (opening, way) = (opening_of(&kind), way_to_the_answer(&kind));
        let again = if opening.is_empty() {
            "<reason>"
        } else {
            opening
        };
        let written = [
            opening,
            "aaaa",
            &instead_of(&model, way),
            "It",
            again,
            "secret",
        ]
        .concat();
        let request = with(SamplerConfig::greedy().with_thinking_budget(4), 60);
        let answer = received(&model, request, &whole(&written));
        assert_eq!(answer.reasoning, "aaaa", "{}: {answer:?}", kind.name);
        assert!(answer.text.starts_with("It"), "{}: {answer:?}", kind.name);
    }
}

/// THK-12: every way to switch thinking off.
#[test]
fn thinking_that_is_switched_off_leaves_no_reasoning() {
    let off = || Some(HashMap::from([("enable_thinking".to_string(), false)]));
    for kind in every_kind() {
        let model = model_of(kind.template);
        let (opening, way) = (opening_of(&kind), way_to_the_answer(&kind));
        for (budget, variables) in [(Some(0), None), (None, off()), (Some(0), off())] {
            let mut request = asked(200);
            request.sampler_config.thinking_budget = budget;
            request.template_variables = variables;
            let written = [opening, &instead_of(&model, way), "It is 4."].concat();
            let answer = received(&model, request.clone(), &whole(&written));
            let context = format!("{}, {budget:?}: {answer:?}", kind.name);
            assert_eq!(answer.reasoning, "", "{context}");
            assert_eq!(answer.end, Some(Ok("It is 4.".to_string())), "{context}");
            if !opening.is_empty() {
                let written = whole(kind.answers_at_once);
                let answer = received(&model, request, &written);
                assert_eq!(answer.reasoning, "", "{}: {answer:?}", kind.name);
                assert_eq!(answer.text, "It is 4.", "{}: {answer:?}", kind.name);
            }
        }
    }
}

/// THK-13: an answer that would end inside its thinking or right after it
/// goes on until it holds text.
#[test]
fn an_answer_does_not_end_with_its_thinking() {
    for kind in every_kind() {
        let model = model_of(kind.template);
        let closing = way_to_the_answer(&kind);
        for thought in ["two".to_string(), format!("two{closing}")] {
            let written = [opening_of(&kind), &thought].concat();
            let request = with(SamplerConfig::greedy().keeping_room_to_answer(), 100);
            let answer = received(&model, request, &whole(&written));
            assert_eq!(answer.reasoning, "two", "{}: {answer:?}", kind.name);
            assert_ne!(answer.text.trim(), "", "{}: {answer:?}", kind.name);
        }
    }
}

fn offered(choice: ToolChoice, sampler_config: SamplerConfig) -> CompletionRequest {
    CompletionRequest {
        tools: Some(ToolConversation {
            messages: trial_messages(),
            tools: trial_tools(),
            choice,
            several_calls: false,
        }),
        ..with(sampler_config, 400)
    }
}

/// THK-11 with tools on offer: the engine writes what a call and an answer
/// share, and the model goes on to either and to no other thinking.
#[test]
fn after_the_limit_a_model_with_tools_calls_or_answers() {
    let model = model_of(CHANNELS);
    let limited = || SamplerConfig::greedy().with_thinking_budget(4);
    let thought = "<|channel|>analysis<|message|>aaaa";
    let shared = instead_of(&model, "<|end|><|start|>assistant");
    let call = "<|channel|>commentary to=functions.anet_trial_tool <|constrain|>json<|message|>{\"text\":\"oak\"}<|call|>";
    let written = [thought, &shared, call].concat();
    for choice in [ToolChoice::Auto, ToolChoice::Required] {
        let answer = received(&model, offered(choice.clone(), limited()), &written);
        assert_eq!(answer.reasoning, "aaaa", "{choice:?}: {answer:?}");
        assert_eq!(
            answer.calls,
            [ToolCall {
                name: "anet_trial_tool".to_string(),
                arguments: json!({ "text": "oak" }),
            }],
            "{choice:?}: {answer:?}"
        );
    }
    let written = whole(&[thought, &shared, "<|channel|>final<|message|>It is 4."].concat());
    let answer = received(&model, offered(ToolChoice::Auto, limited()), &written);
    assert_eq!(answer.text, "It is 4.", "{answer:?}");

    // Thinking again is not among what it may choose.
    let written = whole(&[thought, &shared, "<|channel|>analysis<|message|>bbbb"].concat());
    let answer = received(&model, offered(ToolChoice::Auto, limited()), &written);
    assert_eq!(answer.reasoning, "aaaa", "{answer:?}");

    // An answer that may hold no call is opened whole.
    let way = instead_of(&model, way_to_the_answer(&CHANNEL_KIND));
    let written = whole(&[thought, &way, "It is 4."].concat());
    let answer = received(&model, offered(ToolChoice::NoCall, limited()), &written);
    assert_eq!(answer.reasoning, "aaaa", "{answer:?}");
    assert_eq!(answer.text, "It is 4.", "{answer:?}");
}

/// THK-10: a model whose template tells it the effort follows that, and the
/// number that stands for the effort elsewhere sets it no limit.
#[test]
fn an_effort_the_template_knows_sets_no_number() {
    let told = [
        "{%- if reasoning_effort == 'low' %}{{- 'Think little.' }}{%- endif %}",
        CHANNELS,
    ]
    .concat();
    for (template, limit) in [(told.as_str(), 60), (CHANNELS, 10)] {
        let model = model_of(template);
        let sampler_config = SamplerConfig::greedy()
            .keeping_room_to_answer()
            .with_thinking_budget(10)
            .with_reasoning_effort(ReasoningEffort::Low);
        let written = [opening_of(&CHANNEL_KIND), &"a".repeat(80)].concat();
        let answer = received(&model, with(sampler_config, 80), &written);
        assert_eq!(answer.reasoning, "a".repeat(limit), "{answer:?}");
    }
}

/// THK-22: the prompt for `none` decides whether a word is needed.
#[test]
fn a_prompt_that_closes_the_thinking_needs_no_word_for_none() {
    let reads = "{%- if reasoning_effort in ['low', 'high'] %}{{- reasoning_effort }}{%- endif %}";
    let closes = "{%- for message in messages %}{{- '<|' + message.role + '|>' + message.content + '<|stop|>' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|assistant|><think>' }}{%- if enable_thinking is defined and not enable_thinking %}{{- '</think>' }}{%- endif %}{%- endif %}";
    let mut marks = MARKS.to_vec();
    marks.extend([
        ("<think>", USER_DEFINED_TOKEN),
        ("</think>", USER_DEFINED_TOKEN),
    ]);
    let model = model_with_tokens_and_template(&marks, &[reads, closes].concat());
    let engine = engine_of(&model);
    let word = |switched_off: bool| {
        let mut request = asked(10);
        request.sampler_config = request
            .sampler_config
            .with_reasoning_effort(ReasoningEffort::None);
        request.template_variables =
            switched_off.then(|| HashMap::from([("enable_thinking".to_string(), false)]));
        engine.thread.given_effort(&request).word
    };
    assert_eq!(word(true), None);
    assert_eq!(word(false), Some(ReasoningEffort::Minimal));
}

/// The published formats whose thinking stands between marks of their own or
/// in channel messages: a thinking is ended at its limit, with tools on offer
/// and without, and one that is switched off never shows.
#[test]
#[ignore = "needs a folder of chat templates"]
fn the_thinking_of_published_formats_ends_at_its_limit() {
    const LIMIT: usize = 6;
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
        let (opening, way) = {
            let engine = engine_of(&model);
            let format = engine.thread.thinking_format.as_ref();
            let format = format.or(engine.thread.channel_marks.as_ref());
            let settings = crate::template::TemplateSettings::none();
            let framed = format
                .unwrap_or_else(|| panic!("{name}: no marks"))
                .first_opening(&model.language_model, &settings)
                .expect("an opening");
            let marks = framed.marks;
            (
                marks.opening_by_the_model().text().to_string(),
                [marks.closing().text(), marks.bridge()].concat(),
            )
        };
        let on = |on: bool| Some(HashMap::from([("enable_thinking".to_string(), on)]));
        // From the limit on the model prefers what its template writes there.
        let thinking_on =
            |count: usize| [opening.as_str(), &"a".repeat(count), &way, "It is 4."].concat();
        let limited = SamplerConfig::greedy().with_thinking_budget(LIMIT as u32);
        let requests = [
            with(limited.clone(), 200),
            offered(ToolChoice::Auto, limited.clone()),
            offered(ToolChoice::Required, limited.clone()),
            offered(ToolChoice::NoCall, limited),
        ];
        for request in requests {
            let choice = request.tools.as_ref().map(|tools| tools.choice.clone());
            // What this one writes about tools does not fit the small model.
            if name == "muse-spark" && choice.is_some() {
                continue;
            }
            for thinks in [true, false] {
                let request = CompletionRequest {
                    template_variables: on(thinks),
                    ..request.clone()
                };
                let expected = if thinks { LIMIT } else { 0 };
                let answer = received(&model, request, &whole(&thinking_on(expected)));
                let context = format!("{name}, {choice:?}, thinks {thinks}: {answer:?}");
                assert!(matches!(answer.end, Some(Ok(_))), "{context}");
                assert_eq!(answer.reasoning.trim(), "a".repeat(expected), "{context}");
            }
        }
    }
}

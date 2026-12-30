//! Calls a model starts before it closed its thinking, and thinking before a
//! call the answer must hold (specs/0190, THK-7 to THK-9 and THK-26).

use std::sync::Arc;

use serde_json::json;

use super::written_answers::*;
use crate::chat::CompletionRequest;
use crate::framed_thinking::tests::{marks_in, published_template};
use crate::framed_thinking::TRIAL_THOUGHT;
use crate::llm::Model;
use crate::own_tool_format::{trial_messages, trial_tools};
use crate::small_models::{
    model_with_tokens_and_template, CONTROL_TOKEN, NORMAL_TOKEN, USER_DEFINED_TOKEN,
};
use crate::tool_conversation::{ToolCall, ToolChoice, ToolConversation};

/// Calls between tags, each argument between tags of its own, in the way of
/// the widest used family that thinks. The prompt opens the thinking.
const TAGGED: &str = "{%- if tools %}{{- '<|im_start|>system\n' }}{%- for tool in tools %}{{- tool | tojson }}{%- endfor %}{{- '<|im_end|>\n' }}{%- endif %}{%- for message in messages %}{{- '<|im_start|>' + message.role + '\n' }}{%- if message.role == 'assistant' %}{{- '<think>\n' + (message.reasoning_content or '') + '\n</think>\n\n' }}{%- endif %}{{- message.content or '' }}{%- for tool_call in message.tool_calls or [] %}{{- '\n\n<tool_call>\n<function=' + tool_call.function.name + '>\n' }}{%- for name, value in tool_call.function.arguments | items %}{{- '<parameter=' + name + '>\n' + value + '\n</parameter>\n' }}{%- endfor %}{{- '</function>\n</tool_call>' }}{%- endfor %}{{- '<|im_end|>\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %}";

/// The start of a call is several tokens, one of them not ordinary text.
const SEVERAL_TOKENS: &str = "{%- set dsml_token = '｜DSML｜' %}{%- for tool in tools or [] %}{{- tool | tojson }}{%- endfor %}{%- for message in messages %}{{- '<|' + message.role + '|>' }}{%- if message.role == 'assistant' %}{{- '<think>' + (message.reasoning_content or '') + '</think>' }}{%- endif %}{{- message.content or '' }}{%- for tool_call in message.tool_calls or [] %}{{- '\n\n<' + dsml_token + 'tool_calls>\n<' + dsml_token + 'invoke name=\"' + tool_call.function.name + '\">\n' }}{%- for name, value in tool_call.function.arguments | items %}{{- '<' + dsml_token + 'parameter name=\"' + name + '\" string=\"true\">' + value + '</' + dsml_token + 'parameter>\n' }}{%- endfor %}{{- '</' + dsml_token + 'invoke>\n</' + dsml_token + 'tool_calls>' }}{%- endfor %}{{- '<|stop|>' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<｜Assistant｜><think>' }}{%- endif %}";

pub(super) const MARKS: [(&str, i32); 19] = [
    ("<|im_start|>", CONTROL_TOKEN),
    ("<|im_end|>", CONTROL_TOKEN),
    ("<|user|>", CONTROL_TOKEN),
    ("<｜Assistant｜>", CONTROL_TOKEN),
    ("<|stop|>", CONTROL_TOKEN),
    ("<think>", USER_DEFINED_TOKEN),
    ("</think>", USER_DEFINED_TOKEN),
    ("<tool_call>", USER_DEFINED_TOKEN),
    ("</tool_call>", USER_DEFINED_TOKEN),
    ("[THINK]", USER_DEFINED_TOKEN),
    ("[/THINK]", USER_DEFINED_TOKEN),
    ("[TOOL_CALLS]", USER_DEFINED_TOKEN),
    ("[ARGS]", USER_DEFINED_TOKEN),
    ("｜DSML｜", USER_DEFINED_TOKEN),
    (">.", NORMAL_TOKEN),
    ("<|open|>", CONTROL_TOKEN),
    ("<|close|>", CONTROL_TOKEN),
    ("<|sep|>", CONTROL_TOKEN),
    ("<|end_of_msg|>", CONTROL_TOKEN),
];

const TAGGED_CALL: &str =
    "<tool_call>\n<function=look_up>\n<parameter=word>\noak\n</parameter>\n</function>\n</tool_call>";
const CALL_OF_SEVERAL_TOKENS: &str = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"look_up\">\n<｜DSML｜parameter name=\"word\" string=\"true\">oak</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";

/// The formats, each with a call of it.
const FORMATS: [(&str, &str); 2] = [
    (TAGGED, TAGGED_CALL),
    (SEVERAL_TOKENS, CALL_OF_SEVERAL_TOKENS),
];

fn model_of(template: &str) -> Arc<Model> {
    model_with_tokens_and_template(&MARKS, template)
}

fn offered(choice: ToolChoice, most_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        tools: Some(ToolConversation {
            messages: vec![json!({ "role": "user", "content": "Q" })],
            tools: vec![json!({
                "type": "function",
                "function": {
                    "name": "look_up",
                    "description": "Looks a word up",
                    "parameters": {
                        "type": "object",
                        "properties": { "word": { "type": "string" } },
                        "required": ["word"]
                    }
                }
            })],
            choice,
            several_calls: false,
        }),
        ..asked(most_tokens)
    }
}

fn oak() -> ToolCall {
    ToolCall {
        name: "look_up".to_string(),
        arguments: json!({ "word": "oak" }),
    }
}

/// THK-7.
#[test]
fn a_call_started_inside_the_thinking_reaches_the_caller() {
    for (template, call) in FORMATS {
        let model = model_of(template);
        for choice in [
            ToolChoice::Auto,
            ToolChoice::Required,
            ToolChoice::Named("look_up".to_string()),
        ] {
            let written = whole(&format!("I look.\n{call}"));
            let answer = received(&model, offered(choice.clone(), 400), &written);
            assert_eq!(answer.calls, [oak()], "{choice:?}: {answer:?}");
            assert_eq!(
                answer.reasoning.trim_end(),
                "I look.",
                "{choice:?}: {answer:?}"
            );
            assert_eq!(answer.text, "", "{choice:?}: {answer:?}");
            assert_eq!(
                answer.end,
                Some(Ok(String::new())),
                "{choice:?}: {answer:?}"
            );
            let thinking = tokens_of(&model.language_model, "I look.\n").len() as u32;
            assert_eq!(answer.reasoning_tokens, thinking, "{choice:?}: {answer:?}");
        }
    }
}

/// A call after the thinking is closed comes as it did.
#[test]
fn a_call_after_the_thinking_still_reaches_the_caller() {
    for (template, call) in FORMATS {
        let model = model_of(template);
        let written = whole(&format!("I look.</think>{call}"));
        let answer = received(&model, offered(ToolChoice::Auto, 400), &written);
        assert_eq!(answer.calls, [oak()], "{answer:?}");
        assert_eq!(answer.reasoning, "I look.", "{answer:?}");
    }
}

/// THK-7: from its start on the call is bound to the tools on offer, however
/// much the model prefers something else.
#[test]
fn a_call_inside_the_thinking_is_bound_to_the_tools() {
    for (template, call) in FORMATS {
        let model = model_of(template);
        // As many letters, so that the rest still stands where it should.
        let other = whole(&format!("I.{}", call.replace("look_up", "zzzz_up")));
        let answer = received(&model, offered(ToolChoice::Auto, 400), &other);
        assert_eq!(answer.reasoning, "I.", "{answer:?}");
        assert_eq!(answer.calls, [oak()], "{answer:?}");
    }
}

/// Wherever the answer is cut, its caller sees the beginning of the thinking
/// and never a part of a call that has begun.
#[test]
fn an_answer_cut_inside_such_a_call_holds_none_of_it() {
    for (template, call) in FORMATS {
        let model = model_of(template);
        let written = format!("I look.{call}");
        let language_model = &model.language_model;
        let before = tokens_of(language_model, "I look.").len() as u32;
        let start = call.split('\n').next().expect("a first line");
        let started = before + tokens_of(language_model, start).len() as u32;
        let all = tokens_of(language_model, &written).len() as u32;
        for limit in [1, before, started - 1, started, started + 5, all - 1] {
            let cut = received(&model, offered(ToolChoice::Auto, limit), &written);
            let context = format!("cut after {limit} tokens: {cut:?}");
            assert_eq!(cut.end, Some(Ok(String::new())), "{context}");
            assert_eq!(cut.text, "", "{context}");
            assert_eq!(cut.calls, [], "{context}");
            assert_eq!(cut.tokens, limit, "{context}");
            if limit >= started {
                assert_eq!(cut.reasoning, "I look.", "{context}");
                assert_eq!(cut.reasoning_tokens, before, "{context}");
            } else {
                assert!(written.starts_with(&cut.reasoning), "{context}");
                assert_eq!(cut.reasoning_tokens, limit, "{context}");
            }
        }
    }
}

/// THK-9: a limit that is reached while the call is written does not close a
/// block that is over.
#[test]
fn a_limit_on_thinking_writes_nothing_into_a_call() {
    for (template, call) in FORMATS {
        let model = model_of(template);
        let written = whole(&format!("I look.{call}"));
        let before = tokens_of(&model.language_model, "I look.").len() as u32;
        let start = call.split('\n').next().expect("a first line");
        let limit = before + tokens_of(&model.language_model, start).len() as u32 + 3;
        for choice in [ToolChoice::Auto, ToolChoice::Required] {
            let mut request = offered(choice.clone(), 400);
            request.sampler_config = request.sampler_config.with_thinking_budget(limit);
            let answer = received(&model, request, &written);
            assert_eq!(answer.calls, [oak()], "{choice:?}: {answer:?}");
            assert_eq!(answer.reasoning, "I look.", "{choice:?}: {answer:?}");
        }
    }
}

/// A limit reached before the call closes the block as it did, and the model
/// may call after it.
#[test]
fn a_limit_before_the_call_closes_the_thinking_first() {
    let model = model_of(TAGGED);
    let mut request = offered(ToolChoice::Auto, 400);
    request.sampler_config = request.sampler_config.with_thinking_budget(3);
    let answer = received(&model, request, &whole(&format!("I l?{TAGGED_CALL}")));
    assert_eq!(answer.reasoning, "I l", "{answer:?}");
    assert_eq!(answer.calls, [oak()], "{answer:?}");
}

/// A word that is one token starts a call as that token alone; a model may
/// spell it while it thinks about it.
#[test]
fn thinking_about_calls_is_no_call() {
    let model = model_of(TAGGED);
    let engine_token = tokens_of(&model.language_model, "<tool_call>");
    assert_eq!(engine_token.len(), 1);
    let letters: Vec<_> = "<tool_call>"
        .chars()
        .flat_map(|letter| tokens_of(&model.language_model, &letter.to_string()))
        .collect();
    let mut tokens = tokens_of(&model.language_model, "Use ");
    tokens.extend(letters);
    tokens.extend(tokens_of(&model.language_model, " or not.</think>No.</s>"));
    let answer = received_tokens(
        &mut engine_of(&model),
        &model.language_model,
        offered(ToolChoice::Auto, 400),
        &tokens,
    );
    assert_eq!(answer.reasoning, "Use <tool_call> or not.", "{answer:?}");
    assert_eq!(answer.text, "No.", "{answer:?}");
    assert_eq!(answer.calls, [], "{answer:?}");
}

/// The beginning of a start that takes several tokens is given back where it
/// turns out to be something else.
#[test]
fn thinking_that_looks_like_the_start_of_a_call_is_not_lost() {
    let model = model_of(SEVERAL_TOKENS);
    for thought in ["a <｜DSML｜tool_x> b", "a <｜DSML｜tool_call"] {
        let written = whole(&format!("{thought}</think>No."));
        let answer = received(&model, offered(ToolChoice::Auto, 400), &written);
        assert_eq!(answer.reasoning, thought, "{answer:?}");
        assert_eq!(answer.text, "No.", "{answer:?}");
        assert_eq!(answer.calls, [], "{answer:?}");

        let cut = tokens_of(&model.language_model, thought).len() as u32;
        let answer = received(&model, offered(ToolChoice::Auto, cut), thought);
        assert_eq!(answer.reasoning, thought, "{answer:?}");
        assert_eq!(answer.tokens, cut, "{answer:?}");
    }
}

/// Some formats write a mark before the start of a call. It is no thinking
/// then, and it is where no call follows.
#[test]
fn a_mark_that_leads_to_a_call_is_no_thinking() {
    let model = model_of(TAGGED);
    let written = whole(&format!("I look.[ARGS][THINK]{TAGGED_CALL}"));
    let answer = received(&model, offered(ToolChoice::Auto, 400), &written);
    assert_eq!(answer.reasoning, "I look.", "{answer:?}");
    assert_eq!(answer.calls, [oak()], "{answer:?}");

    let written = whole("I [ARGS]look[ARGS]</think>No.");
    let answer = received(&model, offered(ToolChoice::Auto, 400), &written);
    assert_eq!(answer.reasoning, "I [ARGS]look[ARGS]", "{answer:?}");
    assert_eq!(answer.text, "No.", "{answer:?}");
}

/// The token that completes a start can hold more text, which no call goes on
/// with. The model only wrote about calls then.
#[test]
fn a_start_with_other_text_in_its_last_token_is_no_call() {
    let model = model_of(SEVERAL_TOKENS);
    let thought = "I could write <｜DSML｜tool_calls>. Or <｜DSML｜tool_calls>. Or not.";
    let written = whole(&format!("{thought}</think>No."));
    let answer = received(&model, offered(ToolChoice::Auto, 400), &written);
    assert_eq!(answer.reasoning, thought, "{answer:?}");
    assert_eq!(answer.text, "No.", "{answer:?}");
    assert_eq!(answer.end, Some(Ok("No.".to_string())), "{answer:?}");

    // A call after such a mention is still one.
    let written = whole(&format!("{thought}{CALL_OF_SEVERAL_TOKENS}"));
    let answer = received(&model, offered(ToolChoice::Auto, 400), &written);
    assert_eq!(answer.reasoning, thought, "{answer:?}");
    assert_eq!(answer.calls, [oak()], "{answer:?}");
}

/// THK-26: the tools stand in the prompt and the answer may call none.
#[test]
fn an_answer_that_may_not_call_starts_no_call_in_its_thinking() {
    let model = model_of(TAGGED);
    let written = whole("I <tool_call>look.</think>It is 4.");
    let answer = received(&model, offered(ToolChoice::NoCall, 400), &written);
    assert_eq!(answer.calls, [], "{answer:?}");
    assert!(!answer.reasoning.contains("tool_call"), "{answer:?}");
    assert!(answer.reasoning.starts_with("I "), "{answer:?}");
    assert!(answer.reasoning.ends_with("look."), "{answer:?}");
    assert_eq!(answer.text, "It is 4.", "{answer:?}");
}

/// Marks of the model's own, which it writes itself, and calls. The comment
/// makes the library take the template for a family that writes both this way.
const FRAMED: &str = "{#- [SYSTEM_PROMPT] [TOOL_CALLS] [ARGS] -#}{%- for tool in tools or [] %}{{- tool | tojson }}{%- endfor %}{%- for message in messages %}{{- '<|' + message.role + '|>' }}{%- if message.content is string %}{{- message.content }}{%- else %}{%- for part in message.content or [] %}{{- '[THINK]' + part.thinking + '[/THINK]' if part.type == 'thinking' else part.text }}{%- endfor %}{%- endif %}{%- for call in message.tool_calls or [] %}{{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' + (call.function.arguments | tojson) }}{%- endfor %}{{- '<|stop|>' }}{%- endfor %}";
const FRAMED_CALL: &str = "[TOOL_CALLS]look_up[ARGS]{\"word\":\"oak\"}";

/// THK-7 and THK-8 for marks of the model's own.
#[test]
fn a_model_with_marks_of_its_own_thinks_before_or_into_its_call() {
    let model = model_of(FRAMED);
    for choice in [ToolChoice::Auto, ToolChoice::Required] {
        for (written, thought) in [
            (format!("[THINK]I look.[/THINK]{FRAMED_CALL}"), "I look."),
            (format!("[THINK]I look.{FRAMED_CALL}"), "I look."),
            (FRAMED_CALL.to_string(), ""),
        ] {
            let answer = received(&model, offered(choice.clone(), 400), &whole(&written));
            let context = format!("{choice:?}, {written}: {answer:?}");
            assert_eq!(answer.calls, [oak()], "{context}");
            assert_eq!(answer.reasoning, thought, "{context}");
            assert_eq!(answer.text, "", "{context}");
        }
    }
}

/// THK-8: the thinking before a call that is owed has a limit, after which
/// the engine starts the call.
#[test]
fn thinking_before_an_owed_call_ends_at_its_limit() {
    let model = model_of(FRAMED);
    let mut request = offered(ToolChoice::Required, 400);
    request.sampler_config = request.sampler_config.with_thinking_budget(4);
    // The model would think on; `?` stands where the engine writes a mark.
    let written = whole("[THINK]I lo??look_up[ARGS]{\"word\":\"oak\"}");
    let answer = received(&model, request, &written);
    assert_eq!(answer.reasoning, "I lo", "{answer:?}");
    assert_eq!(answer.calls, [oak()], "{answer:?}");

    // With no number the thinking still leaves room for the call.
    let mut request = offered(ToolChoice::Required, 80);
    request.sampler_config = request.sampler_config.keeping_room_to_answer();
    let answer = received(&model, request, &format!("[THINK]{}", "a".repeat(70)));
    assert_eq!(answer.reasoning, "a".repeat(60), "{answer:?}");
}

/// THK-8: a model told not to think has its call started at once.
#[test]
fn a_model_told_not_to_think_calls_at_once() {
    let model = model_of(FRAMED);
    let request = CompletionRequest {
        template_variables: Some(std::collections::HashMap::from([(
            "enable_thinking".to_string(),
            false,
        )])),
        ..offered(ToolChoice::Required, 400)
    };
    let written = whole("?look_up[ARGS]{\"word\":\"oak\"}");
    let answer = received(&model, request, &written.replace('?', "[THINK]"));
    assert_eq!(answer.reasoning, "", "{answer:?}");
    assert_eq!(answer.calls, [oak()], "{answer:?}");
}

/// Sections with an opening and a closing of several tokens, in an order the
/// model may leave parts out of. The prompt opens the thinking.
pub(super) const SECTIONS: &str = "{%- macro open(name) %}{{- '<|open|>' + name + '<|sep|>' }}{%- endmacro %}{%- macro close(name) %}{{- '<|close|>' + name + '<|sep|>' }}{%- endmacro %}{%- for tool in tools or [] %}{{- tool | tojson }}{%- endfor %}{%- for message in messages %}{{- open('message role=\"' + message.role + '\"') }}{%- if message.role == 'assistant' %}{{- open('think') + (message.reasoning_content or '') + close('think') + open('response') + (message.content or '') + close('response') }}{%- if message.tool_calls %}{{- open('tools') }}{%- for call in message.tool_calls %}{{- open('call tool=\"' + call.function.name + '\" index=\"1\"') }}{%- for name, value in call.function.arguments | items %}{{- open('argument key=\"' + name + '\" type=\"string\"') + value + close('argument') }}{%- endfor %}{{- close('call') }}{%- endfor %}{{- close('tools') }}{%- endif %}{%- else %}{{- message.content }}{%- endif %}{{- close('message') + '<|end_of_msg|>' }}{%- endfor %}{%- if add_generation_prompt %}{{- open('message role=\"assistant\"') + open('think') }}{%- endif %}";
const SECTIONS_CALL: &str = "<|open|>tools<|sep|><|open|>call tool=\"look_up\" index=\"1\"<|sep|><|open|>argument key=\"word\" type=\"string\"<|sep|>oak<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>";

/// THK-9: the model can begin its answer without closing its thinking. A
/// limit must not write a closing into that answer.
#[test]
fn a_limit_writes_nothing_into_an_answer_begun_without_a_closing() {
    let model = model_of(SECTIONS);
    for written in [
        format!("I look.<|close|>think<|sep|>{SECTIONS_CALL}"),
        format!("I look.<|open|>response<|sep|>{SECTIONS_CALL}"),
    ] {
        let before = tokens_of(&model.language_model, "I look.").len() as u32;
        let mut request = offered(ToolChoice::Required, 400);
        request.sampler_config = request.sampler_config.with_thinking_budget(before + 12);
        let answer = received(&model, request, &whole(&written));
        assert_eq!(answer.reasoning, "I look.", "{written}: {answer:?}");
        assert_eq!(answer.text, "", "{written}: {answer:?}");
        assert_eq!(answer.calls, [oak()], "{written}: {answer:?}");
    }
}

/// The reader of these formats takes such a call for thinking, so it stays
/// that.
#[test]
#[ignore = "needs a folder of chat templates"]
fn a_format_whose_reader_finds_no_call_in_the_thinking_keeps_it_there() {
    for name in [
        "ByteDance-Seed-OSS",
        "GLM-4.6",
        "GLM-4.7-Flash",
        "Kimi-K3",
        "LFM2.5-8B-A1B",
        "MiniMax-M2",
        "MiniMax-M3",
        "Qwen-Qwen3-0.6B",
    ] {
        let template = published_template(name);
        let marks = marks_in(&template);
        let tokens: Vec<(&str, i32)> = marks
            .iter()
            .map(|mark| (mark.as_str(), USER_DEFINED_TOKEN))
            .collect();
        let model = model_with_tokens_and_template(&tokens, &template);
        let engine = engine_of(&model);
        let format = engine.thread.tool_format.as_ref().expect("a format");
        assert!(!format.finds_calls_in_thinking, "{name}");
    }
}

/// The families whose format lets a call end the thinking, by the template
/// they published, each through the engine with a call the template wrote.
#[test]
#[ignore = "needs a folder of chat templates"]
fn calls_in_the_thinking_of_published_formats_reach_the_caller() {
    for name in [
        "Cohere2MoE",
        "IFM-K2-Horizon",
        "Kimi-K2-Thinking",
        "LFM3",
        "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "Qwen3.5-4B",
        "StepFun3.5-Flash",
        "deepseek-ai-DeepSeek-V3.2",
        "deepseek-ai-DeepSeek-V4",
        "deepseek-ai-DeepSeek-V4-Flash-0731",
        "google-gemma-4-31B-it",
        "inclusionai-ling-3.0-flash",
        "mistralai-Ministral-3-14B-Reasoning-2512",
    ] {
        let template = published_template(name);
        let marks = marks_in(&template);
        let tokens: Vec<(&str, i32)> = marks
            .iter()
            .map(|mark| (mark.as_str(), USER_DEFINED_TOKEN))
            .collect();
        let model = model_with_tokens_and_template(&tokens, &template);
        let written = {
            let engine = engine_of(&model);
            let format = &engine.thread.tool_format.as_ref().expect("a format").format;
            format
                .call_found_in_thinking(&model.language_model)
                .unwrap_or_else(|| panic!("{name}: the reader finds no call"))
        };
        for choice in [ToolChoice::Auto, ToolChoice::Required] {
            let request = CompletionRequest {
                tools: Some(ToolConversation {
                    messages: trial_messages(),
                    tools: trial_tools(),
                    choice: choice.clone(),
                    several_calls: false,
                }),
                template_variables: Some(std::collections::HashMap::from([(
                    "enable_thinking".to_string(),
                    true,
                )])),
                ..asked(1_000)
            };
            let answer = received(&model, request, &whole(&written));
            let context = format!("{name}, {choice:?}, {written:?}: {answer:?}");
            assert_eq!(answer.calls.len(), 1, "{context}");
            assert_eq!(
                answer.calls[0].arguments,
                json!({ "text": "trial" }),
                "{context}"
            );
            assert_eq!(answer.reasoning.trim(), TRIAL_THOUGHT, "{context}");
            assert_eq!(answer.text.trim(), "", "{context}");
        }
    }
}

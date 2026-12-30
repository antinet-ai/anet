//! Answers of models that mark their thinking in a way of their own
//! (specs/0190, THK-2 to THK-6), on small models whose every token the test
//! chooses.

use std::sync::Arc;

use anet_lm::token::LmToken;
use serde_json::json;

use super::drafter_harness::*;
use super::written_answers::*;
use crate::call_reader::CallReader;
use crate::captured_log::log_while;
use crate::chat::{CompletionRequest, Message};
use crate::llm::{Model, WriteOutput};
use crate::small_models::{model_with_tokens_and_template, CONTROL_TOKEN, USER_DEFINED_TOKEN};
use crate::template::TemplateSettings;
use crate::tool_conversation::{ToolCall, ToolChoice, ToolConversation};

/// One mark on each side, which the model writes itself.
const MARKS_BY_THE_MODEL: &str = "{%- for message in messages %}{{- '<|' + message.role + '|>' }}{%- if message.reasoning_content %}{{- '<reason>' + message.reasoning_content + '</reason>' }}{%- endif %}{{- message.content }}{{- '<|stop|>' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|assistant|>' }}{%- endif %}";

/// The same, where the prompt opens the thinking.
const OPENED_BY_THE_PROMPT: &str = "{%- for message in messages %}{{- '<|' + message.role + '|>' }}{%- if message.role == 'assistant' %}{{- '<reason>' + (message.reasoning_content or '') + '</reason>' }}{%- endif %}{{- message.content }}{{- '<|stop|>' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|assistant|><reason>' }}{%- endif %}";

/// Messages with recipients. The comment makes the library take the template
/// for the family whose messages these are.
const MESSAGES: &str = "{#- <atem:function_calls> <|eom|> -#}{%- for message in messages %}{%- if message.role == 'assistant' %}{%- if message.reasoning_content %}{{- '<|start|>assistant to=self<|message|>' + message.reasoning_content + '<|eom|>' }}{%- endif %}{{- '<|start|>assistant to=user<|message|>' + message.content + '<|eot|>' }}{%- else %}{{- '<|start|>' + message.role + '<|message|>' + message.content + '<|eot|>' }}{%- endif %}{%- endfor %}{%- if add_generation_prompt %}{{- '<|start|>assistant' }}{%- endif %}";

/// One mark on each side, and calls. The comment makes the library take the
/// template for the family that writes both this way.
const WITH_TOOLS: &str = "{#- [SYSTEM_PROMPT] [TOOL_CALLS] [ARGS] -#}{%- for tool in tools or [] %}{{- tool | tojson }}{%- endfor %}{%- for message in messages %}{{- '<|' + message.role + '|>' }}{%- if message.content is string %}{{- message.content }}{%- else %}{%- for part in message.content or [] %}{{- '[THINK]' + part.thinking + '[/THINK]' if part.type == 'thinking' else part.text }}{%- endfor %}{%- endif %}{%- for call in message.tool_calls or [] %}{{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' + (call.function.arguments | tojson) }}{%- endfor %}{{- '<|stop|>' }}{%- endfor %}";

pub(super) const MARKS: [(&str, i32); 15] = [
    ("<|user|>", CONTROL_TOKEN),
    ("<|assistant|>", CONTROL_TOKEN),
    ("<|stop|>", CONTROL_TOKEN),
    ("<|other|>", CONTROL_TOKEN),
    ("<reason>", USER_DEFINED_TOKEN),
    ("</reason>", CONTROL_TOKEN),
    ("<|start|>", CONTROL_TOKEN),
    ("<|message|>", CONTROL_TOKEN),
    ("<|eom|>", CONTROL_TOKEN),
    ("<|eot|>", CONTROL_TOKEN),
    ("[THINK]", USER_DEFINED_TOKEN),
    ("[/THINK]", USER_DEFINED_TOKEN),
    ("[TOOL_CALLS]", USER_DEFINED_TOKEN),
    ("[ARGS]", USER_DEFINED_TOKEN),
    ("<tool_call>", USER_DEFINED_TOKEN),
];

/// A kind of marks, and an answer in it: with thinking, then without.
pub(super) struct Kind {
    pub(super) name: &'static str,
    pub(super) template: &'static str,
    pub(super) thinks: &'static str,
    pub(super) answers_at_once: &'static str,
    /// How many tokens of `thinks` are thinking and its marks, and how many
    /// of those open it. Until they all stand there, it could be anything.
    pub(super) thinking_tokens: u32,
    pub(super) opening_tokens: u32,
}

pub(super) const KINDS: [Kind; 3] = [
    Kind {
        name: "marks by the model",
        template: MARKS_BY_THE_MODEL,
        thinks: "<reason>two and two</reason>It is 4.",
        answers_at_once: "It is 4.",
        thinking_tokens: 13,
        opening_tokens: 1,
    },
    Kind {
        name: "opened by the prompt",
        template: OPENED_BY_THE_PROMPT,
        thinks: "two and two</reason>It is 4.",
        answers_at_once: "</reason>It is 4.",
        thinking_tokens: 12,
        opening_tokens: 0,
    },
    Kind {
        name: "messages",
        template: MESSAGES,
        thinks:
            " to=self<|message|>two and two<|eom|><|start|>assistant to=user<|message|>It is 4.",
        answers_at_once: " to=user<|message|>It is 4.",
        thinking_tokens: 21,
        opening_tokens: 9,
    },
];

fn model_of(template: &str) -> Arc<Model> {
    model_with_tokens_and_template(&MARKS, template)
}

#[test]
fn thinking_comes_apart_from_the_answer_whatever_its_marks_are() {
    for kind in KINDS {
        let model = model_of(kind.template);
        let count = |written: &str| tokens_of(&model.language_model, written).len() as u32;

        let thought = received(&model, asked(200), &whole(kind.thinks));
        assert_eq!(
            thought,
            Received {
                reasoning: "two and two".to_string(),
                text: "It is 4.".to_string(),
                calls: Vec::new(),
                tokens: count(kind.thinks),
                reasoning_tokens: kind.thinking_tokens,
                end: Some(Ok("It is 4.".to_string())),
            },
            "{}",
            kind.name
        );

        let at_once = received(&model, asked(200), &whole(kind.answers_at_once));
        assert_eq!(at_once.reasoning, "", "{}", kind.name);
        assert_eq!(
            at_once.end,
            Some(Ok("It is 4.".to_string())),
            "{}",
            kind.name
        );
        assert_eq!(at_once.text, "It is 4.", "{}", kind.name);
    }
}

/// Whatever token ends the answer, the caller has the beginning of the
/// thinking and of the text, no mark, and every token counted once.
#[test]
fn an_answer_cut_anywhere_holds_no_mark() {
    for kind in KINDS {
        let model = model_of(kind.template);
        let tokens = tokens_of(&model.language_model, kind.thinks).len() as u32;
        for limit in 1..tokens {
            let cut = received(&model, asked(limit), kind.thinks);
            let context = format!("{} cut after {limit} tokens: {cut:?}", kind.name);
            assert!("two and two".starts_with(&cut.reasoning), "{context}");
            assert!("It is 4.".starts_with(&cut.text), "{context}");
            assert_eq!(cut.end, Some(Ok(cut.text.clone())), "{context}");
            assert_eq!(cut.tokens, limit, "{context}");
            let thinking_tokens = if limit < kind.opening_tokens {
                0
            } else {
                kind.thinking_tokens.min(limit)
            };
            assert_eq!(cut.reasoning_tokens, thinking_tokens, "{context}");
        }
    }
}

/// specs/0018, CTL-7: a control token that is no mark is no text either.
#[test]
fn a_control_token_in_the_answer_is_no_text() {
    let model = model_of(MARKS_BY_THE_MODEL);
    let written = whole("<reason>two<|other|> and two</reason>It<|other|> is 4.");
    let answer = received(&model, asked(200), &written);
    assert_eq!(answer.reasoning, "two and two");
    assert_eq!(answer.text, "It is 4.");
}

/// An answer may speak of the marks. Spelled in ordinary tokens they are its
/// text, count as no thinking, and are not taken out of it.
#[test]
fn marks_that_are_only_spelled_stay_in_the_answer() {
    let model = model_of(MARKS_BY_THE_MODEL);
    let language_model = &model.language_model;
    let spelled = |text: &str| -> Vec<LmToken> {
        text.chars()
            .flat_map(|letter| tokens_of(language_model, &letter.to_string()))
            .collect()
    };
    let marks = "Use <reason> and </reason>, not <|other|>.";
    for (before, after) in [
        ("<reason>two</reason>", ""),
        ("<reason>two</reason>", "<|other|>"),
    ] {
        let mut tokens = tokens_of(language_model, before);
        let thinking = tokens.len() as u32;
        tokens.extend(spelled(marks));
        tokens.extend(tokens_of(language_model, &whole(after)));
        let answer = received_tokens(&mut engine_of(&model), language_model, asked(400), &tokens);
        assert_eq!(answer.text, marks, "{answer:?}");
        assert_eq!(answer.reasoning, "two", "{answer:?}");
        assert_eq!(answer.reasoning_tokens, thinking, "{answer:?}");
        assert_eq!(answer.end, Some(Ok(marks.to_string())), "{answer:?}");
    }
    let mut thought = tokens_of(language_model, "<reason>");
    thought.extend(spelled("a <tool_call> b"));
    thought.extend(tokens_of(language_model, "</reason>4</s>"));
    let answer = received_tokens(&mut engine_of(&model), language_model, asked(400), &thought);
    assert_eq!(answer.reasoning, "a <tool_call> b", "{answer:?}");
    assert_eq!(
        answer.reasoning_tokens,
        thought.len() as u32 - 2,
        "{answer:?}"
    );
}

/// THK-3: what the model writes is not kept back until the answer ends.
#[test]
fn pieces_go_out_while_the_model_writes() {
    let model = model_of(MARKS_BY_THE_MODEL);
    let language_model = &model.language_model;
    let mut engine = engine_of(&model);
    let mut output = engine.submit_request(FIRST, asked(200));
    let mut pieces = Vec::new();
    for token in tokens_of(language_model, "<reason>abc</reason>de") {
        let active = engine.thread.active.get_mut(&FIRST).expect("it runs");
        active
            .token_selector
            .replace_chain(always(language_model, token));
        engine.thread.step();
        while let Ok(piece) = output.try_recv() {
            match piece {
                WriteOutput::Reasoning(text) => pieces.push(format!("r:{text}")),
                WriteOutput::Token(text) => pieces.push(format!("t:{text}")),
                other => panic!("unexpected {other:?}"),
            }
        }
    }
    let texts: Vec<&String> = pieces.iter().filter(|piece| piece.len() > 2).collect();
    assert!(
        texts.starts_with(&[&"r:a".to_string(), &"r:b".to_string(), &"r:c".to_string()]),
        "{pieces:?}"
    );
    assert!(texts.contains(&&"t:d".to_string()), "{pieces:?}");
}

/// THK-3: reading the answer again costs the same for each token however long
/// the answer is, and none waits for longer than a part in 256 of it.
#[test]
fn a_long_answer_costs_no_more_for_each_token() {
    const TOKENS: usize = 4_000;
    let model = model_of(MARKS_BY_THE_MODEL);
    let language_model = &model.language_model;
    let engine = engine_of(&model);
    let format = engine.thread.thinking_format.as_ref().expect("marks");
    let framed = format
        .first_opening(language_model, &TemplateSettings::none())
        .expect("an opening");
    let mut reader = CallReader::of_thinking(framed.reader, framed.marks);
    let mut read_in_quarter = [0usize; 4];
    let (mut written, mut sent) = (0, 0);
    let texts = std::iter::once("<reason>").chain(std::iter::repeat("a"));
    for (index, text) in texts.take(TOKENS).enumerate() {
        let token = tokens_of(language_model, text)[0];
        written += text.len();
        reader.push_written(text, Some(token));
        let read = reader.newly_read().expect("the answer so far is read");
        if !read.reasoning.is_empty() {
            read_in_quarter[index * 4 / TOKENS] += written;
        }
        sent += read.reasoning.len();
        let waiting = written - "<reason>".len().min(written) - sent;
        assert!(waiting <= written / 256 + 1, "{waiting} of {written} wait");
    }
    assert!(
        read_in_quarter[3] <= read_in_quarter[0] * 2,
        "bytes read again in each quarter: {read_in_quarter:?}"
    );
}

/// A tag or a run of spaces can be a token of its own and is no mark.
#[test]
fn only_marks_have_the_answer_read_at_once() {
    let model = model_of(MARKS_BY_THE_MODEL);
    let engine = engine_of(&model);
    let format = engine.thread.thinking_format.as_ref().expect("marks");
    let marks = format
        .first_opening(&model.language_model, &TemplateSettings::none())
        .expect("an opening")
        .marks;
    assert!(marks.hold("<reason>") && marks.hold("</reason>"));
    for no_mark in ["<table>", "  ", "\n\n", "<|other|>", ""] {
        assert!(!marks.hold(no_mark), "{no_mark:?}");
    }
}

/// THK-5.
#[test]
fn an_earlier_answer_with_its_marks_is_split_before_the_template_reads_it() {
    let model = model_of(OPENED_BY_THE_PROMPT);
    let prompt_of = |earlier: Message| {
        let mut engine = engine_of(&model);
        let request = CompletionRequest {
            history: vec![Message::new_user("Q".to_string()), earlier],
            ..asked(1)
        };
        let _output = engine.submit_request(FIRST, request);
        let active = engine.thread.active.get(&FIRST).expect("it runs");
        active.tokens_so_far().to_vec()
    };
    let apart = Message::new_assistant_with_reasoning("4".to_string(), Some("two".to_string()));
    let with_marks = Message::new_assistant("two</reason>\n4".to_string());
    let plain = Message::new_assistant("4".to_string());
    assert_eq!(prompt_of(with_marks), prompt_of(apart.clone()));
    assert_ne!(prompt_of(apart), prompt_of(plain));
}

/// A call of a model whose thinking the library reads (specs/0170, TCL-5).
#[test]
fn a_call_after_the_thinking_comes_with_the_thinking_apart() {
    let model = model_of(WITH_TOOLS);
    let tools = ToolConversation {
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
        choice: ToolChoice::Auto,
        several_calls: false,
    };
    let request = CompletionRequest {
        tools: Some(tools),
        ..asked(200)
    };
    let written = whole("[THINK]I look.[/THINK][TOOL_CALLS]look_up[ARGS]{\"word\":\"oak\"}");
    let answer = received(&model, request, &written);
    assert_eq!(answer.reasoning, "I look.", "{answer:?}");
    assert_eq!(answer.text, "", "{answer:?}");
    assert_eq!(
        answer.calls,
        [ToolCall {
            name: "look_up".to_string(),
            arguments: json!({ "word": "oak" }),
        }]
    );
}

/// THK-6: an answer that could only be read wrongly is refused, not mixed up.
#[test]
fn a_prompt_whose_opening_the_library_does_not_know_is_refused() {
    let model = model_of(OPENED_BY_THE_PROMPT);
    let other = model_of(MARKS_BY_THE_MODEL);
    let mut engine = engine_of(&model);
    engine.thread.thinking_format = engine_of(&other).thread.thinking_format;
    let (output, start) = engine.submit_and_hear_the_start(FIRST, asked(10));
    drop(output);
    let refusal = start.expect_err("the request is refused").to_string();
    assert!(refusal.contains("thinking would begin"), "{refusal}");
    assert!(!refusal.contains("a question"), "{refusal}");
}

/// A model that thinks in the way the engine always read, or not at all,
/// takes no new way.
#[test]
fn a_model_read_as_before_has_no_marks_of_its_own() {
    const PLAIN: &str = "{%- for message in messages %}{{- message.role + ':' + message.content }}{%- endfor %}{%- if add_generation_prompt %}{{- 'assistant:' }}{%- endif %}";
    let plain = model_of(PLAIN);
    assert!(engine_of(&plain).thread.thinking_format.is_none());

    let think_blocks = MARKS_BY_THE_MODEL
        .replace("<reason>", "<think>")
        .replace("</reason>", "</think>");
    let tokens = [
        ("<think>", USER_DEFINED_TOKEN),
        ("</think>", USER_DEFINED_TOKEN),
        ("<|assistant|>", CONTROL_TOKEN),
        ("<|user|>", CONTROL_TOKEN),
        ("<|stop|>", CONTROL_TOKEN),
    ];
    let thinking = model_with_tokens_and_template(&tokens, &think_blocks);
    let engine = engine_of(&thinking);
    assert!(engine.thread.thinking_format.is_none());
    assert!(engine.thread.reasoning_format.is_some());
}

/// A vocabulary can hold `<think>` from an earlier model of the family.
#[test]
fn the_template_and_not_the_vocabulary_says_how_a_model_thinks() {
    let mut tokens = MARKS.to_vec();
    tokens.extend([
        ("<think>", USER_DEFINED_TOKEN),
        ("</think>", USER_DEFINED_TOKEN),
    ]);
    let model = model_with_tokens_and_template(&tokens, MARKS_BY_THE_MODEL);
    let written = whole("<reason>two and two</reason>It is 4.");
    let answer = received(&model, asked(200), &written);
    assert_eq!(answer.reasoning, "two and two");
    assert_eq!(answer.text, "It is 4.");
}

/// THK-1: this template opens the answer with a mark the library's reader
/// does not expect there, so what it returned would be wrong.
#[test]
fn a_reader_that_fails_its_trial_is_not_used_and_the_log_says_so() {
    let opened = [
        WITH_TOOLS,
        "{%- if add_generation_prompt %}{{- '<|assistant|>' }}{%- endif %}",
    ]
    .concat();
    let model = model_of(&opened);
    let log = log_while(|| {
        assert!(engine_of(&model).thread.thinking_format.is_none());
    });
    assert!(log.contains("marks the engine cannot read"), "{log}");

    let log = log_while(|| {
        assert!(engine_of(&model_of(WITH_TOOLS))
            .thread
            .thinking_format
            .is_some());
    });
    assert!(log.contains("marks of the model's own"), "{log}");
}

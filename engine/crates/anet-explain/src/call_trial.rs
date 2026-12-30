//! Whether the library's reader finds a call that a model starts inside its
//! thinking (specs/0190, THK-7), tried once with a call the template itself
//! writes.

use std::collections::HashMap;

use anet_lm::model::LmModel;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::framed_thinking::{as_a_model_writes_it, TRIAL_THOUGHT};
use crate::own_tool_format::{
    trial_messages, trial_tools, Choice, OwnToolFormat, RenderedConversation, THINKING_VARIABLE,
    TRIAL_TOOL,
};
use crate::template::TemplateSettings;

#[derive(Debug, Deserialize)]
struct ReadTrial {
    reasoning_content: String,
    tool_calls: Vec<ReadCall>,
}

#[derive(Debug, Deserialize)]
struct ReadCall {
    name: String,
}

impl OwnToolFormat {
    pub(crate) fn finds_a_call_in_thinking(&self, model: &LmModel) -> bool {
        self.call_found_in_thinking(model).is_some()
    }

    /// An answer that calls the trial tool inside its thinking and in which the
    /// reader finds the call.
    pub(crate) fn call_found_in_thinking(&self, model: &LmModel) -> Option<String> {
        let variables = HashMap::from([(THINKING_VARIABLE.to_string(), true)]);
        let settings = TemplateSettings {
            variables: Some(&variables),
            ..TemplateSettings::none()
        };
        let tools = trial_tools();
        let mut messages = trial_messages();
        let (asked, reader) = self
            .rendered_with_reader(&messages, &tools, Choice::Free, false, &settings)
            .ok()?;
        if !asked.thinks || asked.call_name_first {
            return None;
        }
        messages.push(answer_with_a_call());
        let (answered, _) = self
            .rendered_with_reader(&messages, &tools, Choice::Free, false, &settings)
            .ok()?;
        let answer = [
            opening_by_the_model(&asked),
            TRIAL_THOUGHT,
            call_as_written(&asked, &answered.prompt)?,
        ]
        .concat();
        let (written, tokens, ends) = as_a_model_writes_it(model, &answer)?;
        // What ends the turn in the template is no part of the answer, so the
        // answer is read without its last tokens, one more each time.
        (1..=tokens.len()).rev().find_map(|count| {
            let end = ends[count - 1];
            let read = reader
                .read(&written[..end], &tokens[..count], &ends[..count], false)
                .ok()
                .and_then(|read| serde_json::from_str::<ReadTrial>(&read).ok())?;
            let is_found = read.reasoning_content.trim() == TRIAL_THOUGHT
                && matches!(&read.tool_calls[..], [call] if call.name == TRIAL_TOOL);
            is_found.then(|| written[..end].to_string())
        })
    }
}

fn answer_with_a_call() -> Value {
    json!({
        "role": "assistant",
        "content": "",
        "reasoning_content": TRIAL_THOUGHT,
        "tool_calls": [{
            "id": "trial0001",
            "type": "function",
            "function": { "name": TRIAL_TOOL, "arguments": { "text": "trial" } }
        }]
    })
}

fn opening_by_the_model(asked: &RenderedConversation) -> &str {
    let opening = asked.thinking_start.trim();
    if asked.prompt.trim_end().ends_with(opening) {
        ""
    } else {
        opening
    }
}

/// What the template writes from the start of the call on. What it writes
/// between the thinking and the call may itself end the thinking, as the
/// opening of an answer does, and is left out.
fn call_as_written<'text>(
    asked: &RenderedConversation,
    answered: &'text str,
) -> Option<&'text str> {
    let shared = asked
        .prompt
        .char_indices()
        .zip(answered.chars())
        .take_while(|((_, asked), answered)| asked == answered)
        .last()
        .map_or(0, |((at, last), _)| at + last.len_utf8());
    let answer = &answered[shared..];
    let words = asked.call_words();
    let call_at = words.iter().filter_map(|word| answer.find(word)).min()?;
    Some(&answer[call_at..])
}

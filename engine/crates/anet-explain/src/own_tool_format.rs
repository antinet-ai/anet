//! The tool format a model brings in its chat template (specs/0170, TCL-1 and TCL-2): whether it
//! has one, the prompt of a conversation with tools, and what binds and reads the calls.

use std::collections::HashSet;

use anet_gguf::{GgufError, GgufHeader, MetadataArray, MetadataValue};
use anet_lm::model::{AddBos, LmModel};
use anet_lm::token::LmToken;
use anet_lm::token_type::LmTokenAttr;
use anet_lm::tool_format::{RenderedTools, ToolAnswerReader, ToolFormat, ToolFormatError};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::call_constraint::CallConstraint;
use crate::errors::ToolCallError;
use crate::template::TemplateSettings;
use crate::tool_conversation::{
    role_of, MessageRole, ToolChoice, ToolConversation, CALLS_KEY, CONTENT_KEY, FAILED_RESULT_KEY,
    REASONING_KEY,
};
use crate::tool_schema::{with_any_arguments, with_loosened_parameters, without_unsafe_patterns};

const CHAT_TEMPLATE_KEY: &str = "tokenizer.chat_template";
pub(crate) const TRIAL_TOOL: &str = "anet_trial_tool";
pub(crate) const THINKING_VARIABLE: &str = "enable_thinking";
const REASONING_EFFORT_VARIABLE: &str = "reasoning_effort";

/// What the library returns for one rendered conversation.
#[derive(Debug, Deserialize)]
pub(crate) struct RenderedConversation {
    pub(crate) prompt: String,
    /// The formats the template read the time in.
    time_formats: Vec<String>,
    grammar: String,
    grammar_lazy: bool,
    /// Whether a grammar that is not lazy takes any text until a call starts.
    grammar_scans: bool,
    triggers: Vec<CallTrigger>,
    /// Whether a tool's name stands before what starts its call.
    pub(crate) call_name_first: bool,
    /// The end of the prompt that opens the answer.
    pub(crate) generation_prompt: String,
    /// Whether the model thinks, and what starts and ends its thinking
    /// (specs/0190, THK-1).
    pub(crate) thinks: bool,
    pub(crate) thinking_start: String,
    pub(crate) thinking_ends: Vec<String>,
}

impl RenderedConversation {
    /// The words that start a call.
    pub(crate) fn call_words(&self) -> Vec<String> {
        self.triggers
            .iter()
            .filter_map(|trigger| trigger.word.as_deref())
            .map(|word| word.trim().to_string())
            .filter(|word| !word.is_empty())
            .collect()
    }
}

/// What starts a call: a word, or a pattern where the format has no fixed word.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct CallTrigger {
    pub(crate) word: Option<String>,
    pub(crate) pattern: String,
}

/// What an answer to a request with tools is held to.
#[derive(Debug)]
pub(crate) struct RenderedCalls {
    pub(crate) grammar: String,
    pub(crate) triggers: Vec<CallTrigger>,
    pub(crate) generation_prompt: String,
}

/// The text of a conversation with tools, and the part of it that opens the answer.
pub(crate) struct ToolPrompt {
    pub(crate) text: String,
    pub(crate) opening: String,
}

/// How an answer with tools in effect is generated and read.
pub(crate) struct CallReading {
    /// `None` where the format has nothing that starts a call, so that nothing can bind it
    /// (TCL-3).
    pub(crate) constraint: Option<CallConstraint>,
    /// Whether the constraint speaks of the whole turn, its thinking included.
    pub(crate) covers_the_turn: bool,
    pub(crate) reader: ToolAnswerReader,
    /// By what the text of an answer is told from a call; empty where only the
    /// format's own reader can tell.
    pub(crate) text_ends_at: Vec<CallTrigger>,
}

/// Whether the model of a file brings its own tool format, from the file's header alone (TCL-1).
pub fn has_own_tool_format(header: &GgufHeader) -> Result<bool, GgufError> {
    let Some(template) = header.string(CHAT_TEMPLATE_KEY)? else {
        return Ok(false);
    };
    let bos_token = special_token(header, "tokenizer.ggml.bos_token_id")?;
    let eos_token = special_token(header, "tokenizer.ggml.eos_token_id")?;
    Ok(OwnToolFormat::of(template, bos_token, eos_token, None).is_some())
}

/// The text of the token a header key names; empty where the file names none, as the runtime reads
/// it.
fn special_token<'header>(
    header: &'header GgufHeader,
    id_key: &str,
) -> Result<&'header str, GgufError> {
    let Some(id) = header.u32(id_key)? else {
        return Ok("");
    };
    let text = match header.get("tokenizer.ggml.tokens") {
        Some(MetadataValue::Array(MetadataArray::String(tokens))) => {
            usize::try_from(id).ok().and_then(|index| tokens.get(index))
        }
        _ => None,
    };
    Ok(text.map_or("", String::as_str))
}

pub(crate) struct OwnToolFormat {
    format: ToolFormat,
}

impl OwnToolFormat {
    /// The tool format of `template`, or `None` when it has none: a trial tool must reach the
    /// prompt, and the library must build a grammar for a call to it (TCL-1).
    pub(crate) fn of(
        template: &str,
        bos_token: &str,
        eos_token: &str,
        model: Option<&LmModel>,
    ) -> Option<Self> {
        let format = ToolFormat::new(template, bos_token, eos_token, model).ok()?;
        let own = Self { format };
        let rendered = own
            .rendered(
                &trial_messages(),
                &trial_tools(),
                Choice::Required,
                false,
                &TemplateSettings::none(),
            )
            .ok()?;
        let has_one = rendered.prompt.contains(TRIAL_TOOL) && !rendered.grammar.is_empty();
        has_one.then_some(own)
    }

    fn rendered(
        &self,
        messages: &[Value],
        tools: &[Value],
        choice: Choice,
        several_calls: bool,
        settings: &TemplateSettings<'_>,
    ) -> Result<RenderedConversation, ToolCallError> {
        self.rendered_with_reader(messages, tools, choice, several_calls, settings)
            .map(|(rendered, _)| rendered)
    }

    pub(crate) fn rendered_with_reader(
        &self,
        messages: &[Value],
        tools: &[Value],
        choice: Choice,
        several_calls: bool,
        settings: &TemplateSettings<'_>,
    ) -> Result<(RenderedConversation, ToolAnswerReader), ToolCallError> {
        let asked = Asked {
            messages,
            tools,
            choice,
            several_calls,
            continues_the_last_message: false,
        };
        render_by_the_library(&self.format, &asked, settings)
    }

    /// The prompt of `messages` with the conversation's tools.
    pub(crate) fn prompt(
        &self,
        messages: &[Value],
        tools: &[Value],
        settings: &TemplateSettings<'_>,
    ) -> Result<ToolPrompt, ToolCallError> {
        let messages: Vec<Value> = messages.iter().map(as_the_template_reads_it).collect();
        let rendered = self.rendered(&messages, tools, Choice::NoCall, false, settings)?;
        Ok(ToolPrompt {
            text: rendered.prompt,
            opening: rendered.generation_prompt,
        })
    }

    /// What binds and reads the calls of an answer. The tools' own schemas are tried first; where
    /// the library cannot build a grammar for them, looser ones bind what they can, and the
    /// service's check of each call does the rest (TCL-4).
    pub(crate) fn call_reading(
        &self,
        model: &LmModel,
        conversation: &ToolConversation,
        settings: &TemplateSettings<'_>,
    ) -> Result<CallReading, ToolCallError> {
        let messages: Vec<Value> = conversation
            .messages
            .iter()
            .map(as_the_template_reads_it)
            .collect();
        let tools = without_unsafe_patterns(&conversation.callable_tools());
        let attempt =
            |tools: &[Value]| self.reading_of(model, &messages, tools, conversation, settings);
        attempt(&tools)
            .or_else(|_| attempt(&with_loosened_parameters(&tools)))
            .or_else(|_| attempt(&with_any_arguments(&tools)))
    }

    fn reading_of(
        &self,
        model: &LmModel,
        messages: &[Value],
        tools: &[Value],
        conversation: &ToolConversation,
        settings: &TemplateSettings<'_>,
    ) -> Result<CallReading, ToolCallError> {
        let several_calls = conversation.several_calls;
        let free =
            self.rendered_with_reader(messages, tools, Choice::Free, several_calls, settings)?;
        let must_call = match &conversation.choice {
            ToolChoice::Auto | ToolChoice::NoCall => false,
            ToolChoice::Required | ToolChoice::Named(_) => true,
        };
        let triggers = free.0.triggers.clone();
        let text_ends_at = if free.0.call_name_first {
            Vec::new()
        } else {
            triggers.clone()
        };
        let (rendered, reader) = if must_call {
            self.rendered_with_reader(messages, tools, Choice::Required, several_calls, settings)?
        } else {
            free
        };
        let calls = RenderedCalls {
            grammar: rendered.grammar,
            triggers: rendered.triggers,
            generation_prompt: rendered.generation_prompt,
        };
        let constraint = if conversation.choice == ToolChoice::NoCall {
            Some(CallConstraint::without_calls(model, &calls)?)
        } else if must_call {
            if calls.grammar.is_empty() || rendered.grammar_lazy {
                return Err(ToolCallError::Grammar);
            }
            Some(CallConstraint::of_a_must(model, &calls, &triggers)?)
        } else if calls.grammar.is_empty() {
            None
        } else if !rendered.grammar_lazy {
            Some(CallConstraint::from_the_first_token(model, &calls)?)
        } else if calls.triggers.is_empty() {
            None
        } else {
            Some(CallConstraint::from_the_first_call(model, &calls)?)
        };
        let finds_the_calls_itself = rendered.grammar_lazy || rendered.grammar_scans;
        let binds_calls = constraint.is_some() && conversation.choice != ToolChoice::NoCall;
        Ok(CallReading {
            constraint,
            covers_the_turn: must_call || (binds_calls && !finds_the_calls_itself),
            reader,
            text_ends_at,
        })
    }

    /// The tokens only the template may write to mark a call or a result (TCL-7): those it writes
    /// around a trial call and its result that are not ordinary text, and the single tokens that
    /// start a call. The reasoning markers are left out, since a result may well quote them.
    pub(crate) fn marker_tokens(
        &self,
        model: &LmModel,
        reasoning_markers: &[LmToken],
    ) -> Result<HashSet<LmToken>, ToolCallError> {
        let mut messages = trial_messages();
        messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "trial0001",
                "type": "function",
                "function": { "name": TRIAL_TOOL, "arguments": { "text": "trial" } }
            }]
        }));
        messages.push(json!({
            "role": "tool",
            "name": TRIAL_TOOL,
            "tool_call_id": "trial0001",
            "content": "trial"
        }));
        let rendered = self.rendered(
            &messages,
            &trial_tools(),
            Choice::Free,
            false,
            &TemplateSettings::none(),
        )?;
        let tokens_of = |text: &str| {
            model
                .str_to_token(text, AddBos::Never)
                .map_err(|_| ToolCallError::Tokens)
        };
        let mut markers = HashSet::new();
        for token in tokens_of(&rendered.prompt)? {
            if model.token_attr(token).contains(LmTokenAttr::UserDefined)
                && !is_whitespace(model, token)?
            {
                markers.insert(token);
            }
        }
        markers.extend(single_tokens_of(model, &rendered.triggers)?);
        for marker in reasoning_markers {
            markers.remove(marker);
        }
        Ok(markers)
    }

    /// The single tokens that start a call and that no ordinary text holds (TCL-16).
    pub(crate) fn call_start_tokens(&self, model: &LmModel) -> Result<Vec<LmToken>, ToolCallError> {
        let rendered = self.rendered(
            &trial_messages(),
            &trial_tools(),
            Choice::Free,
            false,
            &TemplateSettings::none(),
        )?;
        call_starts_among(model, &rendered.triggers)
    }
}

/// Of the words of `triggers` those that are one token no ordinary text holds.
pub(crate) fn call_starts_among(
    model: &LmModel,
    triggers: &[CallTrigger],
) -> Result<Vec<LmToken>, ToolCallError> {
    let mut starts = single_tokens_of(model, triggers)?;
    starts.retain(|token| {
        let attributes = model.token_attr(*token);
        attributes.contains(LmTokenAttr::Control) || attributes.contains(LmTokenAttr::UserDefined)
    });
    Ok(starts)
}

/// The words of `triggers` that are one token each.
fn single_tokens_of(
    model: &LmModel,
    triggers: &[CallTrigger],
) -> Result<Vec<LmToken>, ToolCallError> {
    let mut single_tokens = Vec::new();
    for word in triggers
        .iter()
        .filter_map(|trigger| trigger.word.as_deref())
    {
        let tokens = model
            .str_to_token(word.trim(), AddBos::Never)
            .map_err(|_| ToolCallError::Tokens)?;
        if let [token] = tokens.as_slice() {
            single_tokens.push(*token);
        }
    }
    Ok(single_tokens)
}

fn is_whitespace(model: &LmModel, token: LmToken) -> Result<bool, ToolCallError> {
    let text = model
        .token_to_piece_bytes(token, 256, true, None)
        .map_err(|_| ToolCallError::Tokens)?;
    Ok(text.iter().all(u8::is_ascii_whitespace))
}

/// What the library is asked to render.
pub(crate) struct Asked<'request> {
    pub(crate) messages: &'request [Value],
    pub(crate) tools: &'request [Value],
    pub(crate) choice: Choice,
    pub(crate) several_calls: bool,
    /// Whether the generation prompt holds the last message, an
    /// assistant's, as the model would have written it.
    pub(crate) continues_the_last_message: bool,
}

pub(crate) fn render_by_the_library(
    format: &ToolFormat,
    asked: &Asked<'_>,
    settings: &TemplateSettings<'_>,
) -> Result<(RenderedConversation, ToolAnswerReader), ToolCallError> {
    let mut variables = serde_json::Map::new();
    for (name, value) in settings.variables.into_iter().flatten() {
        variables.insert(name.clone(), Value::Bool(*value));
    }
    if let Some(effort) = settings.reasoning_effort {
        variables.insert(REASONING_EFFORT_VARIABLE.to_string(), Value::from(effort));
    }
    let thinks = variables.get(THINKING_VARIABLE) != Some(&Value::Bool(false));
    let request = json!({
        "messages": asked.messages,
        "tools": asked.tools,
        "tool_choice": asked.choice.name(),
        "parallel_tool_calls": asked.several_calls,
        "enable_thinking": thinks,
        "template_variables": variables,
        "time": settings.clock.time().seconds(),
        "continue_last_message": asked.continues_the_last_message,
    });
    let RenderedTools { json, reader } = format
        .render(&request.to_string())
        .map_err(ToolCallError::from)?;
    let rendered: RenderedConversation =
        serde_json::from_str(&json).map_err(|_| ToolCallError::Render)?;
    for format in &rendered.time_formats {
        settings.clock.note_read(format.clone());
    }
    Ok((rendered, reader))
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Choice {
    NoCall,
    Free,
    Required,
}

impl Choice {
    fn name(self) -> &'static str {
        match self {
            Self::NoCall => "none",
            Self::Free => "auto",
            Self::Required => "required",
        }
    }
}

pub(crate) fn trial_messages() -> Vec<Value> {
    vec![json!({ "role": "user", "content": "trial" })]
}

pub(crate) fn trial_tools() -> Vec<Value> {
    vec![json!({
        "type": "function",
        "function": {
            "name": TRIAL_TOOL,
            "description": "trial",
            "parameters": {
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"]
            }
        }
    })]
}

/// A message in the fields chat templates know. None of them has one for a call that failed, so
/// the result itself says it.
fn as_the_template_reads_it(message: &Value) -> Value {
    let mut message = message.clone();
    if role_of(&message) == MessageRole::Tool && message[FAILED_RESULT_KEY] == Value::Bool(true) {
        message[CONTENT_KEY] =
            Value::String(json!({ "error": message[CONTENT_KEY].clone() }).to_string());
    }
    if let Some(fields) = message.as_object_mut() {
        fields.remove(FAILED_RESULT_KEY);
    }
    message
}

/// Every text of the tools, calls and results of a conversation, keys included: the fields a
/// token of the format may not be spelled in (TCL-7).
pub(crate) fn tool_texts<'texts>(
    tools: &'texts [Value],
    messages: &'texts [Value],
) -> Vec<&'texts str> {
    let mut texts = Vec::new();
    for tool in tools {
        push_texts(tool, &mut texts);
    }
    for message in messages {
        if let Some(calls) = message.get(CALLS_KEY) {
            push_texts(calls, &mut texts);
        }
        if role_of(message) == MessageRole::Tool {
            push_texts(message, &mut texts);
        }
    }
    texts
}

fn push_texts<'value>(value: &'value Value, texts: &mut Vec<&'value str>) {
    match value {
        Value::String(text) => texts.push(text),
        Value::Array(items) => items.iter().for_each(|item| push_texts(item, texts)),
        Value::Object(fields) => {
            for (key, field) in fields {
                texts.push(key);
                push_texts(field, texts);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// `messages` with every text a person or a program wrote replaced by `placeholder`, which shows
/// the control tokens the template writes by itself (specs/0018, CTL-1).
pub(crate) fn with_placeholder_texts(messages: &[Value], placeholder: &str) -> Vec<Value> {
    messages
        .iter()
        .map(|message| {
            let mut message = message.clone();
            for key in [CONTENT_KEY, REASONING_KEY] {
                if let Some(Value::String(text)) = message.get_mut(key) {
                    if !text.is_empty() {
                        *text = placeholder.to_string();
                    }
                }
            }
            message
        })
        .collect()
}

impl From<ToolFormatError> for ToolCallError {
    fn from(error: ToolFormatError) -> Self {
        match error {
            ToolFormatError::Template | ToolFormatError::Render => Self::Render,
            ToolFormatError::Answer => Self::Answer,
            ToolFormatError::Grammar => Self::Grammar,
            ToolFormatError::NulByte | ToolFormatError::NotUtf8 => Self::Text,
        }
    }
}

#[cfg(test)]
#[path = "tool_prompts_corpus_tests.rs"]
mod tool_prompts_corpus;

#[cfg(test)]
#[path = "own_tool_format_tests.rs"]
mod tests;

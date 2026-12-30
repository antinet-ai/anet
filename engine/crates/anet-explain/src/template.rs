//! A model's chat template: what it reads of a conversation and the text it
//! makes of it (specs/0026, specs/0139, specs/0176, specs/0183).

use std::collections::HashMap;

use anet_lm::model::LmModel;
use anet_lm::token::LmToken;
use minijinja::value::Value;
use minijinja::{Error, ErrorKind};

use crate::chat::{Message, Role};
use crate::errors::SelectTemplateError;
use crate::template_clock::{RenderingTime, TemplateClock};
use crate::template_environment::CompiledTemplate;
pub use crate::template_environment::TemplateRefusal;
use crate::template_markers::prepare_template_text;

/// The variables templates read the request's reasoning effort from.
const REASONING_EFFORT_VARIABLES: [&str; 2] = ["reasoning_effort", "reasoning_strength"];

/// A content no template writes by itself, looked for in the probe render.
const PROBE_CONTENT: &str = "anet-probe-\u{E001}";

/// The settings of a request that its template reads.
pub struct TemplateSettings<'request> {
    pub variables: Option<&'request HashMap<String, bool>>,
    /// The word given to a template that reads one, under each name it reads
    /// (specs/0190, THK-21).
    pub reasoning_effort: Option<&'request str>,
    /// What the template takes for the present (specs/0176, RDO-6).
    pub clock: TemplateClock,
}

impl TemplateSettings<'_> {
    pub fn none() -> TemplateSettings<'static> {
        TemplateSettings {
            variables: None,
            reasoning_effort: None,
            clock: TemplateClock::at(RenderingTime::now()),
        }
    }
}

/// How a template reads a message's content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContentShape {
    Text,
    /// A list of typed parts, as many vision templates have it; every
    /// content is then given as one text part (specs/0026, VIS-3).
    Parts,
}

pub struct ChatTemplate {
    compiled: CompiledTemplate,
    source: String,
    bos_token: String,
    eos_token: String,
    content_shape: ContentShape,
    effort_variables: Vec<&'static str>,
}

impl ChatTemplate {
    /// Compiles the template and learns by a trial which shape of content
    /// it reads. One that writes a user's message in neither is refused.
    pub fn new(template: &str, bos_token: &str, eos_token: &str) -> Result<Self, Error> {
        let source = prepare_template_text(template).into_owned();
        let mut loaded = Self {
            compiled: CompiledTemplate::new(source.clone())?,
            effort_variables: REASONING_EFFORT_VARIABLES
                .into_iter()
                .filter(|variable| source.contains(variable))
                .collect(),
            source,
            bos_token: bos_token.to_string(),
            eos_token: eos_token.to_string(),
            content_shape: ContentShape::Text,
        };
        if loaded.writes_a_users_message().unwrap_or(false) {
            return Ok(loaded);
        }
        loaded.content_shape = ContentShape::Parts;
        if loaded.writes_a_users_message()? {
            return Ok(loaded);
        }
        Err(Error::new(
            ErrorKind::InvalidOperation,
            "the chat template writes a user message's content neither as a string nor as typed parts",
        ))
    }

    fn writes_a_users_message(&self) -> Result<bool, Error> {
        let message = Message::new_user(PROBE_CONTENT.to_string());
        let rendered = self.render(&[message], &TemplateSettings::none())?;
        Ok(rendered.contains(PROBE_CONTENT))
    }

    pub(crate) fn bos_token(&self) -> &str {
        &self.bos_token
    }

    pub(crate) fn eos_token(&self) -> &str {
        &self.eos_token
    }

    /// The template's text as it is compiled.
    pub fn source(&self) -> &str {
        &self.source
    }

    pub(crate) fn reads_an_effort(&self) -> bool {
        !self.effort_variables.is_empty()
    }

    /// Whether contents reach the template as typed parts.
    pub fn typed_content(&self) -> bool {
        self.content_shape == ContentShape::Parts
    }

    /// The conversation's text, with the opening of an answer where its last
    /// message is the user's.
    pub fn render(
        &self,
        messages: &[Message],
        settings: &TemplateSettings<'_>,
    ) -> Result<String, Error> {
        let awaits_an_answer = messages
            .last()
            .is_some_and(|message| *message.role() == Role::User);
        self.render_with_opening(messages, settings, awaits_an_answer)
    }

    /// As [`Self::render`], without the opening of the answer (specs/0176).
    pub(crate) fn render_without_opening(
        &self,
        messages: &[Message],
        settings: &TemplateSettings<'_>,
    ) -> Result<String, Error> {
        self.render_with_opening(messages, settings, false)
    }

    fn render_with_opening(
        &self,
        messages: &[Message],
        settings: &TemplateSettings<'_>,
        with_opening: bool,
    ) -> Result<String, Error> {
        let messages: Vec<Value> = messages
            .iter()
            .map(|message| message_value(message, self.content_shape))
            .collect();
        let own = [
            ("messages", Value::from(messages)),
            ("add_generation_prompt", Value::from(with_opening)),
            ("bos_token", Value::from(self.bos_token.as_str())),
            ("eos_token", Value::from(self.eos_token.as_str())),
            ("strftime_now", strftime_now(&settings.clock)),
        ];
        let from_the_request = settings
            .variables
            .into_iter()
            .flatten()
            .map(|(name, value)| (name.as_str(), Value::from(*value)));
        let effort = settings.reasoning_effort.into_iter().flat_map(|word| {
            self.effort_variables
                .iter()
                .map(move |variable| (*variable, Value::from(word)))
        });
        let variables = own.into_iter().chain(from_the_request).chain(effort);
        self.compiled.render(Value::from_iter(variables))
    }
}

/// One message as the template reads it. Reasoning is given under both names
/// templates read it by (specs/0139, RSN-7).
fn message_value(message: &Message, shape: ContentShape) -> Value {
    let content = match shape {
        ContentShape::Text => Value::from(message.content()),
        ContentShape::Parts => Value::from(vec![Value::from_iter([
            ("type", "text"),
            ("text", message.content()),
        ])]),
    };
    let mut fields = vec![
        ("role", Value::from(message.role().template_name())),
        ("content", content),
    ];
    if let Some(reasoning) = message.reasoning() {
        fields.extend(["reasoning_content", "thinking"].map(|name| (name, Value::from(reasoning))));
    }
    Value::from_iter(fields)
}

/// The function a template asks for the time with, which answers with
/// `clock`'s (specs/0176, RDO-6).
fn strftime_now(clock: &TemplateClock) -> Value {
    let clock = clock.clone();
    Value::from_function(move |format: String| {
        clock.read(&format).ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidOperation,
                format!("strftime_now cannot write the time as {format:?}"),
            )
        })
    })
}

/// The chat template a model's file carries.
pub fn select_template(model: &LmModel) -> Result<ChatTemplate, SelectTemplateError> {
    let template = model.chat_template(None)?;
    let written = |token: LmToken| {
        model.token_to_piece(token, &mut encoding_rs::UTF_8.new_decoder(), true, None)
    };
    let bos_token = written(model.token_bos())?;
    let eos_token = written(model.token_eos())?;
    Ok(ChatTemplate::new(
        template.to_str()?,
        &bos_token,
        &eos_token,
    )?)
}

#[cfg(test)]
#[path = "template_tests.rs"]
mod tests;

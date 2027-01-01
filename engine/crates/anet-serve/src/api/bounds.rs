//! Every request is bounded before anything of it reaches the runtime
//! (specs/0015, SRV-10, SRV-11; specs/0023, VEN-13, VEN-14): named fields
//! only, each number within the site's limits, a JSON schema within its
//! depth and size, tool calls and results rendered as plain content, and
//! the sampler built here from those values alone.

use super::long_conversation::AnswerRoom;
use super::media_room;
use super::sampling_fields::{DrawnWith, NamedSampling};
use super::store_model_name;
use super::thinking_budget::{
    AnswerLimit, ThinkingRequest, asked_effort, bound_thinking_budget, from_chat_fields,
    names_its_thinking_tokens,
};
use super::tools::{self, ToolPlan, ToolResponse};
use super::types::{ApiMessage, ChatCompletionRequest, StopSpec};
use crate::engine::{CompletionOptions, Conversation};
use crate::errors::ServeError;
use crate::sampling::{ModelsValues, engines_own};
use anet_explain::chat::Message;
use anet_explain::chat::{MediaItem, MediaKind};
use anet_explain::grammar_engine::{GrammarSource, check_json_schema};
use anet_explain::sampler_config::SamplerConfig;
use anet_explain::tokenizer::Tokenizer;
use anet_explain::tool_conversation::{ToolChoice, ToolConversation};
use anet_trust::SamplingValue;
use anet_trust::ServeSettings;
use anet_trust::Sha256Digest;
use base64::Engine as _;
use std::collections::HashMap;
use std::num::NonZeroU32;

pub const MAX_STOP_STRINGS: usize = 4;
pub const MAX_STOP_BYTES: usize = 64;
pub const MAX_TEMPLATE_VARIABLES: usize = 16;
pub const MAX_TEMPLATE_VARIABLE_NAME_BYTES: usize = 64;
pub const MAX_MODEL_NAME_BYTES: usize = 128;
/// The template setting that switches a model's thinking on or off.
const THINKING_VARIABLE: &str = "enable_thinking";
/// The seed some runtimes read as "draw one yourself" and others as any seed,
/// so none of them is ever given it.
const RUNTIME_DRAWS_SEED: u32 = u32::MAX;

pub struct BoundedRequest {
    pub model: String,
    pub conversation: Conversation,
    pub options: CompletionOptions,
    pub stream: bool,
    pub stop: Vec<String>,
    /// Present when tools are in effect (VEN-15).
    pub tool_plan: Option<ToolPlan>,
    /// The values the answer is drawn with: those the request names, and
    /// the engine's own until [`Self::with_the_models_values`] has put the
    /// model's in their place (specs/0202, SMP-1).
    pub drawn_with: DrawnWith,
    named_sampling: NamedSampling,
    asked_answer: AskedAnswer,
}

/// What a request asked of its answer's length, kept for the limit of the
/// model it is then given to.
struct AskedAnswer {
    tokens: Option<u32>,
    thinking: Option<ThinkingRequest>,
    room: Option<AnswerRoom>,
}

impl BoundedRequest {
    /// Holds the answer to `most_tokens` where that is less than it was
    /// bounded by: a model's limit is known once it is loaded, and it may
    /// have been given a shorter context than planned (specs/0182, RFW-7).
    pub fn within_the_models_limit(&mut self, most_tokens: u32) -> Result<(), ServeError> {
        if self.options.max_tokens.get() <= most_tokens {
            return Ok(());
        }
        let limit = AnswerLimit::of(self.asked_answer.tokens, most_tokens);
        let max_tokens =
            NonZeroU32::new(limit.in_effect).ok_or_else(|| bound("max_tokens", "zero"))?;
        let thinking = bound_thinking_budget(self.asked_answer.thinking.clone(), limit)?;
        if let Some(tokens) = thinking {
            self.options.sampler = self.options.sampler.clone().with_thinking_budget(tokens);
        }
        self.options.max_tokens = max_tokens;
        self.options.refuse_without_room_for =
            self.asked_answer.room.map(|room| room.tokens(max_tokens));
        Ok(())
    }

    /// Takes each value the request does not name from the model's own
    /// (specs/0202, SMP-1 and SMP-2): the set for answers without thinking
    /// where the answer is made with thinking switched off (SMP-10), and no
    /// value beyond a temperature, `top_p` and `top_k` for a model whose
    /// runtime applies those alone (SMP-23).
    pub fn with_the_models_values(&mut self, models: &ModelsValues, applies_three_only: bool) {
        let set = models.for_an_answer(self.thinking_is_off());
        self.drawn_with = self
            .named_sampling
            .completed_from(Some(set), applies_three_only);
        self.options.sampler = self.drawn_with.steps_of(self.options.sampler.clone());
    }

    /// Whether the chat template is told to leave thinking out, by the
    /// request, by the effort it asks for or by the site's setting.
    fn thinking_is_off(&self) -> bool {
        self.options
            .template_variables
            .as_ref()
            .and_then(|variables| variables.get(THINKING_VARIABLE))
            == Some(&false)
    }

    /// What the unpacked media of the request take.
    pub(super) fn media_bytes(&self) -> u64 {
        self.conversation
            .media
            .iter()
            .map(|item| match &item.kind {
                MediaKind::Image { rgb, .. } => rgb.len() as u64,
                MediaKind::Audio { samples, .. } => size_of_val(samples.as_slice()) as u64,
            })
            .sum()
    }
}

/// The `input_audio.format` names the audio decoder reads (specs/0099 SPL-4); the decoder
/// recognises the clip from its bytes.
const CHAT_AUDIO_FORMATS: [&str; 7] = ["wav", "mp3", "flac", "m4a", "mp4", "aac", "ogg"];

pub(super) fn bound(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

/// The model a request names, within the name bound (SRV-11).
/// The name in the store of the model asked for, which an app may give as
/// the catalog writes it, `qwen3:4b` (specs/0196, LAM-11).
pub fn bound_model_name(model: Option<String>) -> Result<String, ServeError> {
    let model = model.ok_or_else(|| bound("model", "a model name is required"))?;
    if model.is_empty() || model.len() > MAX_MODEL_NAME_BYTES {
        return Err(bound(
            "model",
            format!("a model name is 1 to {MAX_MODEL_NAME_BYTES} bytes"),
        ));
    }
    Ok(store_model_name(&model))
}

pub fn bound_request(
    request: ChatCompletionRequest,
    settings: &ServeSettings,
) -> Result<BoundedRequest, ServeError> {
    bound_request_for(request, settings, KeptMessages::WhereToolsNeedThem)
}

/// When a conversation keeps its messages as a chat template reads them,
/// beside the plain ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeptMessages {
    /// Where tools are in effect, or the messages hold calls or results.
    WhereToolsNeedThem,
    /// For a request that may yet be offered the site's connections
    /// (specs/0170, CNX-2).
    Always,
}

pub fn bound_request_for(
    request: ChatCompletionRequest,
    settings: &ServeSettings,
    kept_messages: KeptMessages,
) -> Result<BoundedRequest, ServeError> {
    let named_sampling = NamedSampling::of(&request);
    let model = bound_model_name(request.model)?;
    let tool_plan = tools::bound_tools(
        request.tools.as_ref(),
        request.tool_choice.as_ref(),
        request.parallel_tool_calls,
        settings,
    )?;
    if tool_plan.is_some() && request.response_format.is_some() {
        return Err(bound(
            "response_format",
            "cannot be given together with tools, whose answer shape is fixed",
        ));
    }
    let conversation = bound_messages(
        request.messages,
        settings,
        tool_plan.as_ref(),
        kept_messages,
    )?;
    let (bound_field, requested) = match (request.max_tokens, request.max_completion_tokens) {
        (old, None) => ("max_tokens", old),
        (None, current) => ("max_completion_tokens", current),
        (Some(old), Some(current)) if old == current => ("max_completion_tokens", Some(current)),
        (Some(_), Some(_)) => {
            return Err(bound(
                "max_completion_tokens",
                "differs from max_tokens; send one of the two",
            ));
        }
    };
    if requested == Some(0) {
        return Err(bound(bound_field, "must be at least 1"));
    }
    let answer_limit = AnswerLimit::of(requested, settings.max_response_tokens);
    let max_tokens =
        NonZeroU32::new(answer_limit.in_effect).ok_or_else(|| bound("max_tokens", "zero"))?;
    let named_sampling = named_sampling?;
    let drawn_with = named_sampling.completed_from(None, false);
    let stop = bound_stop(request.stop, MAX_STOP_STRINGS)?;
    let names_thinking_itself = request
        .chat_template_kwargs
        .as_ref()
        .is_some_and(|sent| sent.contains_key(THINKING_VARIABLE));
    let mut template_variables = with_template_defaults(
        bound_template_variables(request.chat_template_kwargs)?,
        settings.template_defaults.get(&model),
    )?;
    let grammar = match &tool_plan {
        Some(plan) => Some(GrammarSource::JsonSchema(plan.schema.clone())),
        None => bound_response_format(request.response_format, settings)?,
    };
    let keep_alive_seconds = bound_keep_alive(request.keep_alive)?;
    let thinking_request = match request.messages_thinking {
        Some(thinking) => Some(ThinkingRequest::Messages(thinking)),
        None => from_chat_fields(request.thinking_budget_tokens, request.reasoning_effort)?,
    };
    let reasoning_effort = thinking_request.as_ref().and_then(asked_effort);
    let thinking_budget = bound_thinking_budget(thinking_request.clone(), answer_limit)?;
    if thinking_budget == Some(0) && !names_thinking_itself {
        template_variables
            .get_or_insert_default()
            .insert(THINKING_VARIABLE.to_string(), false);
    }
    let mut sampler = drawn_with.steps_of(build_sampler(
        drawn_with.value(SamplingValue::Temperature) as f32,
        drawn_with.value(SamplingValue::TopP) as f32,
        drawn_with.value(SamplingValue::TopK) as u32,
        request.seed,
        grammar,
    )?);
    if let Some(tokens) = thinking_budget {
        sampler = sampler.with_thinking_budget(tokens);
    }
    if !names_its_thinking_tokens(thinking_request.as_ref()) {
        sampler = sampler.keeping_room_to_answer();
    }
    if let Some(effort) = reasoning_effort {
        sampler = sampler.with_reasoning_effort(effort);
    }
    Ok(BoundedRequest {
        model,
        conversation,
        options: CompletionOptions {
            max_tokens,
            sampler,
            template_variables,
            keep_alive_seconds,
            fresh_context: false,
            refuse_without_room_for: request
                .refuse_without_room_for
                .map(|room| room.tokens(max_tokens)),
        },
        stream: request.stream.unwrap_or(false),
        stop,
        tool_plan,
        drawn_with,
        named_sampling,
        asked_answer: AskedAnswer {
            tokens: requested,
            thinking: thinking_request,
            room: request.refuse_without_room_for,
        },
    })
}

fn bound_float(
    field: &'static str,
    value: Option<f32>,
    min: f32,
    max: f32,
    default: f32,
) -> Result<f32, ServeError> {
    match value {
        None => Ok(default),
        Some(value) if value.is_nan() => Err(bound(field, "is not a number")),
        Some(value) if value < min || value > max => {
            Err(bound(field, format!("must be between {min} and {max}")))
        }
        Some(value) => Ok(value),
    }
}

pub(super) fn bound_temperature(value: Option<f32>, default: f32) -> Result<f32, ServeError> {
    bound_float("temperature", value, 0.0, 2.0, default)
}

pub(super) fn bound_nucleus(
    top_p: Option<f32>,
    top_k: Option<u32>,
) -> Result<(f32, u32), ServeError> {
    let own = |value| engines_own(value) as f32;
    let top_p = bound_float("top_p", top_p, f32::EPSILON, 1.0, own(SamplingValue::TopP))?;
    match top_k {
        Some(value) if value > 1000 => Err(bound("top_k", "must be at most 1000")),
        value => Ok((top_p, value.unwrap_or(own(SamplingValue::TopK) as u32))),
    }
}

pub(super) fn bound_keep_alive(seconds: Option<i64>) -> Result<Option<i64>, ServeError> {
    if seconds.is_some_and(|seconds| seconds > i64::from(u32::MAX)) {
        return Err(bound("keep_alive", "is too large"));
    }
    Ok(seconds)
}

/// The runtime hands text to the runtime as a C string, which ends at a NUL,
/// so such a message is the client's error (specs/0018 CTL-4).
fn without_nul(index: usize, content: String) -> Result<String, ServeError> {
    if content.contains('\0') {
        return Err(bound(
            "messages",
            format!("message {index} holds a NUL character"),
        ));
    }
    Ok(content)
}

fn string_content(index: usize, content: serde_json::Value) -> Result<String, ServeError> {
    match content {
        serde_json::Value::String(text) => without_marker(index, without_nul(index, text)?),
        _ => Err(bound(
            "messages",
            format!("message {index} has content that is not a string"),
        )),
    }
}

/// A message may not spell the media marker the engine writes for a medium
/// (specs/0026, VIS-3), or the media would land in the wrong places.
fn without_marker(index: usize, content: String) -> Result<String, ServeError> {
    if content.contains(Tokenizer::media_marker()) {
        return Err(bound(
            "messages",
            format!("message {index} holds the media marker"),
        ));
    }
    Ok(content)
}

/// The media a conversation carries, in marker order, with the bounds a
/// site set (specs/0026, VIS-5, VIS-6).
struct MediaCollector<'settings> {
    settings: &'settings ServeSettings,
    items: Vec<MediaItem>,
    /// What the request's further images and clips may take (specs/0182,
    /// RFW-10).
    pixels_left: u64,
    samples_left: u64,
}

impl<'settings> MediaCollector<'settings> {
    fn new(settings: &'settings ServeSettings) -> Self {
        Self {
            settings,
            items: Vec::new(),
            pixels_left: media_room::most_pixels_per_request(settings),
            samples_left: media_room::most_samples_per_request(settings),
        }
    }

    /// A user message's content: a string, or parts of `text`, `image_url`
    /// (a `data:` URL of a PNG or JPEG) and `input_audio` (base64 audio, specs/0099);
    /// each medium becomes the marker in the text and an item here.
    fn user_content(
        &mut self,
        index: usize,
        content: serde_json::Value,
    ) -> Result<String, ServeError> {
        let parts = match content {
            serde_json::Value::String(text) => {
                return without_marker(index, without_nul(index, text)?);
            }
            serde_json::Value::Array(parts) => parts,
            _ => {
                return Err(bound(
                    "messages",
                    format!("message {index} has content that is neither a string nor parts"),
                ));
            }
        };
        let mut text = String::new();
        for (part_index, part) in parts.into_iter().enumerate() {
            let name = |what: &str| format!("message {index} part {part_index}: {what}");
            match part.get("type").and_then(serde_json::Value::as_str) {
                Some("text") => {
                    let piece = part
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| {
                            bound("messages", name("a text part needs a text string"))
                        })?;
                    text.push_str(&without_marker(
                        index,
                        without_nul(index, piece.to_string())?,
                    )?);
                }
                Some("image_url") => {
                    let url = part
                        .get("image_url")
                        .and_then(|image| image.get("url"))
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| {
                            bound("messages", name("an image_url part needs image_url.url"))
                        })?;
                    let bytes = self.data_url_bytes(url, &name)?;
                    self.push_image(&bytes, &name)?;
                    text.push_str(Tokenizer::media_marker());
                }
                Some("input_audio") => {
                    let audio = part.get("input_audio").ok_or_else(|| {
                        bound("messages", name("an input_audio part needs input_audio"))
                    })?;
                    let format = audio.get("format").and_then(serde_json::Value::as_str);
                    if !format.is_some_and(|format| CHAT_AUDIO_FORMATS.contains(&format)) {
                        return Err(bound(
                            "messages",
                            name(&format!(
                                "input_audio.format must be one of {}",
                                CHAT_AUDIO_FORMATS.join(", ")
                            )),
                        ));
                    }
                    let data = audio
                        .get("data")
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| {
                            bound("messages", name("input_audio.data must be base64"))
                        })?;
                    let bytes = self.decode_base64(data, &name)?;
                    self.push_audio(&bytes, &name)?;
                    text.push_str(Tokenizer::media_marker());
                }
                Some(other) => {
                    return Err(bound(
                        "messages",
                        name(&format!("unknown part type {other:?}")),
                    ));
                }
                None => {
                    return Err(bound("messages", name("a part needs a type")));
                }
            }
        }
        Ok(text)
    }

    /// The bytes of a `data:image/png;base64,...` or
    /// `data:image/jpeg;base64,...` URL; nothing is ever fetched.
    fn data_url_bytes(
        &self,
        url: &str,
        name: &dyn Fn(&str) -> String,
    ) -> Result<Vec<u8>, ServeError> {
        let payload = url
            .strip_prefix("data:image/png;base64,")
            .or_else(|| url.strip_prefix("data:image/jpeg;base64,"))
            .ok_or_else(|| {
                bound(
                    "messages",
                    name("an image is a data:image/png or data:image/jpeg base64 URL; nothing is fetched"),
                )
            })?;
        self.decode_base64(payload, name)
    }

    fn decode_base64(
        &self,
        payload: &str,
        name: &dyn Fn(&str) -> String,
    ) -> Result<Vec<u8>, ServeError> {
        let limit = usize::try_from(self.settings.max_image_bytes).unwrap_or(usize::MAX);
        // Four base64 characters make three bytes, so the bound is checked
        // on the text before anything is decoded.
        if payload.len() / 4 * 3 > limit.saturating_add(3) {
            return Err(bound(
                "messages",
                name(&format!(
                    "a medium is at most {} bytes",
                    self.settings.max_image_bytes
                )),
            ));
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(payload)
            .map_err(|error| bound("messages", name(&format!("not base64: {error}"))))?;
        if bytes.len() > limit {
            return Err(bound(
                "messages",
                name(&format!(
                    "a medium is at most {} bytes",
                    self.settings.max_image_bytes
                )),
            ));
        }
        Ok(bytes)
    }

    fn check_count(&self, name: &dyn Fn(&str) -> String) -> Result<(), ServeError> {
        if self.items.len() >= self.settings.max_media_per_request as usize {
            return Err(bound(
                "messages",
                name(&format!(
                    "at most {} media per request",
                    self.settings.max_media_per_request
                )),
            ));
        }
        Ok(())
    }

    fn push_image(
        &mut self,
        bytes: &[u8],
        name: &dyn Fn(&str) -> String,
    ) -> Result<(), ServeError> {
        self.check_count(name)?;
        let most_for_one = self.settings.max_image_pixels;
        let bounds = anet_media::ImageBounds {
            max_pixels: most_for_one.min(self.pixels_left),
        };
        let image = anet_media::decode_image(bytes, &bounds).map_err(|error| match error {
            anet_media::MediaError::ImageTooLarge { width, height, .. }
                if u64::from(width) * u64::from(height) <= most_for_one =>
            {
                bound(
                    "messages",
                    name(&format!(
                        "the images of a request together have at most {} pixels",
                        media_room::most_pixels_per_request(self.settings)
                    )),
                )
            }
            error => bound("messages", name(&error.to_string())),
        })?;
        self.pixels_left = self
            .pixels_left
            .saturating_sub(u64::from(image.width) * u64::from(image.height));
        self.items.push(MediaItem {
            kind: MediaKind::Image {
                width: image.width,
                height: image.height,
                rgb: image.rgb,
            },
            sha256: Sha256Digest::of_bytes(bytes).to_string(),
        });
        Ok(())
    }

    fn push_audio(
        &mut self,
        bytes: &[u8],
        name: &dyn Fn(&str) -> String,
    ) -> Result<(), ServeError> {
        self.check_count(name)?;
        let audio = anet_media::decode_audio(
            bytes,
            &anet_media::AudioBounds {
                max_seconds: f64::from(self.settings.max_audio_seconds),
                max_samples: self.samples_left,
            },
        )
        .map_err(|error| bound("messages", name(&error.to_string())))?;
        self.samples_left = self.samples_left.saturating_sub(audio.samples.len() as u64);
        self.items.push(MediaItem {
            kind: MediaKind::Audio {
                sample_rate: audio.sample_rate,
                samples: audio.samples,
            },
            sha256: Sha256Digest::of_bytes(bytes).to_string(),
        });
        Ok(())
    }
}

fn bound_messages(
    messages: Vec<ApiMessage>,
    settings: &ServeSettings,
    tool_plan: Option<&ToolPlan>,
    kept_messages: KeptMessages,
) -> Result<Conversation, ServeError> {
    if messages.is_empty() {
        return Err(bound("messages", "at least one message is required"));
    }
    if messages.len() > settings.max_messages as usize {
        return Err(bound(
            "messages",
            format!("at most {} messages are allowed", settings.max_messages),
        ));
    }
    let mut system_prompt = None;
    let mut history: Vec<Message> = Vec::with_capacity(messages.len());
    let mut media = MediaCollector::new(settings);
    // With tools offered, or calls or results among the messages, the same conversation as a
    // chat template reads it (specs/0095, CTC-1; specs/0170, TCL-2).
    let is_kept =
        tool_plan.is_some() || holds_calls(&messages) || kept_messages == KeptMessages::Always;
    let mut template: Option<Vec<serde_json::Value>> =
        is_kept.then(|| Vec::with_capacity(messages.len()));
    // Some templates name the tool beside its result, which only the call says.
    let mut called_tools: HashMap<String, String> = HashMap::new();
    let mut add_to_template = |message: serde_json::Value| {
        if let Some(template) = template.as_mut() {
            template.push(message);
        }
    };
    // Consecutive tool messages are one user message (VEN-14).
    let mut tool_responses: Vec<ToolResponse> = Vec::new();
    let flush_responses =
        |responses: &mut Vec<ToolResponse>, history: &mut Vec<Message>| -> Result<(), ServeError> {
            if !responses.is_empty() {
                history.push(Message::new_user(tools::render_tool_responses(responses)?));
                responses.clear();
            }
            Ok(())
        };
    for (index, message) in messages.into_iter().enumerate() {
        if message.role != "tool" {
            flush_responses(&mut tool_responses, &mut history)?;
        }
        match message.role.as_str() {
            "system" if index == 0 => {
                let content = string_content(index, message.content)?;
                add_to_template(serde_json::json!({ "role": "system", "content": content }));
                system_prompt = Some(content);
            }
            "system" => {
                return Err(bound(
                    "messages",
                    "a system message is allowed only as the first message",
                ));
            }
            "user" => {
                let content = media.user_content(index, message.content)?;
                add_to_template(serde_json::json!({ "role": "user", "content": content }));
                history.push(Message::new_user(content));
            }
            "assistant" => {
                let reasoning = message
                    .reasoning_content
                    .map(|reasoning| without_marker(index, without_nul(index, reasoning)?))
                    .transpose()?;
                let content = match message.tool_calls {
                    Some(calls) => {
                        called_tools.extend(tools::called_tools(index, &calls)?);
                        // Rendering checks the content is a string or null.
                        let rendered = without_nul(
                            index,
                            tools::render_tool_calls(index, &message.content, &calls)?,
                        )?;
                        add_to_template(with_reasoning(
                            tools::template_assistant_calls(
                                index,
                                message.content.as_str(),
                                &calls,
                            )?,
                            reasoning.as_deref(),
                        ));
                        rendered
                    }
                    None => {
                        let content = string_content(index, message.content)?;
                        add_to_template(with_reasoning(
                            serde_json::json!({ "role": "assistant", "content": content }),
                            reasoning.as_deref(),
                        ));
                        content
                    }
                };
                history.push(Message::new_assistant_with_reasoning(content, reasoning));
            }
            "tool" => {
                let tool_call_id = message.tool_call_id.ok_or_else(|| {
                    bound("messages", format!("message {index} needs a tool_call_id"))
                })?;
                let content = string_content(index, message.content)?;
                let mut result = serde_json::json!({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": content
                });
                if let Some(name) = called_tools.get(&tool_call_id) {
                    result["name"] = serde_json::json!(name);
                }
                if message.is_error {
                    result["is_error"] = serde_json::json!(true);
                }
                add_to_template(result);
                tool_responses.push(ToolResponse {
                    tool_call_id,
                    content,
                    is_error: message.is_error,
                });
            }
            other => {
                return Err(bound(
                    "messages",
                    format!("message {index} has unknown role {other:?}"),
                ));
            }
        }
    }
    flush_responses(&mut tool_responses, &mut history)?;
    if let Some(plan) = tool_plan {
        let tool_text = tools::tool_system_text(plan);
        system_prompt = Some(match system_prompt {
            Some(prompt) => format!("{prompt}\n\n{tool_text}"),
            None => tool_text,
        });
    }
    let user_message = match history.pop() {
        Some(message) if *message.role() == anet_explain::chat::Role::User => {
            message.into_content()
        }
        _ => {
            return Err(bound(
                "messages",
                "the last message must be from the user or a tool",
            ));
        }
    };
    let tools = template.map(|messages| ToolConversation {
        messages,
        tools: tool_plan.map_or_else(Vec::new, tools::template_tool_definitions),
        choice: tool_plan.map_or(ToolChoice::Auto, tools::tool_choice_of),
        several_calls: tool_plan.is_some_and(|plan| plan.max_own_format_calls > 1),
    });
    Ok(Conversation {
        system_prompt,
        history,
        user_message,
        media: media.items,
        tools,
    })
}

pub fn holds_calls(messages: &[ApiMessage]) -> bool {
    messages
        .iter()
        .any(|message| message.role == "tool" || message.tool_calls.is_some())
}

fn with_reasoning(mut message: serde_json::Value, reasoning: Option<&str>) -> serde_json::Value {
    if let Some(reasoning) = reasoning {
        message["reasoning_content"] = serde_json::json!(reasoning);
    }
    message
}

pub(super) fn bound_stop(
    stop: Option<StopSpec>,
    most_strings: usize,
) -> Result<Vec<String>, ServeError> {
    let strings = match stop {
        None => Vec::new(),
        Some(StopSpec::One(one)) => vec![one],
        Some(StopSpec::Many(many)) => many,
    };
    if strings.len() > most_strings {
        return Err(bound(
            "stop",
            format!("at most {most_strings} stop strings are allowed"),
        ));
    }
    for string in &strings {
        if string.is_empty() || string.len() > MAX_STOP_BYTES {
            return Err(bound(
                "stop",
                format!("a stop string is 1 to {MAX_STOP_BYTES} bytes"),
            ));
        }
    }
    Ok(strings)
}

fn bound_template_variables(
    variables: Option<HashMap<String, serde_json::Value>>,
) -> Result<Option<HashMap<String, bool>>, ServeError> {
    let Some(variables) = variables else {
        return Ok(None);
    };
    if variables.len() > MAX_TEMPLATE_VARIABLES {
        return Err(bound(
            "chat_template_kwargs",
            format!("at most {MAX_TEMPLATE_VARIABLES} variables are allowed"),
        ));
    }
    let mut bounded = HashMap::with_capacity(variables.len());
    for (name, value) in variables {
        if name.is_empty() || name.len() > MAX_TEMPLATE_VARIABLE_NAME_BYTES {
            return Err(bound(
                "chat_template_kwargs",
                format!("a variable name is 1 to {MAX_TEMPLATE_VARIABLE_NAME_BYTES} bytes"),
            ));
        }
        match value {
            serde_json::Value::Bool(flag) => {
                bounded.insert(name, flag);
            }
            _ => {
                return Err(bound(
                    "chat_template_kwargs",
                    format!("variable {name:?} is not a boolean"),
                ));
            }
        }
    }
    Ok(Some(bounded))
}

/// TPD-3 and TPD-4 (specs/0091): the site's template settings for the
/// model, each overridden by the request's own setting of that name, within
/// the request bound.
fn with_template_defaults(
    requested: Option<HashMap<String, bool>>,
    defaults: Option<&std::collections::BTreeMap<String, bool>>,
) -> Result<Option<HashMap<String, bool>>, ServeError> {
    let Some(defaults) = defaults.filter(|defaults| !defaults.is_empty()) else {
        return Ok(requested);
    };
    let mut merged: HashMap<String, bool> = defaults
        .iter()
        .map(|(name, value)| (name.clone(), *value))
        .collect();
    merged.extend(requested.unwrap_or_default());
    if merged.len() > MAX_TEMPLATE_VARIABLES {
        return Err(bound(
            "chat_template_kwargs",
            format!(
                "with the site's template settings for this model there would be more than {MAX_TEMPLATE_VARIABLES} variables"
            ),
        ));
    }
    Ok(Some(merged))
}

/// The grammar a response format asks for: none for text, any JSON object
/// for `json_object`, the schema itself for `json_schema`. A schema with
/// a keyword or format the grammar engine does not enforce is refused by
/// name, never answered with the keyword ignored (specs/0063, GRD-9).
fn bound_response_format(
    format: Option<super::types::ResponseFormat>,
    settings: &ServeSettings,
) -> Result<Option<GrammarSource>, ServeError> {
    let Some(format) = format else {
        return Ok(None);
    };
    match format.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(GrammarSource::any_json_object())),
        "json_schema" => {
            let schema = format
                .json_schema
                .and_then(|spec| spec.schema)
                .ok_or_else(|| bound("response_format", "json_schema needs a schema"))?;
            let bytes = serde_json::to_vec(&schema)
                .map_err(|error| bound("response_format", error.to_string()))?;
            if bytes.len() as u64 > settings.max_schema_bytes {
                return Err(bound(
                    "response_format",
                    format!("the schema is at most {} bytes", settings.max_schema_bytes),
                ));
            }
            let depth = json_depth(&schema);
            if depth > settings.max_schema_depth as usize {
                return Err(bound(
                    "response_format",
                    format!(
                        "the schema is at most {} levels deep",
                        settings.max_schema_depth
                    ),
                ));
            }
            check_json_schema(&schema)
                .map_err(|error| bound("response_format", error.to_string()))?;
            Ok(Some(GrammarSource::JsonSchema(schema)))
        }
        other => Err(bound(
            "response_format",
            format!("unknown type {other:?}; text, json_object and json_schema are allowed"),
        )),
    }
}

fn json_depth(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::Array(items) => 1 + items.iter().map(json_depth).max().unwrap_or(0),
        serde_json::Value::Object(fields) => 1 + fields.values().map(json_depth).max().unwrap_or(0),
        _ => 1,
    }
}

pub(super) fn build_sampler(
    temperature: f32,
    top_p: f32,
    top_k: u32,
    seed: Option<u32>,
    grammar: Option<GrammarSource>,
) -> Result<SamplerConfig, ServeError> {
    if temperature == 0.0 {
        return Ok(SamplerConfig {
            grammar,
            ..SamplerConfig::greedy()
        });
    }
    let seed = match seed {
        Some(seed) if seed != RUNTIME_DRAWS_SEED => seed,
        _ => drawn_seed()?,
    };
    Ok(SamplerConfig {
        top_k: (top_k > 0).then_some(top_k as i32),
        top_p: Some(top_p),
        grammar,
        ..SamplerConfig::at_temperature(temperature).with_seed(seed)
    })
}

/// A seed from the system's random source, for a request that names none
/// (specs/0015, SRV-25). A failed source is an error, never a fixed seed.
fn drawn_seed() -> Result<u32, ServeError> {
    let mut bytes = [0u8; 4];
    aws_lc_rs::rand::fill(&mut bytes)
        .map_err(|_| ServeError::Engine("the random number source failed".to_string()))?;
    Ok(u32::from_ne_bytes(bytes) % RUNTIME_DRAWS_SEED)
}

#[cfg(test)]
mod tests {
    use anet_explain::sampler_config::TokenDraw;

    use super::*;

    /// specs/0015, SRV-25.
    #[test]
    fn a_seed_is_kept_and_a_request_without_one_draws_its_own() {
        let seed_of = |seed| build_sampler(0.8, 1.0, 0, seed, None).unwrap().seed;
        assert_eq!(seed_of(Some(7)), 7);
        assert_eq!(seed_of(Some(0)), 0);
        for unnamed in [None, Some(u32::MAX)] {
            let drawn: std::collections::HashSet<u32> = (0..8).map(|_| seed_of(unnamed)).collect();
            assert!(drawn.len() > 1, "every request drew {drawn:?}");
            assert!(!drawn.contains(&u32::MAX));
        }
    }

    fn request(messages: Vec<(&str, &str)>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: Some("assistant".to_string()),
            messages: messages
                .into_iter()
                .map(|(role, content)| ApiMessage::text(role, content.to_string()))
                .collect(),
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            repetition_penalty: None,
            repeat_last_n: None,
            presence_penalty: None,
            frequency_penalty: None,
            stream: None,
            stop: None,
            seed: None,
            response_format: None,
            chat_template_kwargs: None,
            keep_alive: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            thinking_budget_tokens: None,
            reasoning_effort: None,
            messages_thinking: None,
            refuse_without_room_for: None,
        }
    }

    fn audio_request(format: &str, clip: &[u8]) -> ChatCompletionRequest {
        use base64::Engine;
        serde_json::from_value(serde_json::json!({
            "model": "assistant",
            "messages": [{ "role": "user", "content": [
                { "type": "text", "text": "What is said?" },
                { "type": "input_audio", "input_audio": {
                    "format": format,
                    "data": base64::engine::general_purpose::STANDARD.encode(clip),
                } }
            ]}],
        }))
        .unwrap()
    }

    fn media_fixture(name: &str) -> Vec<u8> {
        std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../anet-media/tests/fixtures")
                .join(name),
        )
        .unwrap()
    }

    fn refusal_of(request: ChatCompletionRequest, settings: &ServeSettings) -> String {
        match bound_request(request, settings) {
            Ok(_) => panic!("the request was taken"),
            Err(refused) => refused.to_string(),
        }
    }

    fn with_parts(part: &serde_json::Value, count: usize) -> ChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "assistant",
            "messages": [{ "role": "user", "content": vec![part; count] }],
        }))
        .unwrap()
    }

    fn png_of(side: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, side, side);
        encoder.set_color(png::ColorType::Grayscale);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&vec![0; (side * side) as usize])
            .unwrap();
        writer.finish().unwrap();
        bytes
    }

    /// RFW-10 (specs/0182): one image or clip within its own bound may
    /// still be one too many.
    #[test]
    fn the_media_of_a_request_are_bounded_together() {
        use base64::Engine;
        let base64 = |bytes: Vec<u8>| base64::engine::general_purpose::STANDARD.encode(bytes);
        let image = serde_json::json!({ "type": "image_url", "image_url": {
            "url": format!("data:image/png;base64,{}", base64(png_of(100))) } });
        let settings = ServeSettings {
            max_image_pixels: 10_000,
            ..ServeSettings::default()
        };
        let taken = bound_request(with_parts(&image, 2), &settings).unwrap();
        assert_eq!(taken.media_bytes(), 2 * 3 * 10_000);
        let refused = refusal_of(with_parts(&image, 3), &settings);
        assert!(
            refused.contains("together have at most 20000 pixels"),
            "{refused}"
        );
        let refused = refusal_of(
            with_parts(&image, 1),
            &ServeSettings {
                max_image_pixels: 9_999,
                ..settings
            },
        );
        assert!(!refused.contains("together"), "{refused}");

        let clip = serde_json::json!({ "type": "input_audio", "input_audio": {
            "format": "flac", "data": base64(media_fixture("tone-440.flac")) } });
        let settings = ServeSettings {
            max_audio_seconds: 1,
            ..ServeSettings::default()
        };
        assert!(bound_request(with_parts(&clip, 2), &settings).is_ok());
        let refused = refusal_of(with_parts(&clip, 3), &settings);
        assert!(refused.contains("samples"), "{refused}");
    }

    /// RFW-7 (specs/0182): the answer and what follows from its length are
    /// held to the model's limit, and a request within it is left alone.
    #[test]
    fn an_answer_is_held_to_the_limit_its_model_was_loaded_with() {
        let bounded = |asked: Option<u32>| {
            let request = ChatCompletionRequest {
                max_tokens: asked,
                thinking_budget_tokens: Some(serde_json::json!(4000)),
                refuse_without_room_for: Some(AnswerRoom::WholeAnswer),
                ..request(vec![("user", "hi")])
            };
            let settings = ServeSettings {
                max_response_tokens: 32_768,
                ..ServeSettings::default()
            };
            bound_request(request, &settings).unwrap()
        };
        let figures = |bounded: &BoundedRequest| {
            (
                bounded.options.max_tokens.get(),
                bounded.options.sampler.thinking_budget,
                bounded.options.refuse_without_room_for.map(NonZeroU32::get),
            )
        };
        let mut open = bounded(None);
        assert_eq!(figures(&open), (32_768, Some(4000), Some(32_768)));
        open.within_the_models_limit(4096).unwrap();
        assert_eq!(figures(&open), (4096, Some(4000), Some(4096)));
        let mut lowered = bounded(Some(20_000));
        assert_eq!(figures(&lowered), (20_000, Some(4000), Some(20_000)));
        lowered.within_the_models_limit(4096).unwrap();
        assert_eq!(figures(&lowered), (4096, Some(3072), Some(4096)));
        let mut short = bounded(Some(4096));
        short.within_the_models_limit(8192).unwrap();
        assert_eq!(figures(&short), (4096, Some(4000), Some(4096)));
    }

    /// specs/0099 SPL-4: a FLAC clip reaches the conversation as samples at its own rate, which the
    /// model's projector then checks; a format the decoder does not read is refused by name.
    #[test]
    fn chat_audio_takes_the_decoders_formats() {
        let bounded = bound_request(
            audio_request("flac", &media_fixture("tone-440.flac")),
            &ServeSettings::default(),
        )
        .unwrap();
        match &bounded.conversation.media[..] {
            [
                MediaItem {
                    kind:
                        MediaKind::Audio {
                            sample_rate,
                            samples,
                        },
                    ..
                },
            ] => {
                assert_eq!(*sample_rate, 22_050);
                assert!(samples.len() > 20_000, "{} samples", samples.len());
            }
            other => panic!("expected one audio item, found {other:?}"),
        }
        let Err(refused) = bound_request(
            audio_request("opus", &media_fixture("tone-440.opus")),
            &ServeSettings::default(),
        ) else {
            panic!("the format opus was taken");
        };
        assert!(
            refused
                .to_string()
                .contains("input_audio.format must be one of"),
            "{refused}"
        );
        // specs/0104 CFU-5: Opus in Ogg decodes, at Opus's own 48 kHz.
        let bounded = bound_request(
            audio_request("ogg", &media_fixture("tone-440.opus")),
            &ServeSettings::default(),
        )
        .expect("an Opus clip in Ogg was refused");
        match &bounded.conversation.media[..] {
            [
                MediaItem {
                    kind: MediaKind::Audio { sample_rate, .. },
                    ..
                },
            ] => assert_eq!(*sample_rate, 48_000),
            other => panic!("expected one audio item, found {other:?}"),
        }
    }

    /// specs/0091 TPD-3 and TPD-4.
    #[test]
    fn the_sites_template_settings_apply_per_model_and_yield_to_the_request() {
        let mut settings = ServeSettings::default();
        settings.template_defaults.insert(
            "assistant".to_string(),
            [
                ("enable_thinking".to_string(), false),
                ("brief".to_string(), true),
            ]
            .into(),
        );
        let variables = |model: &str, sent: Option<Vec<(&str, bool)>>| {
            let mut asked = request(vec![("user", "x")]);
            asked.model = Some(model.to_string());
            asked.chat_template_kwargs = sent.map(|sent| {
                sent.into_iter()
                    .map(|(name, value)| (name.to_string(), serde_json::Value::Bool(value)))
                    .collect()
            });
            bound_request(asked, &settings).map(|bounded| bounded.options.template_variables)
        };
        let applied = variables("assistant", None).unwrap().unwrap();
        assert_eq!(applied.get("enable_thinking"), Some(&false));
        assert_eq!(applied.get("brief"), Some(&true));
        let overridden = variables("assistant", Some(vec![("enable_thinking", true)]))
            .unwrap()
            .unwrap();
        assert_eq!(overridden.get("enable_thinking"), Some(&true));
        assert_eq!(overridden.get("brief"), Some(&true));
        assert_eq!(variables("other-model", None).unwrap(), None);
        let sent: Vec<(String, bool)> = (0..15).map(|index| (format!("v{index}"), true)).collect();
        let error = variables(
            "assistant",
            Some(
                sent.iter()
                    .map(|(name, value)| (name.as_str(), *value))
                    .collect(),
            ),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("chat_template_kwargs"),
            "{error}"
        );
    }

    #[test]
    fn a_plain_request_is_bounded_with_defaults() {
        let bounded = bound_request(
            request(vec![("system", "be brief"), ("user", "hi")]),
            &ServeSettings::default(),
        )
        .unwrap();
        assert_eq!(bounded.model, "assistant");
        assert_eq!(
            bounded.conversation.system_prompt.as_deref(),
            Some("be brief")
        );
        assert_eq!(bounded.conversation.user_message, "hi");
        assert!(bounded.conversation.history.is_empty());
        assert_eq!(bounded.options.max_tokens.get(), 2048);
        assert!(!bounded.stream);
        assert!(bounded.tool_plan.is_none());
    }

    #[test]
    fn the_bound_is_read_under_either_name() {
        let settings = ServeSettings::default();
        let bounded = |old: Option<u32>, current: Option<u32>| {
            let mut asked = request(vec![("user", "x")]);
            asked.max_tokens = old;
            asked.max_completion_tokens = current;
            bound_request(asked, &settings)
        };
        let max_tokens =
            |result: Result<BoundedRequest, ServeError>| result.unwrap().options.max_tokens.get();
        let refused_field = |result: Result<BoundedRequest, ServeError>| match result {
            Err(ServeError::Bound { field, .. }) => field,
            Err(other) => panic!("expected a bound, got {other:?}"),
            Ok(_) => panic!("expected a bound, got a bounded request"),
        };
        assert_eq!(max_tokens(bounded(None, Some(12))), 12);
        assert_eq!(max_tokens(bounded(Some(12), None)), 12);
        assert_eq!(max_tokens(bounded(Some(12), Some(12))), 12);
        assert_eq!(
            refused_field(bounded(None, Some(0))),
            "max_completion_tokens"
        );
        let most = settings.max_response_tokens;
        for asked in [most, most + 1, u32::MAX] {
            assert_eq!(max_tokens(bounded(None, Some(asked))), most);
            assert_eq!(max_tokens(bounded(Some(asked), None)), most);
        }
        assert_eq!(
            refused_field(bounded(Some(12), Some(13))),
            "max_completion_tokens"
        );
    }

    #[test]
    fn every_bound_names_its_field() {
        let settings = ServeSettings::default();
        let field = |request: ChatCompletionRequest| match bound_request(request, &settings) {
            Err(ServeError::Bound { field, .. }) => field,
            Err(other) => panic!("expected a bound, got {other:?}"),
            Ok(_) => panic!("expected a bound, got a bounded request"),
        };
        assert_eq!(field(request(vec![])), "messages");
        assert_eq!(field(request(vec![("user", "pump\u{0}P-3")])), "messages");
        assert_eq!(
            field(request(vec![("system", "\u{0}"), ("user", "x")])),
            "messages"
        );
        assert_eq!(field(request(vec![("assistant", "x")])), "messages");
        assert_eq!(
            field(request(vec![("user", "x"), ("system", "late")])),
            "messages"
        );
        let mut none = request(vec![("user", "x")]);
        none.max_tokens = Some(0);
        assert_eq!(field(none), "max_tokens");
        let mut hot = request(vec![("user", "x")]);
        hot.temperature = Some(2.5);
        assert_eq!(field(hot), "temperature");
        let mut wide = request(vec![("user", "x")]);
        wide.top_k = Some(1001);
        assert_eq!(field(wide), "top_k");
        let mut stops = request(vec![("user", "x")]);
        stops.stop = Some(StopSpec::Many(vec!["a".into(); 5]));
        assert_eq!(field(stops), "stop");
        let mut deep = request(vec![("user", "x")]);
        let mut schema = serde_json::json!({"type": "string"});
        for _ in 0..settings.max_schema_depth {
            schema = serde_json::json!({"type": "object", "properties": {"a": schema}});
        }
        deep.response_format = Some(super::super::types::ResponseFormat {
            kind: "json_schema".to_string(),
            json_schema: Some(super::super::types::JsonSchemaSpec {
                name: None,
                schema: Some(schema),
            }),
        });
        assert_eq!(field(deep), "response_format");
        let mut unnamed = request(vec![("user", "x")]);
        unnamed.model = None;
        assert_eq!(field(unnamed), "model");
        let mut both = request(vec![("user", "x")]);
        both.tools = Some(serde_json::json!([{ "type": "function", "function": { "name": "t" } }]));
        both.response_format = Some(super::super::types::ResponseFormat {
            kind: "json_object".to_string(),
            json_schema: None,
        });
        assert_eq!(field(both), "response_format");
        let mut orphan = request(vec![("user", "x")]);
        orphan.messages.push(ApiMessage {
            role: "tool".to_string(),
            content: serde_json::Value::String("21".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            is_error: false,
        });
        assert_eq!(field(orphan), "messages");
    }

    #[test]
    fn a_schema_becomes_a_grammar_and_zero_temperature_is_greedy() {
        let mut request = request(vec![("user", "x")]);
        request.temperature = Some(0.0);
        request.response_format = Some(super::super::types::ResponseFormat {
            kind: "json_schema".to_string(),
            json_schema: Some(super::super::types::JsonSchemaSpec {
                name: None,
                schema: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"]
                })),
            }),
        });
        let bounded = bound_request(request, &ServeSettings::default()).unwrap();
        assert!(bounded.options.sampler.grammar.is_some());
        assert_eq!(bounded.options.sampler.draw, TokenDraw::Likeliest);
    }

    /// VEN-14: with tools the system prompt carries the tool text, the
    /// assistant's calls and the tool results render as plain content,
    /// and with `tool_choice` none nothing changes.
    #[test]
    fn tools_render_into_the_conversation() {
        let tools =
            serde_json::json!([{ "type": "function", "function": { "name": "get_weather" } }]);
        let mut with_tools = request(vec![("system", "be brief"), ("user", "Weather in Paris?")]);
        with_tools.tools = Some(tools.clone());
        with_tools.messages.push(ApiMessage {
            role: "assistant".to_string(),
            content: serde_json::Value::Null,
            tool_calls: Some(serde_json::json!([
                { "id": "call_a", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } }
            ])),
            tool_call_id: None,
            reasoning_content: None,
            is_error: false,
        });
        for (id, text) in [("call_a", "21 C"), ("call_b", "sunny")] {
            with_tools.messages.push(ApiMessage {
                role: "tool".to_string(),
                content: serde_json::Value::String(text.to_string()),
                tool_calls: None,
                tool_call_id: Some(id.to_string()),
                reasoning_content: None,
                is_error: false,
            });
        }
        let bounded = bound_request(with_tools, &ServeSettings::default()).unwrap();
        let system = bounded.conversation.system_prompt.unwrap();
        assert!(
            system.starts_with("be brief\n\nYou can call these tools"),
            "{system}"
        );
        assert!(system.contains("get_weather"));
        assert_eq!(bounded.conversation.history.len(), 2);
        assert!(
            bounded.conversation.history[1].content().starts_with(
                r#"{"tool_calls":[{"id":"call_a","name":"get_weather","arguments":{"city":"Paris"}"#
            ),
            "{}",
            bounded.conversation.history[1].content()
        );
        assert_eq!(
            bounded.conversation.user_message,
            r#"{"tool_responses":[{"tool_call_id":"call_a","content":"21 C"},{"tool_call_id":"call_b","content":"sunny"}]}"#
        );
        assert!(bounded.tool_plan.is_some());
        assert!(bounded.options.sampler.grammar.is_some());
        // specs/0095 CTC-1: the same conversation as a chat template reads it.
        let template = bounded.conversation.tools.unwrap();
        assert_eq!(
            template.messages,
            [
                serde_json::json!({ "role": "system", "content": "be brief" }),
                serde_json::json!({ "role": "user", "content": "Weather in Paris?" }),
                serde_json::json!({
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_a",
                        "type": "function",
                        "function": { "name": "get_weather", "arguments": { "city": "Paris" } }
                    }]
                }),
                serde_json::json!({ "role": "tool", "tool_call_id": "call_a", "content": "21 C", "name": "get_weather" }),
                serde_json::json!({ "role": "tool", "tool_call_id": "call_b", "content": "sunny" }),
            ]
        );
        assert_eq!(
            template.tools,
            [serde_json::json!({
                "type": "function",
                "function": { "name": "get_weather", "parameters": { "type": "object", "properties": {}, "additionalProperties": false } }
            })]
        );

        let mut none = request(vec![("system", "be brief"), ("user", "hi")]);
        none.tools = Some(tools);
        none.tool_choice = Some(serde_json::json!("none"));
        let bounded = bound_request(none, &ServeSettings::default()).unwrap();
        assert_eq!(
            bounded.conversation.system_prompt.as_deref(),
            Some("be brief")
        );
        assert!(bounded.tool_plan.is_none());
        assert!(bounded.conversation.tools.is_none());
        assert!(bounded.options.sampler.grammar.is_none());
    }
}

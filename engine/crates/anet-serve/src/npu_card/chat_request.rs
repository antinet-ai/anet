//! What a card language model is sent for a request (specs/0094 CCR-3, CCR-5; specs/0095;
//! specs/0096): the messages, settings, tools and frames, or a refusal of what the card cannot do,
//! and the card's tool calls written back in the engine's tool answer format.

use super::failed;
use crate::engine::TemplateTools;
use crate::errors::ServeError;
use anet_decide::elsewhere::ElsewhereError;
use anet_explain::chat::{CompletionRequest, Message, Role};
use anet_explain::tokenizer::{MediaItem, MediaKind, Tokenizer};
use anet_worker_protocol::{Frame, GeneratedCall, GenerationSettings, ToWorker};
use std::collections::BTreeMap;

/// A request the worker's runtime cannot answer, refused naming where the model runs (`host`,
/// such as "an NPU card").
pub(crate) fn not_on(host: &str, what: &str) -> ServeError {
    ServeError::Bound {
        field: "model",
        reason: format!("the model runs on {host}, which cannot {what}"),
    }
}

fn role_name(role: &Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    }
}

fn chat_message(role: &str, content: &str) -> String {
    serde_json::json!({ "role": role, "content": content }).to_string()
}

/// The sampling step the engine builds from a request's tools, which the card leaves out: its
/// chat library reads the calls in the model's own format instead (specs/0095 CTC-2).
const GRAMMAR_STEP: &str = "grammar";

/// CCR-3, CCR-5 and specs/0095 CTC-2: the request as the card worker takes it, or what the card
/// cannot do. With `tools`, the API checks the calls against the same schema the grammar holds
/// (CTC-3).
pub(super) fn generate_message(
    request: &CompletionRequest,
    tools: Option<&TemplateTools>,
    frame: Option<Frame>,
    host: &str,
) -> Result<(ToWorker, Vec<Vec<u8>>), ServeError> {
    let frames = match frame {
        None if !request.media.is_empty() => {
            return Err(not_on(host, "read images or audio with a text model"));
        }
        None => Vec::new(),
        Some(_) if tools.is_some() => {
            return Err(not_on(host, "call tools with a vision-language model"));
        }
        Some(frame) => card_frames(&request.media, frame, host)?,
    };
    let sampler = request.sampler_config.plain_settings();
    let unsupported = sampler
        .unsupported
        .iter()
        .find(|step| !(tools.is_some() && **step == GRAMMAR_STEP));
    if let Some(step) = unsupported {
        return Err(not_on(
            host,
            &format!("apply the sampling step {step}, which response formats need"),
        ));
    }
    let max_tokens = request
        .max_response_tokens
        .ok_or_else(|| ServeError::Bound {
            field: "max_tokens",
            reason: format!("a model on {host} needs a token limit"),
        })?;
    let temperature = if sampler.greedy {
        0.0
    } else {
        sampler.temperature.ok_or_else(|| ServeError::Bound {
            field: "temperature",
            reason: format!("a sampled answer on {host} needs a temperature"),
        })?
    };
    let top_k = match sampler.top_k {
        Some(top_k) => Some(u32::try_from(top_k).map_err(|_| ServeError::Bound {
            field: "top_k",
            reason: format!("{top_k} is not a token count"),
        })?),
        None => None,
    };
    let (messages, tool_definitions) = match tools {
        Some(tools) => (
            tools
                .messages
                .iter()
                .map(|message| message.to_string())
                .collect(),
            tools.tools.iter().map(|tool| tool.to_string()).collect(),
        ),
        None => {
            // A vision-language model reads each message as text and image parts (CVL-3).
            let message = |role: &str, content: &str| match frame {
                Some(_) => vision_message(role, content),
                None => chat_message(role, content),
            };
            let mut messages = Vec::with_capacity(request.history.len() + 2);
            if let Some(system) = &request.system_prompt {
                messages.push(message("system", system));
            }
            for Message::Message { role, content } in &request.history {
                messages.push(message(role_name(role), content));
            }
            messages.push(message("user", &request.user_message));
            (messages, Vec::new())
        }
    };
    let template_settings: BTreeMap<String, bool> = request
        .template_variables
        .iter()
        .flatten()
        .map(|(name, value)| (name.clone(), *value))
        .collect();
    let settings = GenerationSettings {
        max_tokens: max_tokens.get(),
        temperature,
        top_p: sampler.top_p,
        top_k,
        seed: (!sampler.greedy).then_some(sampler.seed),
    };
    settings.check().map_err(|reason| ServeError::Bound {
        field: "model",
        reason,
    })?;
    Ok((
        ToWorker::Generate {
            owner: request.owner.clone(),
            messages,
            template_settings,
            tools: tool_definitions,
            settings,
        },
        frames,
    ))
}

/// A message whose content is split at each medium's marker into text and image parts, in the
/// order the media were given (specs/0096 CVL-3).
fn vision_message(role: &str, content: &str) -> String {
    let mut parts = Vec::new();
    for (index, text) in content.split(Tokenizer::media_marker()).enumerate() {
        if index > 0 {
            parts.push(serde_json::json!({ "type": "image" }));
        }
        if !text.is_empty() {
            parts.push(serde_json::json!({ "type": "text", "text": text }));
        }
    }
    serde_json::json!({ "role": role, "content": parts }).to_string()
}

/// Each image resized to the model's frame (CVL-3); audio is refused (CVL-4).
fn card_frames(media: &[MediaItem], frame: Frame, host: &str) -> Result<Vec<Vec<u8>>, ServeError> {
    media
        .iter()
        .map(|item| match &item.kind {
            MediaKind::Image { width, height, rgb } => {
                let image = anet_media::DecodedImage {
                    width: *width,
                    height: *height,
                    rgb: rgb.clone(),
                };
                anet_media::resize_rgb(&image, frame.width, frame.height)
                    .map(|resized| resized.rgb)
                    .map_err(|error| ServeError::Bound {
                        field: "messages",
                        reason: error.to_string(),
                    })
            }
            MediaKind::Audio { .. } => Err(not_on(host, "read audio")),
        })
        .collect()
}

/// specs/0095 CTC-3: the card's answer in the engine's tool answer format, so the API checks it
/// against the request's tools as it checks a GGUF model's.
pub(super) fn tool_answer_text(
    content: &str,
    calls: &[GeneratedCall],
) -> Result<String, ElsewhereError> {
    let answer = if calls.is_empty() {
        serde_json::json!({ "response": content })
    } else {
        let mut parsed = Vec::with_capacity(calls.len());
        for call in calls {
            let arguments: serde_json::Value =
                serde_json::from_str(&call.arguments).map_err(|error| {
                    failed(format!(
                        "returned arguments for {:?} that are not JSON: {error}",
                        call.name
                    ))
                })?;
            parsed.push(serde_json::json!({ "name": call.name, "arguments": arguments }));
        }
        serde_json::json!({ "tool_calls": parsed })
    };
    Ok(answer.to_string())
}

//! What a worker's language model is sent for a request (specs/0094 CCR-3, CCR-5; specs/0095;
//! specs/0096; specs/0108): the messages, settings, tools, schema and frames, or a refusal of what
//! the worker cannot do, and the card's tool calls written back in the engine's tool answer format.

use super::chat::WorkerAbilities;
use super::failed;
use crate::errors::ServeError;
use anet_decide::elsewhere::ElsewhereError;
use anet_explain::chat::{CompletionRequest, Role};
use anet_explain::tokenizer::{MediaItem, MediaKind, Tokenizer};
use anet_explain::tool_conversation::ToolConversation;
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

/// The sampling step the engine builds from a request's tools and response format: the card
/// leaves it out with tools, its chat library reading the calls in the model's own format instead
/// (specs/0095 CTC-2); a worker that holds answers to a JSON schema takes the step's schema
/// (specs/0108 INP-2, INP-3).
const GRAMMAR_STEP: &str = "grammar";

/// specs/0108 INP-5: media on a model without a vision part.
fn refuse_media_without_vision(
    request: &CompletionRequest,
    frame: Option<Frame>,
    host: &str,
) -> Result<(), ServeError> {
    if frame.is_none() && !request.media.is_empty() {
        return Err(not_on(
            host,
            "read images or audio with a text model: the model has no vision part",
        ));
    }
    Ok(())
}

/// The request's conversation as chat messages, each a JSON object, with images marked as parts
/// for a vision-language model.
fn chat_messages(request: &CompletionRequest, frame: Option<Frame>) -> Vec<String> {
    // A vision-language model reads each message as text and image parts (CVL-3).
    let message = |role: &str, content: &str| match frame {
        Some(_) => vision_message(role, content),
        None => chat_message(role, content),
    };
    let mut messages = Vec::with_capacity(request.history.len() + 2);
    if let Some(system) = &request.system_prompt {
        messages.push(message("system", system));
    }
    for earlier in &request.history {
        messages.push(message(role_name(earlier.role()), earlier.content()));
    }
    messages.push(message("user", &request.user_message));
    messages
}

/// The conversation with the tools the answer may call, where it may call any.
pub(super) fn offered_tools(request: &CompletionRequest) -> Option<&ToolConversation> {
    request.tools.as_ref().filter(|tools| tools.offers_tools())
}

fn template_settings_of(request: &CompletionRequest) -> BTreeMap<String, bool> {
    request
        .template_variables
        .iter()
        .flatten()
        .map(|(name, value)| (name.clone(), *value))
        .collect()
}

/// specs/0108 INP-4: the count of the prompt a generation of the request would read.
pub(super) fn count_message(
    request: &CompletionRequest,
    frame: Option<Frame>,
    host: &str,
) -> Result<ToWorker, ServeError> {
    refuse_media_without_vision(request, frame, host)?;
    if frame.is_some() && !request.media.is_empty() {
        return Err(not_on(host, "count a prompt's images"));
    }
    Ok(ToWorker::Count {
        messages: chat_messages(request, frame),
        template_settings: template_settings_of(request),
        tools: Vec::new(),
    })
}

/// CCR-3, CCR-5, specs/0095 CTC-2 and specs/0108 INP-2, INP-3: the request as the worker takes
/// it, or what the worker cannot do. With `tools`, the API checks the calls against the same
/// schema the grammar holds (CTC-3).
pub(super) fn generate_message(
    request: &CompletionRequest,
    frame: Option<Frame>,
    host: &str,
    abilities: WorkerAbilities,
) -> Result<(ToWorker, Vec<Vec<u8>>), ServeError> {
    refuse_media_without_vision(request, frame, host)?;
    let tools = offered_tools(request);
    let frames = match frame {
        None => Vec::new(),
        Some(_) if tools.is_some() => {
            return Err(not_on(host, "call tools with a vision-language model"));
        }
        Some(frame) => card_frames(&request.media, frame, host)?,
    };
    let sampler = request.sampler_config.plain_settings();
    // The grammar step is taken as its JSON schema by a worker that holds answers to one, and
    // left to the card's own tool reading with tools; a grammar without a schema has no route.
    let json_schema = match &sampler.json_schema {
        Some(schema) if abilities.json_schema => Some(serde_json::to_string(schema).map_err(
            |error| ServeError::Bound {
                field: "response_format",
                reason: error.to_string(),
            },
        )?),
        _ => None,
    };
    let grammar_taken =
        json_schema.is_some() || (tools.is_some() && abilities.tools_in_model_format);
    let unsupported = sampler
        .unsupported
        .iter()
        .find(|step| !(grammar_taken && **step == GRAMMAR_STEP));
    if let Some(step) = unsupported {
        let reason = if *step == GRAMMAR_STEP && abilities.json_schema {
            "hold an answer to a grammar written in the engine's grammar language; it takes JSON schemas".to_string()
        } else if *step == GRAMMAR_STEP {
            format!("apply the sampling step {step}, which response formats need")
        } else {
            format!("apply {step}")
        };
        return Err(not_on(host, &reason));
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
        None => (chat_messages(request, frame), Vec::new()),
    };
    let template_settings = template_settings_of(request);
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
            json_schema,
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

#[cfg(test)]
mod tests {
    use super::*;
    use anet_explain::grammar_engine::GrammarSource;
    use anet_explain::sampler_config::{SamplerConfig, TokenDraw};

    const INTEL: WorkerAbilities = WorkerAbilities {
        tools_in_model_format: false,
        json_schema: true,
        counts: true,
    };
    const CARD: WorkerAbilities = WorkerAbilities {
        tools_in_model_format: true,
        json_schema: false,
        counts: false,
    };

    fn request(sampler_config: SamplerConfig) -> CompletionRequest {
        CompletionRequest {
            system_prompt: None,
            history: Vec::new(),
            user_message: "Which valve?".to_string(),
            tools: None,
            media: Vec::new(),
            sampler_config: SamplerConfig {
                draw: TokenDraw::Likeliest,
                ..sampler_config
            },
            max_response_tokens: std::num::NonZeroU32::new(16),
            template_variables: None,
            fresh_context: false,
            refuse_without_room_for: None,
            owner: "operator".to_string(),
        }
    }

    /// specs/0015, SRV-25: a card draws with the request's seed, and a greedy
    /// answer is given none.
    #[test]
    fn a_card_is_given_the_seed_of_a_request_that_samples() {
        let seed_sent = |draw| {
            let mut asked = request(SamplerConfig::at_temperature(0.8).with_seed(7));
            asked.sampler_config.draw = draw;
            match generate_message(&asked, None, "an NPU card", CARD)
                .unwrap()
                .0
            {
                ToWorker::Generate { settings, .. } => settings.seed,
                other => panic!("not a generation: {other:?}"),
            }
        };
        assert_eq!(seed_sent(TokenDraw::Random), Some(7));
        assert_eq!(seed_sent(TokenDraw::Likeliest), None);
    }

    fn schema_of(message: &ToWorker) -> Option<String> {
        match message {
            ToWorker::Generate { json_schema, .. } => json_schema.clone(),
            other => panic!("not a generation: {other:?}"),
        }
    }

    /// specs/0108 INP-3: a response format's schema goes to a worker that holds answers to one.
    #[test]
    fn a_response_format_reaches_a_worker_that_holds_schemas() {
        let schema = serde_json::json!({ "type": "object", "required": ["valve"] });
        let asked = request(
            SamplerConfig::default().with_grammar(GrammarSource::JsonSchema(schema.clone())),
        );
        let (message, _) = generate_message(&asked, None, "the Intel worker", INTEL).unwrap();
        let sent: serde_json::Value = serde_json::from_str(&schema_of(&message).unwrap()).unwrap();
        assert_eq!(sent, schema);
        let refused = generate_message(&asked, None, "an NPU card", CARD).unwrap_err();
        assert!(refused.to_string().contains("grammar"), "{refused}");
        let (plain, _) =
            generate_message(&request(SamplerConfig::greedy()), None, "x", INTEL).unwrap();
        assert_eq!(schema_of(&plain), None);
    }

    /// specs/0108 INP-3: a grammar in the engine's grammar language is refused naming the worker.
    #[test]
    fn a_grammar_without_a_schema_is_refused_naming_the_worker() {
        let asked = request(
            SamplerConfig::default()
                .with_grammar(GrammarSource::Lark("start: \"yes\"".to_string())),
        );
        let refused =
            generate_message(&asked, None, "the Intel language worker", INTEL).unwrap_err();
        let message = refused.to_string();
        assert!(message.contains("the Intel language worker"), "{message}");
        assert!(message.contains("JSON schemas"), "{message}");
    }

    /// specs/0136: a worker without the engine's token selection refuses a thinking budget by
    /// name rather than answer with it ignored.
    #[test]
    fn a_thinking_budget_is_refused_naming_it() {
        let asked = request(SamplerConfig::greedy().with_thinking_budget(64));
        let refused = generate_message(&asked, None, "an NPU card", CARD).unwrap_err();
        assert!(refused.to_string().contains("thinking_budget"), "{refused}");
    }

    /// specs/0184, RTA-5: the service asks for room to answer by itself, so a
    /// worker that cannot keep it answers as before.
    #[test]
    fn a_request_that_keeps_room_to_answer_is_not_refused() {
        let sampler = SamplerConfig::greedy().keeping_room_to_answer();
        generate_message(&request(sampler.clone()), None, "an NPU card", CARD).unwrap();
        let with_budget = request(sampler.with_thinking_budget(64));
        let refused = generate_message(&with_budget, None, "an NPU card", CARD).unwrap_err();
        assert!(refused.to_string().contains("thinking_budget"), "{refused}");
    }

    /// specs/0108 INP-4 and INP-5: a count carries the conversation; media on a text model is
    /// refused naming the missing vision part.
    #[test]
    fn a_count_carries_the_conversation_and_media_needs_a_vision_part() {
        let asked = request(SamplerConfig::greedy());
        match count_message(&asked, None, "x").unwrap() {
            ToWorker::Count {
                messages, tools, ..
            } => {
                assert_eq!(messages.len(), 1);
                assert!(messages[0].contains("Which valve?"));
                assert!(tools.is_empty());
            }
            other => panic!("not a count: {other:?}"),
        }
        let mut with_image = request(SamplerConfig::greedy());
        with_image.media.push(MediaItem {
            kind: MediaKind::Image {
                width: 1,
                height: 1,
                rgb: vec![0, 0, 0],
            },
            sha256: String::new(),
        });
        for refused in [
            count_message(&with_image, None, "the Intel language worker").unwrap_err(),
            generate_message(&with_image, None, "the Intel language worker", INTEL).unwrap_err(),
        ] {
            let message = refused.to_string();
            assert!(message.contains("no vision part"), "{message}");
            assert!(message.contains("the Intel language worker"), "{message}");
        }
    }
}

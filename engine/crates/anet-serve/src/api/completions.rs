//! `POST /v1/completions` and what `/api/generate` shares with it: a text
//! completed without a conversation (specs/0172, FIM-1 to FIM-13, FIM-21
//! and FIM-26).

use super::bounds::{
    bound, bound_keep_alive, bound_model_name, bound_nucleus, bound_stop, bound_temperature,
    build_sampler,
};
use super::completion_answer;
use super::in_flight::RequestKind;
use super::local::store_model_name;
use super::stream::Generation;
use super::types::StopSpec;
use super::{ApiError, AppState, load_blocking, parse_body};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use crate::text_completion::TextCompletion;
use anet_explain::sampler_config::SamplerConfig;
use anet_explain::text_prompt::TextPrompt;
use anet_trust::{Action, Resource, ServeSettings, Session};
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use axum::response::Response;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::time::Instant;

const MAX_COMPLETIONS_AT_ONCE: u32 = 8;
const MAX_STOP_STRINGS: usize = 16;
const DEFAULT_MAX_TOKENS: u32 = 16;
/// Code is completed greedily unless the caller says otherwise.
const DEFAULT_TEMPERATURE: f32 = 0.0;

type ChangesNothing = fn(&Value) -> bool;

/// Fields that would change the answer and are not applied, each with the
/// values that change nothing (FIM-4).
const NOT_APPLIED: [(&str, ChangesNothing); 26] = [
    ("n", is_one),
    ("best_of", is_one),
    ("echo", is_false),
    ("logprobs", is_false),
    ("logit_bias", is_empty_object),
    ("presence_penalty", is_zero),
    ("frequency_penalty", is_zero),
    ("repeat_penalty", is_one),
    ("repetition_penalty", is_one),
    ("min_p", is_zero),
    ("min_tokens", is_zero),
    ("response_format", is_plain_text),
    ("max_completion_tokens", never),
    ("grammar", is_empty_text),
    ("json_schema", never),
    ("structured_outputs", never),
    ("guided_json", never),
    ("guided_regex", never),
    ("guided_choice", never),
    ("guided_grammar", never),
    ("ignore_eos", is_false),
    ("mirostat", is_zero),
    ("typical_p", is_one),
    ("top_a", is_zero),
    ("dry_multiplier", is_zero),
    ("xtc_probability", is_zero),
];

fn never(_: &Value) -> bool {
    false
}

fn is_empty_text(value: &Value) -> bool {
    value.as_str().is_some_and(str::is_empty)
}

fn is_one(value: &Value) -> bool {
    value.as_f64() == Some(1.0)
}

fn is_zero(value: &Value) -> bool {
    value.as_f64() == Some(0.0)
}

fn is_false(value: &Value) -> bool {
    *value == Value::Bool(false)
}

fn is_empty_object(value: &Value) -> bool {
    value.as_object().is_some_and(Map::is_empty)
}

fn is_plain_text(value: &Value) -> bool {
    value.get("type").and_then(Value::as_str) == Some("text")
}

#[derive(Debug, Deserialize)]
pub(super) struct CompletionBody {
    model: Option<String>,
    prompt: Option<Value>,
    suffix: Option<String>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    seed: Option<u32>,
    stop: Option<StopSpec>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    keep_alive: Option<i64>,
    #[serde(flatten)]
    further: Map<String, Value>,
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

/// A completion as either route asks for it, before the model's own limits.
#[derive(Debug, PartialEq)]
pub(super) struct WantedCompletion {
    pub(super) model: String,
    pub(super) prompt: String,
    /// The text after the cursor, where the caller sent it apart.
    pub(super) suffix: Option<String>,
    /// `None` for as many as the model may write.
    pub(super) max_tokens: Option<u32>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) top_k: Option<u32>,
    pub(super) seed: Option<u32>,
    pub(super) stop: Vec<String>,
    pub(super) keep_alive: Option<i64>,
}

/// FIM-9.
pub(super) fn bound_completion_stop(stop: Option<StopSpec>) -> Result<Vec<String>, ServeError> {
    bound_stop(stop, MAX_STOP_STRINGS)
}

struct Wanted {
    completion: WantedCompletion,
    stream: bool,
    include_usage: bool,
}

fn wanted(body: CompletionBody) -> Result<Wanted, ServeError> {
    for (field, changes_nothing) in NOT_APPLIED {
        let is_refused = body
            .further
            .get(field)
            .is_some_and(|value| !value.is_null() && !changes_nothing(value));
        if is_refused {
            return Err(bound(field, "is not supported on a completion"));
        }
    }
    let prompt = match body.prompt {
        Some(Value::String(prompt)) => prompt,
        Some(Value::Null) | None => return Err(bound("prompt", "a prompt is required")),
        Some(_) => return Err(bound("prompt", "must be one string")),
    };
    Ok(Wanted {
        completion: WantedCompletion {
            model: store_model_name(&bound_model_name(body.model)?),
            prompt,
            suffix: body.suffix,
            max_tokens: Some(body.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS)),
            temperature: body.temperature,
            top_p: body.top_p,
            top_k: body.top_k,
            seed: body.seed,
            stop: bound_completion_stop(body.stop)?,
            keep_alive: body.keep_alive,
        },
        stream: body.stream.unwrap_or(false),
        include_usage: body
            .stream_options
            .and_then(|options| options.include_usage)
            .unwrap_or(false),
    })
}

#[derive(Debug)]
struct BoundedCompletion {
    sampler: SamplerConfig,
    max_tokens: u32,
    keep_alive_seconds: Option<i64>,
}

fn bounded(
    wanted: &WantedCompletion,
    settings: &ServeSettings,
) -> Result<BoundedCompletion, ServeError> {
    for (field, text) in [
        ("prompt", Some(&wanted.prompt)),
        ("suffix", wanted.suffix.as_ref()),
    ] {
        if text.is_some_and(|text| text.contains('\0')) {
            return Err(bound(field, "holds a NUL character"));
        }
    }
    let temperature = bound_temperature(wanted.temperature, DEFAULT_TEMPERATURE)?;
    let (top_p, top_k) = bound_nucleus(wanted.top_p, wanted.top_k)?;
    let most_tokens = settings.max_response_tokens;
    Ok(BoundedCompletion {
        sampler: build_sampler(temperature, top_p, top_k, wanted.seed, None)?,
        max_tokens: wanted.max_tokens.unwrap_or(most_tokens).min(most_tokens),
        keep_alive_seconds: bound_keep_alive(wanted.keep_alive)?,
    })
}

pub(super) enum StartedCompletion {
    Answering(Box<Generation>),
    /// The request had no text, so the model was loaded for the next one
    /// (FIM-11).
    ModelLoaded,
}

/// The one path from either route's completion to the engine.
pub(super) async fn start_completion(
    state: &AppState,
    connection: &ConnectionInfo,
    session: &Session,
    wanted: WantedCompletion,
) -> Result<StartedCompletion, ServeError> {
    let taken_up = Instant::now();
    let settle = |error| state.settle(connection, error);
    let settings = state.settings_for(Some(&wanted.model));
    let bounded = state.refuse_recorded(session, bounded(&wanted, &settings))?;
    let slot = state.in_flight.take_slot(
        connection,
        session,
        RequestKind::TextCompletion,
        MAX_COMPLETIONS_AT_ONCE,
    )?;
    state
        .access
        .authorize(session, Action::Chat, Resource::Model(&wanted.model))
        .map_err(|error| settle(error.into()))?;
    let model = load_blocking(state, session, &wanted.model)
        .await
        .map_err(settle)?;
    if wanted.prompt.is_empty() && wanted.suffix.is_none() {
        state
            .engine
            .note_use(&model.name, bounded.keep_alive_seconds)
            .map_err(settle)?;
        return Ok(StartedCompletion::ModelLoaded);
    }
    let answer_limit = state.answer_limit_of(&model);
    let Some(facts) = model.text_completion else {
        return Err(if model.role.is_pooled() {
            ServeError::ModelRole {
                model: model.name,
                role: model.role.to_string(),
                wanted: anet_trust::ModelRole::EXPLANATION,
            }
        } else {
            ServeError::NoTextCompletion(format!("Model {:?}", model.name))
        });
    };
    let prompt = match wanted.suffix {
        None => TextPrompt::Raw {
            text: wanted.prompt,
        },
        Some(after) => TextPrompt::Around {
            before: wanted.prompt,
            after,
            format: facts.infill.map_err(|reason| ServeError::CannotFillIn {
                model: model.name.clone(),
                reason,
            })?,
        },
    };
    let max_tokens = bounded.max_tokens.min(answer_limit);
    let completion = TextCompletion {
        prompt,
        sampler: bounded.sampler,
        max_tokens,
        keep_alive_seconds: bounded.keep_alive_seconds,
    };
    let handle = state
        .engine
        .complete_text(session, &model.name, completion)
        .map_err(settle)?;
    let generation = Generation::start(handle, &model.name, wanted.stop, max_tokens)
        .await?
        .holding(slot.into())
        .counted(state.engine.metrics(), &model.name, taken_up);
    Ok(StartedCompletion::Answering(Box::new(generation)))
}

pub(super) async fn completions(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let body: CompletionBody = state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let named = body.model.clone();
    let wanted = state.refuse_recorded(&session, wanted(body))?;
    // The answer names the model as the caller did.
    let model = named.unwrap_or_else(|| wanted.completion.model.clone());
    let started = start_completion(&state, &connection, &session, wanted.completion).await?;
    Ok(if wanted.stream {
        completion_answer::streamed(started, model, wanted.include_usage)?
    } else {
        completion_answer::collected(started, model).await?
    })
}

/// The route's parse and bounds, for the request-body fuzz target (FIM-49).
#[cfg(fuzzing)]
pub(super) fn fuzz_body(body: &[u8], settings: &ServeSettings) {
    if let Ok(body) = parse_body::<CompletionBody>(body, settings)
        && let Ok(wanted) = wanted(body)
    {
        fuzz_bounds(&wanted.completion, settings);
    }
}

#[cfg(fuzzing)]
pub(super) fn fuzz_bounds(wanted: &WantedCompletion, settings: &ServeSettings) {
    if let Ok(bounded) = bounded(wanted, settings) {
        assert!(bounded.max_tokens <= settings.max_response_tokens);
    }
}

#[cfg(test)]
#[path = "completions_tests.rs"]
mod tests;

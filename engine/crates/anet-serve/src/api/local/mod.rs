//! The local-model API that desktop apps and their libraries speak, served
//! on loopback in the personal profile (specs/0147, TWI-7). Each route
//! authenticates like every other route and is translated into the engine's
//! own chat, embedding and model calls; nothing here bypasses a bound.

mod generate;
mod reply;
mod translate;

use super::completions::{StartedCompletion, WantedCompletion, start_completion};
use super::embeddings::Embedded;
use super::sampling_details::SamplingFields;
use super::types::EmbeddingsRequest;
use super::{ApiError, AppState, parse_body, start_chat};
use crate::errors::ServeError;
use crate::peer::{ConnectionInfo, Entry};
use crate::release_catalog::listed_name;
use anet_trust::access::{Action, Resource};
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use bytes::Bytes;
use generate::LocalGenerateRequest;
pub(super) use generate::WantedAnswer;
use reply::Shape;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Instant;
pub use translate::store_model_name;

/// The API level these routes answer as, which apps read to decide what
/// they may ask for.
const API_VERSION: &str = "0.40.0";

/// An error in the API's own shape, `{"error": "..."}`.
pub struct LocalError(pub(super) ServeError);

impl From<ServeError> for LocalError {
    fn from(error: ServeError) -> Self {
        Self(error)
    }
}

impl From<ApiError> for LocalError {
    fn from(error: ApiError) -> Self {
        Self(error.0)
    }
}

impl IntoResponse for LocalError {
    fn into_response(self) -> Response {
        let status =
            StatusCode::from_u16(self.0.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        if status.is_server_error() {
            tracing::error!(error = %self.0, "request failed");
        }
        (status, Json(json!({ "error": self.0.to_string() }))).into_response()
    }
}

/// On the loopback listener, a request that names another host, or that a
/// web page from another site sent, is refused before any route reads it:
/// that is how a page in the person's browser would reach the service
/// (TWI-7). The socket and the network listener have their own checks.
pub async fn refuse_foreign_requests(
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if connection.entry == Entry::LocalPort {
        let header = |name: axum::http::HeaderName| {
            request
                .headers()
                .get(name)
                .and_then(|value| value.to_str().ok())
        };
        if !crate::loopback::request_is_local(
            header(axum::http::header::HOST),
            header(axum::http::header::ORIGIN),
        ) {
            return LocalError(ServeError::CrossSiteRequest).into_response();
        }
    }
    next.run(request).await
}

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/", get(running).head(running))
        .route("/api/version", get(version))
        .route("/api/tags", get(tags).head(tags))
        .route("/api/show", post(show))
        .route("/api/ps", get(running_models))
        .route(
            "/api/chat",
            post(chat).layer(axum::middleware::map_response(
                super::generated_mark::mark_generated,
            )),
        )
        .route(
            "/api/generate",
            post(answer_generate).layer(axum::middleware::map_response(
                super::generated_mark::mark_generated,
            )),
        )
        .route("/api/embed", post(embed))
        .route("/api/embeddings", post(embeddings_single))
        .route("/api/pull", post(pull_by_command))
        .route("/api/delete", delete(remove))
}

/// The service never downloads (specs/0147, TWI-15), so an app that asks it
/// to pull is told, in the API's own error shape, which command does.
async fn pull_by_command() -> Response {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({
            "error": "this engine pulls models with its command, which checks each file before the service signs it: anet pull <model>"
        })),
    )
        .into_response()
}

async fn running() -> &'static str {
    "anet is running"
}

async fn version() -> Json<Value> {
    Json(json!({ "version": API_VERSION }))
}

fn digest_of(info: &crate::engine::ModelInfo) -> String {
    info.digest.to_string()
}

fn capabilities(info: &crate::engine::ModelInfo) -> Vec<&'static str> {
    if info.role == anet_trust::ModelRole::embedding() {
        return vec!["embedding"];
    }
    let mut capabilities = vec!["completion"];
    if !info.is_completion_only() {
        capabilities.push("tools");
    }
    if info
        .text_completion
        .is_some_and(|facts| facts.infill.is_ok())
    {
        capabilities.push("insert");
    }
    if info.media.contains(&"vision") {
        capabilities.push("vision");
    }
    capabilities
}

/// The details apps show beside a model's name (specs/0156, CMD-15).
fn details(info: &crate::engine::ModelInfo) -> Value {
    match &info.description {
        Some(description) => json!({
            "format": "gguf",
            "family": description.family,
            "families": [description.family],
            "parameter_size": description.parameter_size(),
            "quantization_level": description.quantization,
        }),
        None => json!({}),
    }
}

fn model_info(info: &crate::engine::ModelInfo) -> Value {
    let mut stated = json!({
        "anet.digest": digest_of(info),
        "anet.version": info.version,
        "anet.signer": info.signer,
    });
    if let Some(description) = &info.description {
        stated["general.architecture"] = json!(description.family);
        stated["general.parameter_count"] = json!(description.parameters);
        if let Some(context_length) = description.context_length {
            stated[format!("{}.context_length", description.family)] = json!(context_length);
        }
    }
    stated
}

pub(super) async fn tags(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<Value>, LocalError> {
    let session = state.authenticate(&connection, &headers)?;
    let models = state
        .list_models(&session)
        .await
        .map_err(|error| state.settle(&connection, error))?;
    let listed: Vec<Value> = models
        .iter()
        .map(|info| {
            let name = listed_name(info)?;
            Ok(json!({
                "name": name,
                "model": name,
                "modified_at": reply::now(),
                "size": info.bytes,
                "digest": digest_of(info),
                "details": details(info),
                "capabilities": capabilities(info),
            }))
        })
        .collect::<Result<_, ServeError>>()?;
    Ok(Json(json!({ "models": listed })))
}

/// A request about one model, which older apps name in `name`.
#[derive(Deserialize)]
struct NamedModelRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    name: String,
}

impl NamedModelRequest {
    fn requested(self) -> String {
        if self.model.is_empty() {
            self.name
        } else {
            self.model
        }
    }
}

/// `DELETE /api/delete` (specs/0156, CMD-7).
async fn remove(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<StatusCode, LocalError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: NamedModelRequest =
        state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let name = store_model_name(&request.requested());
    super::model_removal::remove_model(&state, &connection, &headers, name).await?;
    Ok(StatusCode::OK)
}

pub(super) async fn show(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>, LocalError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: NamedModelRequest =
        state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let requested = request.requested();
    let name = store_model_name(&requested);
    let models = state
        .list_models(&session)
        .await
        .map_err(|error| state.settle(&connection, error))?;
    let info = models
        .iter()
        .find(|info| info.name == name)
        .ok_or_else(|| ServeError::UnknownModel(requested.clone()))?;
    let mut shown = json!({
        "details": details(info),
        "model_info": model_info(info),
        "capabilities": capabilities(info),
        "modified_at": reply::now(),
    });
    if let Some(sampling) = &info.sampling {
        let fields = SamplingFields::of(sampling, settings.sampling_values.get(&info.name));
        shown["parameters"] = json!(fields.parameter_lines());
        shown["sampling"] = serde_json::to_value(fields)
            .map_err(|error| ServeError::Engine(format!("the sampling values: {error}")))?;
    }
    Ok(Json(shown))
}

async fn running_models(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<Value>, LocalError> {
    let session = state.authenticate(&connection, &headers)?;
    state
        .access
        .authorize(&session, Action::ReadModels, Resource::Engine)
        .map_err(|error| state.settle(&connection, error.into()))?;
    let models = state
        .list_models(&session)
        .await
        .map_err(|error| state.settle(&connection, error))?;
    let default_keep_alive = state.settings().keep_alive_seconds;
    let listed: Vec<Value> = state
        .engine
        .loaded()
        .into_iter()
        .filter_map(|loaded| {
            let info = models.iter().find(|info| info.name == loaded.name)?;
            let keep_alive = loaded.keep_alive_seconds.unwrap_or(default_keep_alive);
            let expires_at = match u64::try_from(keep_alive) {
                Ok(seconds) => {
                    chrono::Utc::now()
                        + chrono::Duration::from_std(
                            std::time::Duration::from_secs(seconds).saturating_sub(loaded.idle),
                        )
                        .unwrap_or(chrono::Duration::MAX)
                }
                // A negative keep-alive keeps the model loaded.
                Err(_) => chrono::DateTime::<chrono::Utc>::MAX_UTC,
            };
            Some(listed_name(info).map(|name| {
                json!({
                    "name": name,
                    "model": name,
                    "size": info.estimated_bytes,
                    "digest": digest_of(info),
                    "details": details(info),
                    "expires_at": expires_at.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
                })
            }))
        })
        .collect::<Result<_, ServeError>>()?;
    Ok(Json(json!({ "models": listed })))
}

async fn chat(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, LocalError> {
    let started_at = Instant::now();
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: translate::LocalChatRequest =
        state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let requested = request.model.clone();
    let request = state.refuse_recorded(&session, translate::chat_request(request))?;
    answer(
        &state,
        &connection,
        &session,
        request,
        requested,
        Shape::Chat,
        started_at,
    )
    .await
}

pub(super) async fn answer_generate(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, LocalError> {
    let started_at = Instant::now();
    let session = state.authenticate(&connection, &headers)?;
    let request: LocalGenerateRequest =
        state.refuse_recorded(&session, parse_body(&body, &state.settings()))?;
    let requested = request.model.clone();
    match state.refuse_recorded(&session, generate::wanted(request))? {
        WantedAnswer::Chat(request) => {
            answer(
                &state,
                &connection,
                &session,
                *request,
                requested,
                Shape::Generate,
                started_at,
            )
            .await
        }
        WantedAnswer::Completion { completion, stream } => {
            complete(
                &state,
                &connection,
                &session,
                completion,
                stream,
                requested,
                started_at,
            )
            .await
        }
    }
}

#[cfg(fuzzing)]
pub(super) fn fuzz_generate_body(
    body: &[u8],
    settings: &anet_trust::ServeSettings,
) -> Option<WantedAnswer> {
    let request = parse_body::<LocalGenerateRequest>(body, settings).ok()?;
    generate::wanted(request).ok()
}

/// `/api/generate` as the address for editors offers it: completions and
/// nothing that goes through a chat template (specs/0172, FIM-40).
pub(super) async fn answer_generate_for_editor(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, LocalError> {
    let started_at = Instant::now();
    let session = state.authenticate(&connection, &headers)?;
    let request: LocalGenerateRequest =
        state.refuse_recorded(&session, parse_body(&body, &state.settings()))?;
    let requested = request.model.clone();
    let wanted = state.refuse_recorded(&session, generate::wanted(request))?;
    let WantedAnswer::Completion { completion, stream } = wanted else {
        return Err(ServeError::EditorAnswersNoChat.into());
    };
    complete(
        &state,
        &connection,
        &session,
        completion,
        stream,
        requested,
        started_at,
    )
    .await
}

async fn complete(
    state: &AppState,
    connection: &ConnectionInfo,
    session: &anet_trust::Session,
    completion: WantedCompletion,
    stream: bool,
    requested: String,
    started_at: Instant,
) -> Result<Response, LocalError> {
    let generation = match start_completion(state, connection, session, completion).await? {
        StartedCompletion::ModelLoaded => {
            return Ok(reply::loaded(&requested, stream, started_at));
        }
        StartedCompletion::Answering(generation) => *generation,
    };
    let shape = Shape::Generate;
    Ok(if stream {
        reply::streamed(generation, requested, shape, None, started_at)
    } else {
        reply::collected(generation, requested, shape, None, started_at).await?
    })
}

async fn answer(
    state: &AppState,
    connection: &ConnectionInfo,
    session: &anet_trust::Session,
    request: super::types::ChatCompletionRequest,
    requested: String,
    shape: Shape,
    started_at: Instant,
) -> Result<Response, LocalError> {
    let started = start_chat(state, connection, session, request).await?;
    // The answer names the model as the app asked for it, so an app that
    // matches answers to its requests by name finds them.
    if started.stream {
        Ok(reply::streamed(
            started.generation,
            requested,
            shape,
            started.tool_plan,
            started_at,
        ))
    } else {
        Ok(reply::collected(
            started.generation,
            requested,
            shape,
            started.tool_plan,
            started_at,
        )
        .await?)
    }
}

#[derive(Deserialize)]
struct EmbedRequest {
    model: String,
    input: Value,
    keep_alive: Option<Value>,
    #[serde(default)]
    truncate: Option<bool>,
    dimensions: Option<u32>,
}

async fn run_embeddings(
    state: &AppState,
    connection: &ConnectionInfo,
    headers: &HeaderMap,
    model: &str,
    input: Value,
) -> Result<Embedded, ServeError> {
    let session = state.authenticate(connection, headers)?;
    let request = EmbeddingsRequest {
        model: Some(store_model_name(model).to_string()),
        input: Some(input),
        encoding_format: None,
        dimensions: None,
    };
    super::embeddings::embed(state, connection, &session, request).await
}

#[derive(Serialize)]
struct EmbedResponse {
    model: String,
    embeddings: Vec<Vec<f32>>,
    total_duration: u64,
    prompt_eval_count: u32,
}

async fn embed(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<EmbedResponse>, LocalError> {
    let started_at = Instant::now();
    let settings = state.settings();
    let request: EmbedRequest = parse_body(&body, &settings)?;
    if request.dimensions.is_some() {
        return Err(ServeError::Bound {
            field: "dimensions",
            reason: "is not supported; the model's own width is answered".to_string(),
        }
        .into());
    }
    if request.truncate == Some(false) || request.keep_alive.is_some() {
        return Err(ServeError::Bound {
            field: if request.keep_alive.is_some() {
                "keep_alive"
            } else {
                "truncate"
            },
            reason: "is not supported on embeddings; the site's settings apply".to_string(),
        }
        .into());
    }
    let embedded =
        run_embeddings(&state, &connection, &headers, &request.model, request.input).await?;
    Ok(Json(EmbedResponse {
        model: request.model,
        embeddings: embedded.vectors,
        total_duration: started_at.elapsed().as_nanos() as u64,
        prompt_eval_count: embedded.prompt_tokens,
    }))
}

#[derive(Serialize)]
struct SingleEmbeddingResponse {
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct SingleEmbeddingRequest {
    model: String,
    prompt: String,
}

/// The older one-input route, which answers `{"embedding": [...]}`.
async fn embeddings_single(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<SingleEmbeddingResponse>, LocalError> {
    let settings = state.settings();
    let request: SingleEmbeddingRequest = parse_body(&body, &settings)?;
    let mut embedded = run_embeddings(
        &state,
        &connection,
        &headers,
        &request.model,
        Value::String(request.prompt),
    )
    .await?;
    let embedding = embedded.vectors.pop().ok_or_else(|| {
        ServeError::Engine("the engine answered no embedding for one input".to_string())
    })?;
    Ok(Json(SingleEmbeddingResponse { embedding }))
}

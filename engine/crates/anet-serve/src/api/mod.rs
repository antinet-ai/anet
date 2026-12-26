//! The routes (specs/0015, specs/0020, specs/0023 VEN-26) and their
//! handlers: every request is authenticated by its connection, bounded,
//! checked under the rules and answered in the OpenAI chat-completions
//! shape or, on `/v1/messages`, the Anthropic Messages shape.

mod accounts;
mod audio;
mod board;
mod body;
pub mod bounds;
mod bundles;
mod changes;
mod companion_import;
mod completion_answer;
mod completions;
mod connected;
mod connections;
mod console;
mod drafting_status;
pub(crate) mod editor;
pub mod embeddings;
#[cfg(fuzzing)]
#[doc(hidden)]
pub mod fuzzing;
pub mod generated_mark;
mod in_flight;
mod left_out;
mod local;
mod long_conversation;
pub use local::store_model_name;
pub mod messages;
mod model_import;
pub mod model_kind;
mod model_limits;
mod model_removal;
pub mod program_requests;
mod pull_check;
pub mod records;
pub mod rerank;
pub mod responses;
mod service_stop;
mod signed_bundle;
pub mod stream;
pub mod tasks;
pub mod thinking_budget;
mod tool_answer;
mod tool_references;
pub mod tools;
mod turns;
pub mod typed;
pub mod types;

use crate::decisions::Tasks;
use crate::engine::{CompletionHandle, Engine, UnloadReason};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use crate::process::ServiceProcess;
use crate::scheduler::ModelQueues;
use crate::sessions::ConnectionSessions;
use anet_explain::EngineBudget;
use anet_trust::errors::AccessError;
use anet_trust::{
    AccessControl, Action, ModelRole, ModelStore, Resource, SecurityEvent, SecurityEventKind,
    SecurityLog, ServeSettings, Session,
};
use axum::extract::{ConnectInfo, DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use bounds::KeptMessages;
use bytes::Bytes;
use connected::{ConnectedAnswer, ConnectedRequest};
use drafting_status::DraftingStatus;
use in_flight::{InFlight, InFlightSlot, RequestKind};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tools::ToolPlan;
use types::*;
use zeroize::Zeroizing;

const SOURCE: &str = env!("CARGO_PKG_NAME");

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<dyn Engine>,
    pub queues: Arc<ModelQueues>,
    pub sessions: Arc<ConnectionSessions>,
    pub access: Arc<AccessControl>,
    pub log: Arc<SecurityLog>,
    pub store: Arc<ModelStore>,
    pub budget: Arc<EngineBudget>,
    pub tasks: Arc<Tasks>,
    pub import_directory: PathBuf,
    pub started: Instant,
    /// The built console's directory (specs/0042, CON-1).
    pub console: Option<PathBuf>,
    /// The typed-decision models (specs/0047).
    pub typed: Arc<crate::typed::TypedModels>,
    /// The speech-to-text models (specs/0097).
    pub transcriptions: Arc<crate::transcription::Transcriptions>,
    /// The folders and databases models may answer from (specs/0170);
    /// `None` in a product that offers none.
    connections: Option<Arc<crate::connections::Connections>>,
    /// The process this service runs in, and how it is asked to stop
    /// (specs/0156, CMD-11, CMD-14).
    pub(crate) process: Arc<ServiceProcess>,
    /// The address for editors, where the owner has opened it (specs/0172).
    pub(crate) editor: Arc<crate::editor::EditorPort>,
    /// One language or embedding model import at a time (specs/0067, TMF-8).
    model_import: Arc<tokio::sync::Mutex<()>>,
    in_flight: InFlight,
}

/// A held model-import lock (LCF-11).
pub(super) type ModelImportHold = tokio::sync::OwnedMutexGuard<()>;

/// Runs an import's blocking work holding `hold` until the work ends, so a
/// request dropped while the work runs does not let a second import start
/// beside it (specs/0144, LCF-11).
async fn import_blocking<T: Send + 'static>(
    hold: Option<ModelImportHold>,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, ServeError> {
    tokio::task::spawn_blocking(move || {
        let done = work();
        drop(hold);
        done
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the import task failed: {error}")))
}

impl AppState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine: Arc<dyn Engine>,
        queues: Arc<ModelQueues>,
        sessions: Arc<ConnectionSessions>,
        access: Arc<AccessControl>,
        log: Arc<SecurityLog>,
        store: Arc<ModelStore>,
        budget: Arc<EngineBudget>,
        import_directory: PathBuf,
        tasks: Arc<Tasks>,
    ) -> Self {
        let typed = Arc::new(crate::typed::TypedModels::new(
            None,
            Arc::clone(&store),
            Arc::clone(&access),
            Arc::clone(&log),
            Arc::clone(&budget),
        ));
        let transcriptions = Arc::new(crate::transcription::Transcriptions::new(
            Arc::clone(&store),
            Arc::clone(&access),
            Arc::clone(&log),
            Arc::clone(&budget),
            None,
        ));
        Self {
            engine,
            queues,
            sessions,
            access,
            log,
            store,
            budget,
            tasks,
            transcriptions,
            import_directory,
            started: Instant::now(),
            console: None,
            connections: None,
            typed,
            process: Arc::default(),
            editor: Arc::default(),
            model_import: Arc::new(tokio::sync::Mutex::new(())),
            in_flight: InFlight::default(),
        }
    }

    /// The one model import a service runs at a time, whichever route it
    /// came by (specs/0067 TMF-8, specs/0086 PSM-5). The guard is owned so
    /// it can go with the blocking import and be held until that ends,
    /// even when the request that started it is gone (specs/0144, LCF-11).
    fn hold_model_import(&self) -> Result<ModelImportHold, ServeError> {
        Arc::clone(&self.model_import)
            .try_lock_owned()
            .map_err(|_| ServeError::ModelImportBusy)
    }

    /// The site's connections, where this request may be answered from them:
    /// it brings no tools and no answer shape of its own, and its caller may
    /// use one of them (specs/0170, CNX-2, CNX-3, CNX-14).
    fn connections_for(
        &self,
        session: &Session,
        request: &ChatCompletionRequest,
    ) -> Result<Option<Arc<crate::connections::Connections>>, ServeError> {
        let Some(connections) = &self.connections else {
            return Ok(None);
        };
        if request.leaves_tools_to_the_engine() && connections.has_usable(session)? {
            return Ok(Some(Arc::clone(connections)));
        }
        Ok(None)
    }

    /// Lets go of changes that nobody can decide on any more, which a person
    /// or a connection that went may have left (specs/0177, CHG-30).
    pub(crate) async fn tidy_changes(&self) -> Result<(), ServeError> {
        let Some(connections) = self.connections.as_ref().map(Arc::clone) else {
            return Ok(());
        };
        tokio::task::spawn_blocking(move || connections.changes().tidy())
            .await
            .map_err(|error| ServeError::Engine(format!("the change task failed: {error}")))?
    }

    pub(crate) fn with_connections(
        self,
        connections: Arc<crate::connections::Connections>,
    ) -> Self {
        Self {
            connections: Some(connections),
            ..self
        }
    }

    pub(crate) fn with_console(self, console: Option<PathBuf>) -> Self {
        Self { console, ..self }
    }

    pub(crate) fn with_process(self, process: ServiceProcess) -> Self {
        Self {
            process: Arc::new(process),
            ..self
        }
    }

    pub(crate) fn with_typed(self, typed: Arc<crate::typed::TypedModels>) -> Self {
        Self { typed, ..self }
    }

    pub(crate) fn with_transcriptions(
        self,
        transcriptions: Arc<crate::transcription::Transcriptions>,
    ) -> Self {
        Self {
            transcriptions,
            ..self
        }
    }

    fn settings(&self) -> ServeSettings {
        self.access.settings().serve
    }

    /// The settings a request to `model` is bounded by: a loaded model's are
    /// those it was loaded with (specs/0171, CDA-14).
    fn settings_for(&self, model: Option<&str>) -> ServeSettings {
        let settings = self.settings();
        let Some(name) = model else {
            return settings;
        };
        let loaded = self
            .engine
            .loaded()
            .into_iter()
            .find(|loaded| loaded.name == name);
        match loaded.and_then(|loaded| loaded.limits) {
            Some(limits) => settings.with_limits(limits),
            None => settings.for_model(name),
        }
    }

    /// The request's session (SRV-4, SRV-6). A cached program session the
    /// access layer has ended is forgotten, so the next request logs the
    /// peer in again.
    fn authenticate(
        &self,
        connection: &ConnectionInfo,
        headers: &HeaderMap,
    ) -> Result<Session, ServeError> {
        let token = session_token(connection, headers)?;
        self.sessions.authenticate(connection, token.as_deref())
    }

    /// The caller's session, once it is permitted `action` on the engine.
    fn authorized_session(
        &self,
        connection: &ConnectionInfo,
        headers: &HeaderMap,
        action: Action,
    ) -> Result<Session, ServeError> {
        let session = self.authenticate(connection, headers)?;
        self.access
            .authorize(&session, action, Resource::Engine)
            .map_err(|error| self.settle(connection, error.into()))?;
        Ok(session)
    }

    fn settle(&self, connection: &ConnectionInfo, error: ServeError) -> ServeError {
        if matches!(error, ServeError::Access(AccessError::SessionEnded)) {
            self.sessions.forget_program_session(connection);
        }
        error
    }

    fn take_slot(
        &self,
        connection: &ConnectionInfo,
        session: &Session,
        limit: u32,
    ) -> Result<InFlightSlot, ServeError> {
        self.in_flight
            .take_slot(connection, session, RequestKind::Other, limit)
    }

    fn record_refused(&self, session: &Session, field: &str) -> Result<(), ServeError> {
        self.log.record(
            SecurityEvent::new(SecurityEventKind::RequestRefused, SOURCE)
                .field("principal", self.access.pseudonym(session.principal())?)
                .field("field", field),
        )?;
        Ok(())
    }

    /// A refused bound is recorded under the session before it is answered.
    fn refuse_recorded<T>(
        &self,
        session: &Session,
        result: Result<T, ServeError>,
    ) -> Result<T, ServeError> {
        match result {
            Err(error @ ServeError::Bound { field, .. }) => {
                self.record_refused(session, field)?;
                Err(error)
            }
            other => other,
        }
    }
}

/// The session token a request presents, from `Authorization: Bearer` or a
/// non-empty `x-api-key` (specs/0020 MSG-6). An empty `x-api-key` presents
/// nothing, so a bound program can use a client that insists on a key.
/// The browser session's cookie (specs/0042, CON-2).
pub(crate) const SESSION_COOKIE: &str = "anet_session";

/// The token a request presents: its header, or on the network listener the
/// browser session's cookie (CON-2).
fn session_token(
    connection: &ConnectionInfo,
    headers: &HeaderMap,
) -> Result<Option<String>, ServeError> {
    if let Some(token) = bearer_token(headers)? {
        return Ok(Some(token));
    }
    if crate::sessions::network_address(connection).is_none() {
        return Ok(None);
    }
    Ok(session_cookie(headers))
}

pub(crate) fn session_cookie(headers: &HeaderMap) -> Option<String> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|text| text.split(';'))
        .filter_map(|pair| pair.trim().split_once('='))
        .find(|(name, _)| *name == SESSION_COOKIE)
        .map(|(_, value)| value.to_string())
        .filter(|value| !value.is_empty())
}

fn bearer_token(headers: &HeaderMap) -> Result<Option<String>, ServeError> {
    let bearer = match headers.get(header::AUTHORIZATION) {
        None => None,
        Some(value) => {
            let text = value
                .to_str()
                .map_err(|_| ServeError::Unauthenticated("the Authorization header is not text"))?;
            let token = text
                .strip_prefix("Bearer ")
                .ok_or(ServeError::Unauthenticated(
                    "the Authorization header must be a bearer token",
                ))?;
            Some(token.to_string())
        }
    };
    let api_key = match headers.get("x-api-key") {
        None => None,
        Some(value) => {
            let key = value
                .to_str()
                .map_err(|_| ServeError::Unauthenticated("the x-api-key header is not text"))?;
            (!key.is_empty()).then(|| key.to_string())
        }
    };
    match (bearer, api_key) {
        (Some(bearer), Some(api_key)) if bearer != api_key => Err(ServeError::Unauthenticated(
            "the Authorization and x-api-key headers carry different tokens",
        )),
        (Some(token), _) | (None, Some(token)) => Ok(Some(token)),
        (None, None) => Ok(None),
    }
}

/// Every error leaves as the OpenAI error object (SRV-8, SRV-11).
pub struct ApiError(pub ServeError);

impl From<ServeError> for ApiError {
    fn from(error: ServeError) -> Self {
        Self(error)
    }
}

impl From<AccessError> for ApiError {
    fn from(error: AccessError) -> Self {
        Self(ServeError::Access(error))
    }
}

/// The status of a failed request, with every server error logged once
/// whichever route's shape the body takes.
fn failed_status(error: &ServeError) -> StatusCode {
    let status = StatusCode::from_u16(error.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    if status.is_server_error() {
        tracing::error!(error = error.for_the_log(), "request failed");
    }
    status
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = failed_status(&self.0);
        let body = ErrorBody {
            error: ErrorObject {
                message: self.0.to_string(),
                kind: self.0.code(),
                code: status.as_u16(),
            },
        };
        (status, Json(body)).into_response()
    }
}

pub fn router(state: AppState) -> Router {
    let router = Router::new()
        .route("/health", get(health))
        .route("/v1/login", post(login))
        .route("/v1/logout", post(logout))
        .route("/v1/password", post(console::change_password))
        .route(
            "/v1/people",
            get(accounts::people).post(accounts::add_person),
        )
        .route("/v1/people/{name}", delete(accounts::remove_person))
        .route("/v1/people/{name}/roles", put(accounts::set_person_roles))
        .route(
            "/v1/programs",
            get(accounts::programs).post(accounts::add_program),
        )
        .route("/v1/programs/{name}", delete(accounts::remove_program))
        .route("/v1/connections", get(connections::list))
        .route(
            "/v1/connections/{name}",
            put(connections::set).delete(connections::remove),
        )
        .route(
            "/v1/connections/{name}/program",
            get(connections::program_now),
        )
        .route("/v1/connections/{name}/approve", post(connections::approve))
        .route("/v1/changes", get(changes::list))
        .route("/v1/changes/{number}", get(changes::show))
        .route("/v1/changes/{number}/approve", post(changes::approve))
        .route("/v1/changes/{number}/decline", post(changes::decline))
        .route(
            "/v1/changes/{number}/undo",
            get(changes::show_undo).post(changes::undo),
        )
        .route("/v1/editor", put(editor::open).delete(editor::close))
        .route("/console/", get(console::index))
        .route("/console/{*path}", get(console::file))
        .route("/v1/models", get(models))
        .route("/v1/models/load", post(load_model))
        .route("/v1/models/unload", post(unload_model))
        .route(
            "/v1/models/import",
            post(model_import::import).layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/v1/models/import/drafter",
            post(companion_import::import_drafter).layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/v1/models/import/projector",
            post(companion_import::import_projector).layer(DefaultBodyLimit::disable()),
        )
        .route("/v1/models/{name}", delete(model_removal::remove))
        .route(
            "/v1/models/{name}/limits",
            put(model_limits::set).delete(model_limits::reset),
        )
        .route(
            "/v1/models/{name}/limits/{context_tokens}",
            get(model_limits::judge),
        )
        .route("/v1/status", get(status))
        .route("/v1/service/stop", post(service_stop::stop))
        .route("/metrics", get(metrics_page))
        .route("/v1/board/key", get(board::device_key))
        .route(
            "/v1/chat/completions",
            post(chat_completions).layer(axum::middleware::map_response(
                generated_mark::mark_generated,
            )),
        )
        .route(
            "/v1/completions",
            post(completions::completions).layer(axum::middleware::map_response(
                generated_mark::mark_generated,
            )),
        )
        .route(
            "/v1/messages",
            post(messages::messages).layer(axum::middleware::map_response(
                generated_mark::mark_generated,
            )),
        )
        .route("/v1/messages/count_tokens", post(messages::count_tokens))
        .route(
            "/v1/responses",
            post(responses::create).layer(axum::middleware::map_response(
                generated_mark::mark_generated,
            )),
        )
        .route("/v1/responses/input_tokens", post(responses::input_tokens))
        .route("/v1/embeddings", post(embeddings::embeddings))
        .route("/v1/rerank", post(rerank::rerank))
        .route("/rerank", post(rerank::rerank))
        .route("/v1/audio/transcriptions", post(audio::transcriptions))
        .route(
            "/v1/audio/translations",
            post(audio::translations).layer(axum::middleware::map_response(
                generated_mark::mark_generated,
            )),
        )
        .route("/v1/tasks", get(tasks::list_tasks))
        .route("/v1/tasks/{task}/load", post(tasks::load_task))
        .route("/v1/tasks/{task}/unload", post(tasks::unload_task))
        .route("/v1/tasks/{task}/decisions", post(tasks::decide))
        .route(
            "/v1/tasks/{task}/decisions/{id}/explanation",
            get(tasks::explanation).layer(axum::middleware::map_response(
                generated_mark::mark_generated,
            )),
        )
        .route("/v1/tasks/{task}/decisions/{id}/actions", post(tasks::act))
        .route("/v1/records", get(records::read_records))
        .route("/v1/systemone", post(typed::system_one))
        .route("/v1/decisions", post(typed::system_one))
        .route("/v1/typed/decide", post(typed::native_decide))
        .route("/v1/typed/models", get(typed::list))
        .route("/v1/typed/models/{name}/load", post(typed::load))
        .route("/v1/typed/models/{name}/unload", post(typed::unload))
        .route("/v1/typed/decisions/{id}/actions", post(typed::act))
        .route(
            "/v1/typed/import",
            post(typed::import).layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/v1/bundles",
            post(bundles::import).layer(DefaultBodyLimit::disable()),
        )
        .route("/v1/bundles/{digest}", delete(bundles::remove))
        .route(
            "/v1/settings",
            get(tasks::read_settings).put(tasks::write_settings),
        )
        .merge(local::routes());
    // The counting layer is the outermost, so a request the other layers
    // refuse is counted too (MET-3); every layer here runs after routing,
    // so the matched route's template is already known to it.
    router
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            program_requests::certificate_requests,
        ))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            console::refuse_cross_site,
        ))
        .layer(axum::middleware::from_fn(local::refuse_foreign_requests))
        .layer(DefaultBodyLimit::max(
            ServeSettings::MAX_REQUEST_BYTES as usize,
        ))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            count_request,
        ))
        .with_state(state)
}

/// MET-3: each request counted under its route's template and status, with
/// the time to its answer, or to a streamed answer's head.
async fn count_request(
    State(state): State<AppState>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let route = request
        .extensions()
        .get::<axum::extract::MatchedPath>()
        .map_or_else(
            || crate::metrics::UNMATCHED_ROUTE.to_string(),
            |path| path.as_str().to_string(),
        );
    let taken_up = Instant::now();
    let response = next.run(request).await;
    state
        .engine
        .metrics()
        .observe_request(&route, response.status().as_u16(), taken_up.elapsed());
    response
}

/// `GET /metrics` (specs/0150, MET-1, MET-2, MET-5, MET-7).
async fn metrics_page(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    state
        .access
        .authorize(&session, Action::ReadModels, Resource::Engine)
        .map_err(|error| state.settle(&connection, error.into()))?;
    let loaded = state.engine.loaded();
    let gauges = crate::metrics::Gauges {
        waiting: u64::from(state.queues.waiting()),
        in_flight: loaded
            .iter()
            .map(|model| (model.name.clone(), model.in_flight))
            .collect(),
        loaded: loaded.into_iter().map(|model| model.name).collect(),
        budget_bytes: state.budget.memory_bytes(),
        reserved_bytes: state.budget.reserved_bytes(),
        threads: state.budget.threads().get(),
        uptime_seconds: state.started.elapsed().as_secs(),
        version: env!("CARGO_PKG_VERSION"),
        profile: state.access.settings().profile.name(),
    };
    let page = state.engine.metrics().render(&gauges);
    Ok((
        [(
            axum::http::header::CONTENT_TYPE,
            crate::metrics::CONTENT_TYPE,
        )],
        page,
    )
        .into_response())
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
}

fn parse_body<T: serde::de::DeserializeOwned>(
    body: &[u8],
    settings: &ServeSettings,
) -> Result<T, ServeError> {
    if body.len() as u64 > settings.max_request_bytes {
        return Err(ServeError::Bound {
            field: "body",
            reason: format!("at most {} bytes", settings.max_request_bytes),
        });
    }
    serde_json::from_slice(body).map_err(|error| ServeError::Malformed(error.to_string()))
}

async fn login(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let settings = state.settings();
    let request: LoginRequest = parse_body(&body, &settings)?;
    let password = Zeroizing::new(request.password);
    let password = anet_trust::Password::new(password.as_str());
    if crate::sessions::network_address(&connection).is_some() {
        // A browser session, also set as a cookie scripts cannot read (CON-2).
        let token = state
            .sessions
            .login_browser(&connection, &request.name, &password)?;
        let cookie = format!("{SESSION_COOKIE}={token}; HttpOnly; Secure; SameSite=Strict; Path=/");
        let mut response = Json(LoginResponse { token }).into_response();
        response.headers_mut().insert(
            header::SET_COOKIE,
            HeaderValue::from_str(&cookie).map_err(|_| {
                ServeError::Engine("the session cookie is not a header".to_string())
            })?,
        );
        return Ok(response);
    }
    let token = state
        .sessions
        .login_person(&connection, &request.name, &password)?;
    Ok(Json(LoginResponse { token }).into_response())
}

async fn logout(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let token = session_token(&connection, &headers)?
        .ok_or(ServeError::Unauthenticated("a bearer token is required"))?;
    if crate::sessions::network_address(&connection).is_some() {
        state.sessions.logout_browser(&connection, &token)?;
        let mut response = StatusCode::NO_CONTENT.into_response();
        response.headers_mut().insert(
            header::SET_COOKIE,
            HeaderValue::from_static(
                "anet_session=; HttpOnly; Secure; SameSite=Strict; Path=/; Max-Age=0",
            ),
        );
        return Ok(response);
    }
    state.sessions.logout_person(&connection, &token)?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

fn model_object(info: crate::engine::ModelInfo, settings: &ServeSettings) -> ModelObject {
    let stored = settings.clone().for_model(&info.name).limits();
    ModelObject {
        limits_when_loaded_again: info
            .limits
            .filter(|served| *served != stored)
            .map(|_| stored),
        limits: info.limits,
        id: info.name,
        object: "model",
        created: 0,
        owned_by: info.signer,
        role: info.role.to_string(),
        digest: info.digest.to_string(),
        files: info.file_digests.iter().map(ToString::to_string).collect(),
        version: info.version,
        bytes: info.bytes,
        estimated_bytes: info.estimated_bytes,
        loaded: info.loaded,
        media: info.media,
        has_own_tool_format: info.has_own_tool_format,
        text_completion: info.text_completion.map(Into::into),
        cache: info.cache.map(Into::into),
        drafter: info.drafter.map(Into::into),
        description: info.description.map(Into::into),
    }
}

async fn models(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<ModelList>, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    let mut models = state
        .engine
        .models(&session)
        .map_err(|error| state.settle(&connection, error))?;
    models.extend(
        state
            .transcriptions
            .models(&session)
            .map_err(|error| state.settle(&connection, error))?,
    );
    let settings = state.settings();
    Ok(Json(ModelList {
        object: "list",
        data: models
            .into_iter()
            .map(|info| model_object(info, &settings))
            .collect(),
    }))
}

async fn load_model(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<ModelObject>, ApiError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: ModelRequest = parse_body(&body, &settings)?;
    let info = load_blocking(&state, &session, &request.model)
        .await
        .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(model_object(info, &state.settings())))
}

async fn load_blocking(
    state: &AppState,
    session: &Session,
    name: &str,
) -> Result<crate::engine::ModelInfo, ServeError> {
    let engine = Arc::clone(&state.engine);
    let session = session.clone();
    let name = name.to_string();
    tokio::task::spawn_blocking(move || engine.load(&session, &name))
        .await
        .map_err(|error| ServeError::Engine(format!("the load task failed: {error}")))?
}

async fn unload_model(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<UnloadResponse>, ApiError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: UnloadRequest = parse_body(&body, &settings)?;
    state
        .access
        .authorize(&session, Action::UnloadModel, Resource::Engine)
        .map_err(|error| state.settle(&connection, error.into()))?;
    // An unload waits for a load in progress and for the model's runtime to
    // stop (specs/0120, LCS-3), so it runs off the request threads, as a
    // load does.
    let engine = Arc::clone(&state.engine);
    let model = request.model.clone();
    let reason = if request.only_when_idle {
        UnloadReason::RequestedWhenIdle
    } else {
        UnloadReason::Requested
    };
    let unloaded =
        tokio::task::spawn_blocking(move || engine.unload(Some(&session), &model, reason))
            .await
            .map_err(|error| ServeError::Engine(format!("the unload task failed: {error}")))??;
    Ok(Json(UnloadResponse {
        model: request.model,
        unloaded,
    }))
}

async fn status(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<StatusResponse>, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    state
        .access
        .authorize(&session, Action::ReadModels, Resource::Engine)
        .map_err(|error| state.settle(&connection, error.into()))?;
    let mut drafting = state.engine.drafting(&session);
    Ok(Json(StatusResponse {
        uptime_seconds: state.started.elapsed().as_secs(),
        loaded: state
            .engine
            .loaded()
            .into_iter()
            .map(|model| LoadedModelStatus {
                drafting: DraftingStatus::of(drafting.remove(&model.name).unwrap_or_default()),
                name: model.name,
                in_flight: model.in_flight,
                idle_seconds: model.idle.as_secs(),
                pinned: model.pinned,
            })
            .collect(),
        runs_models_in_workers: state.engine.runs_models_in_workers(),
        budget_bytes: state.budget.memory_bytes(),
        reserved_bytes: state.budget.reserved_bytes(),
        threads: state.budget.threads().get(),
        waiting: state.queues.waiting(),
        allow_pull: state.settings().allow_pull,
        load: crate::fit::LoadSettings::of(&state.settings(), state.engine.weight_reading()),
        store_free_bytes: free_store_bytes(&state.store),
        model_max_import_bytes: state.settings().model_max_import_bytes,
        pull_takes: pull_check::PULL_TAKES,
        release: state.process.release,
        build: state.process.build.clone(),
        background: state.process.background,
        profile: state.access.settings().profile.name(),
        editor: state.editor.status(&state.access).await,
    }))
}

/// Only the pull of a drafter needs the figure, so the status goes on
/// without it.
fn free_store_bytes(store: &anet_trust::ModelStore) -> Option<u64> {
    let folder = store.folder();
    anet_host::free_disk_bytes(folder)
        .inspect_err(|error| {
            tracing::warn!(folder = %folder.display(), %error, "the store's disk could not be measured");
        })
        .ok()
}

/// A site's own model becomes a signed base explanation or embedding
/// bundle (SRV-23, VEN-20): the file is linked or copied into a private
/// staging directory under the name it will be served by, signed with the
/// site key, and imported.
pub(super) fn validate_model_name(name: &str) -> Result<(), ServeError> {
    let valid = !name.is_empty()
        && name.len() <= bounds::MAX_MODEL_NAME_BYTES
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !name.starts_with('.');
    if valid {
        Ok(())
    } else {
        Err(ServeError::Bound {
            field: "name",
            reason: "letters, digits, '-', '_' and '.' only, not starting with '.'".to_string(),
        })
    }
}

/// The role an import signs the bundle with: explanation by default,
/// embedding on request, nothing else (VEN-20).
pub(super) fn import_role(role: Option<&str>) -> Result<ModelRole, ServeError> {
    match role {
        None | Some(ModelRole::EXPLANATION) => Ok(ModelRole::explanation()),
        Some(ModelRole::EMBEDDING) => Ok(ModelRole::embedding()),
        Some(ModelRole::RERANKING) => Ok(ModelRole::reranking()),
        Some(ModelRole::MICRO_CHAT) => Ok(ModelRole::micro_chat()),
        Some(other) => Err(ServeError::Bound {
            field: "role",
            reason: format!(
                "{other:?} is not a role a site may import; explanation, embedding, reranking and micro-chat are"
            ),
        }),
    }
}

async fn chat_completions(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: ChatCompletionRequest =
        state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let started = start_chat(&state, &connection, &session, request).await?;
    match (started.tool_plan, started.stream) {
        (Some(plan), true) => Ok(stream::tool_sse_response(
            started.generation,
            started.model,
            plan,
        )?),
        (Some(plan), false) => {
            Ok(stream::tool_collected_response(started.generation, started.model, plan).await?)
        }
        (None, true) => Ok(stream::sse_response(started.generation, started.model)?),
        (None, false) => Ok(stream::collected_response(started.generation, started.model).await?),
    }
}

/// A chat that has its prompt in the context. Its generation holds the
/// request's in-flight slot until the answer has ended.
pub struct StartedChat {
    pub generation: stream::Generation,
    pub model: String,
    pub stream: bool,
    pub tool_plan: Option<ToolPlan>,
}

/// A bounded chat request that holds its in-flight slot, its permit and
/// its loaded model: everything a generation or a count needs before the
/// engine reads the prompt. The model's engine orders the requests and
/// refuses one more than may wait (specs/0063, SCH-6 and SCH-8).
struct PreparedChat {
    bounded: bounds::BoundedRequest,
    slot: InFlightSlot,
    /// Present where the model is offered the site's connections (specs/0170,
    /// CNX-2).
    connected: Option<ConnectedAnswer>,
}

/// The one path from a chat request to the engine, for every route that
/// chats or counts (specs/0020 MSG-1, specs/0050 RSP-1 and RSP-8).
async fn prepare_chat(
    state: &AppState,
    connection: &ConnectionInfo,
    session: &Session,
    mut request: ChatCompletionRequest,
) -> Result<PreparedChat, ServeError> {
    let settings = state.settings_for(request.model.as_deref());
    let connections = state
        .connections_for(session, &request)
        .map_err(|error| state.settle(connection, error))?;
    if let Some(connections) = &connections
        && connections
            .may_change_for(session)
            .map_err(|error| state.settle(connection, error))?
    {
        connected::take_out_closing_lines(&mut request.messages);
    }
    let holds_calls = bounds::holds_calls(&request.messages);
    let kept_messages = match &connections {
        Some(_) => KeptMessages::Always,
        None => KeptMessages::WhereToolsNeedThem,
    };
    let mut bounded = state.refuse_recorded(
        session,
        bounds::bound_request_for(request, &settings, kept_messages),
    )?;
    let slot = state.take_slot(connection, session, settings.max_requests_per_session)?;
    // The rules decide before any engine work (SRV-8), whatever engine
    // stands behind the trait.
    state
        .access
        .authorize(session, Action::Chat, Resource::Model(&bounded.model))
        .map_err(|error| state.settle(connection, error.into()))?;
    let model = load_blocking(state, session, &bounded.model)
        .await
        .map_err(|error| state.settle(connection, error))?;
    let connected = match connections {
        Some(connections) => {
            let offered =
                offer_connections(state, session, connections, &model, &bounded, &settings)
                    .await
                    .map_err(|error| state.settle(connection, error))?;
            match offered.as_ref().and_then(ConnectedAnswer::conversation) {
                Some(conversation) => bounded.conversation = conversation,
                None if !holds_calls => bounded.conversation.tools = None,
                None => {}
            }
            offered
        }
        None => None,
    };
    Ok(PreparedChat {
        bounded,
        slot,
        connected,
    })
}

/// Offers the connections to a model that has a tool format of its own, and
/// room for their tools.
async fn offer_connections(
    state: &AppState,
    session: &Session,
    connections: Arc<crate::connections::Connections>,
    model: &crate::engine::ModelInfo,
    bounded: &bounds::BoundedRequest,
    settings: &ServeSettings,
) -> Result<Option<ConnectedAnswer>, ServeError> {
    let (Some(true), Some(limits)) = (model.has_own_tool_format, &model.limits) else {
        return Ok(None);
    };
    let request = ConnectedRequest {
        engine: Arc::clone(&state.engine),
        connections,
        session: session.clone(),
        model: bounded.model.clone(),
        conversation: bounded.conversation.clone(),
        options: bounded.options.clone(),
        context_tokens: limits.context_tokens,
        most_offered_tools: settings.max_offered_tools as usize,
        most_calls_in_a_round: settings.max_tool_calls as usize,
    };
    tokio::task::spawn_blocking(move || ConnectedAnswer::offer(request))
        .await
        .map_err(|error| ServeError::Engine(format!("the offer task failed: {error}")))?
}

/// The request without its images where the model reads none (specs/0171,
/// CDA-21). Asking first keeps a request within the bounds on media the
/// model would never have been shown.
async fn without_unread_images(
    state: &AppState,
    connection: &ConnectionInfo,
    session: &Session,
    mut request: ChatCompletionRequest,
) -> Result<ChatCompletionRequest, ServeError> {
    if !left_out::holds_images(&request.messages) {
        return Ok(request);
    }
    let Some(name) = request.model.clone() else {
        return Ok(request);
    };
    let engine = Arc::clone(&state.engine);
    let session = session.clone();
    let reads_images = tokio::task::spawn_blocking(move || {
        let loaded = engine.loaded().into_iter().find(|model| model.name == name);
        let media = match loaded {
            Some(model) => model.media,
            None => {
                engine
                    .models(&session)?
                    .into_iter()
                    .find(|model| model.name == name)
                    .ok_or(ServeError::UnknownModel(name))?
                    .media
            }
        };
        Ok::<bool, ServeError>(media.contains(&"vision"))
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the listing task failed: {error}")))?
    .map_err(|error| state.settle(connection, error))?;
    if !reads_images {
        left_out::leave_out_images(&mut request.messages);
    }
    Ok(request)
}

/// A chat request's generation, started once its prompt is in the context.
async fn start_chat(
    state: &AppState,
    connection: &ConnectionInfo,
    session: &Session,
    request: ChatCompletionRequest,
) -> Result<StartedChat, ServeError> {
    let taken_up = std::time::Instant::now();
    let PreparedChat {
        bounded,
        slot,
        connected,
    } = prepare_chat(state, connection, session, request).await?;
    let model = bounded.model.clone();
    let max_tokens = bounded.options.max_tokens;
    let handle: CompletionHandle = state
        .engine
        .complete(session, &model, bounded.conversation, bounded.options)
        .map_err(|error| state.settle(connection, error))?;
    let generation = stream::Generation::start(handle, &model, bounded.stop, max_tokens)
        .await?
        .holding(slot)
        .counted(state.engine.metrics(), &model, taken_up)
        .reading_connections(connected);
    Ok(StartedChat {
        generation,
        model,
        stream: bounded.stream,
        tool_plan: bounded.tool_plan,
    })
}

/// The number of tokens the model would read for a chat request, counted
/// by the engine without generating (specs/0050, RSP-8). The slot is held
/// until the count is back.
async fn count_chat(
    state: &AppState,
    connection: &ConnectionInfo,
    session: &Session,
    request: ChatCompletionRequest,
) -> Result<u32, ServeError> {
    let PreparedChat {
        bounded,
        slot: _slot,
        connected: _,
    } = prepare_chat(state, connection, session, request).await?;
    let engine = Arc::clone(&state.engine);
    let session_for_task = session.clone();
    let model = bounded.model;
    let conversation = bounded.conversation;
    let options = bounded.options;
    let counted = tokio::task::spawn_blocking(move || {
        engine.count(&session_for_task, &model, conversation, options)
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the count task failed: {error}")))?;
    counted.map_err(|error| state.settle(connection, error))
}

#[cfg(test)]
mod import_lock_tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_import_request_keeps_the_lock_until_the_import_ends() {
        let lock = Arc::new(tokio::sync::Mutex::new(()));
        let hold = Arc::clone(&lock).try_lock_owned().unwrap();
        let (started, import_started) = tokio::sync::oneshot::channel();
        let (finish, import_may_finish) = std::sync::mpsc::channel::<()>();
        let request = tokio::spawn(import_blocking(Some(hold), move || {
            started.send(()).unwrap();
            import_may_finish.recv().unwrap();
        }));
        import_started.await.unwrap();

        request.abort();
        assert!(request.await.unwrap_err().is_cancelled());

        assert!(lock.try_lock().is_err(), "the import still runs");
        finish.send(()).unwrap();
        let regained = tokio::time::timeout(std::time::Duration::from_secs(10), lock.lock())
            .await
            .expect("the lock is given back once the import ends");
        drop(regained);
    }
}

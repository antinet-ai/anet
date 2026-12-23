//! The typed-decision routes (specs/0047, TSV-3 to TSV-10): the wire-compatible decision routes,
//! a native route that also returns the decision ids, the model listing, load and unload, the
//! import over the connection and operator actions. Refusals use the imported error body.

use super::body::{create_staged_file, read_import_description, stage_files};
use super::program_requests::RequestId;
use super::tasks::{ActionRequest, bound_action, decision_id};
use super::{AppState, ServeError};
use crate::peer::ConnectionInfo;
use crate::typed::{TypedDecision, TypedRequest, typed_task};
use anet_records::ActionInput;
use anet_trust::sign::{BundleSpec, sign_bundle_directory_with_digests};
use anet_trust::typed::{
    TYPED_ENGINE_ONNX, TYPED_ENTRY_FILE, TYPED_FORMAT_VERSION, check_typed_model_name,
};
use anet_trust::{Action, BundleKind, ModelRole, Resource, TypedModelEntry};
use anet_typed_api::{ErrorBody, ErrorCode, SystemOneResponse, Usage};
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::sync::Arc;

/// The header naming the length of the import's JSON header at the start of the body.
pub(crate) const IMPORT_HEADER_BYTES: &str = "x-anet-typed-header-bytes";
/// The header listing each answer's decision record on the compatible routes (TSV-7).
pub(crate) const DECISIONS_HEADER: &str = "x-anet-decisions";
const TOKENIZER_FILE: &str = "tokenizer.json";
const DECISION_FILE: &str = "decision.json";
const CALIBRATION_FILE: &str = "calibration.json";
const MAX_FILE_NAME_BYTES: usize = 255;

/// A refusal in the imported error body, with the service's status.
pub struct TypedApiError {
    status: StatusCode,
    body: ErrorBody,
}

impl From<ServeError> for TypedApiError {
    fn from(error: ServeError) -> Self {
        let status =
            StatusCode::from_u16(error.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let message = error.to_string();
        let body = match &error {
            ServeError::TypedRefused { code, .. } => {
                ErrorBody::new(ErrorCode::parse(code), message)
            }
            ServeError::TypedStateTruncated(model) => ErrorBody::state_truncated(model),
            ServeError::TypedInputTooLong(tokens) => ErrorBody::input_too_long(*tokens),
            ServeError::TypedModelNotLoaded(_) => {
                ErrorBody::new(ErrorCode::Other("MODEL_NOT_LOADED".to_string()), message)
            }
            ServeError::NoRecords => {
                ErrorBody::new(ErrorCode::Other("NO_RECORDS".to_string()), message)
            }
            ServeError::TypedRunnerFailed { .. } => {
                ErrorBody::new(ErrorCode::InferenceFailed, message)
            }
            ServeError::TypedRunnerOverBudget { .. } => {
                ErrorBody::new(ErrorCode::Other("RUNNER_OVER_BUDGET".to_string()), message)
            }
            ServeError::TypedRuntimeMissing => {
                ErrorBody::new(ErrorCode::Other("RUNTIME_MISSING".to_string()), message)
            }
            ServeError::QueueFull(_) | ServeError::TooManyInFlight(_) => {
                ErrorBody::new(ErrorCode::QueueFull, message)
            }
            ServeError::UnknownModel(_) => ErrorBody::new(ErrorCode::ModelNotFound, message),
            _ => ErrorBody::new(ErrorCode::from_status(status.as_u16()), message),
        };
        Self { status, body }
    }
}

impl From<ErrorBody> for TypedApiError {
    fn from(body: ErrorBody) -> Self {
        let status =
            StatusCode::from_u16(body.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        Self { status, body }
    }
}

impl IntoResponse for TypedApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}

/// Which decision route answers: the compatible ones refuse a cut state, the native one reports
/// it (TSV-7, TSV-8).
#[derive(Clone, Copy, PartialEq, Eq)]
enum DecideRoute {
    Compatible,
    Native,
}

#[derive(Serialize)]
pub struct NativeDecideResponse {
    model: String,
    answers: IndexMap<String, anet_typed_api::Answer>,
    usage: Usage,
    decisions: IndexMap<String, String>,
    state_truncated: bool,
}

fn request_id() -> Result<String, ServeError> {
    let mut bytes = [0u8; 16];
    aws_lc_rs::rand::fill(&mut bytes)
        .map_err(|_| ServeError::Engine("the random number source failed".to_string()))?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

/// Question ids may hold any character, so the header carries them percent-encoded.
fn percent_encode(text: &str) -> String {
    let mut encoded = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

fn wire_answers(
    decided: &TypedDecision,
) -> Result<IndexMap<String, anet_typed_api::Answer>, ServeError> {
    decided
        .questions
        .iter()
        .zip(&decided.answers)
        .map(|((id, question), answer)| {
            let answer = serde_json::from_value(answer.to_typesafe(question)).map_err(|error| {
                ServeError::Engine(format!("an answer does not fit the wire shape: {error}"))
            })?;
            Ok((id.clone(), answer))
        })
        .collect()
}

async fn decide_common(
    state: &AppState,
    connection: &ConnectionInfo,
    headers: &HeaderMap,
    body: &Bytes,
    route: DecideRoute,
    caller_request_id: Option<String>,
) -> Result<(TypedDecision, IndexMap<String, anet_typed_api::Answer>), TypedApiError> {
    let settings = state.settings();
    let session = state
        .authenticate(connection, headers)
        .map_err(|error| state.settle(connection, error))?;
    if body.len() as u64 > settings.max_request_bytes {
        return Err(ErrorBody::new(
            ErrorCode::RequestTooLarge,
            format!(
                "the body is larger than {} bytes",
                settings.max_request_bytes
            ),
        )
        .into());
    }
    let parsed = anet_typed_api::validate::parse_body(body)?;
    let request =
        anet_typed_api::validate::system_one_request(parsed).map_err(ErrorBody::invalid_request)?;
    let _slot = state.take_slot(connection, &session, settings.max_requests_per_session)?;
    let typed = Arc::clone(&state.typed);
    let model = typed.loaded(&request.model)?;
    let records = Arc::clone(state.tasks.records()?);
    let _turn = state
        .queues
        .turn(&typed_task(&model.name), settings.max_queue)
        .await?;
    // Questions baked into a model are not served yet (specs/0047, Scope), so a request brings
    // its own.
    let questions = request.questions.ok_or_else(|| {
        ErrorBody::invalid_request(vec![anet_typed_api::ValidationIssue::missing(
            anet_typed_api::error::body_loc(&["questions"]),
        )])
    })?;
    let engine_questions = anet_typed_api::decide::engine_questions(&questions);
    let id = request_id()?;
    let refuse_cut_state = route == DecideRoute::Compatible;
    let decided = tokio::task::spawn_blocking(move || {
        typed.decide(
            &session,
            &records,
            &model,
            TypedRequest {
                id: &id,
                state: &request.state,
                questions: &engine_questions,
                refuse_cut_state,
                caller_request_id: caller_request_id.as_deref(),
            },
        )
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the decision task failed: {error}")))?
    .map_err(|error| state.settle(connection, error))?;
    let answers = wire_answers(&decided)?;
    Ok((decided, answers))
}

/// `POST /v1/systemone` and `POST /v1/decisions` (TSV-7).
pub(super) async fn system_one(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    caller_request_id: Option<Extension<RequestId>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, TypedApiError> {
    let (decided, answers) = decide_common(
        &state,
        &connection,
        &headers,
        &body,
        DecideRoute::Compatible,
        caller_request_id.map(|Extension(RequestId(id))| id),
    )
    .await?;
    let listed: Vec<String> = decided
        .questions
        .keys()
        .zip(&decided.decisions)
        .map(|(question, decision)| format!("{}={decision}", percent_encode(question)))
        .collect();
    let header = HeaderValue::from_str(&listed.join(","))
        .map_err(|error| ServeError::Engine(format!("the decisions header is invalid: {error}")))?;
    let mut response = Json(SystemOneResponse {
        model: decided.model,
        answers,
        usage: Usage {
            input_tokens: decided.input_tokens as u64,
            output_tokens: 0,
        },
    })
    .into_response();
    response.headers_mut().insert(DECISIONS_HEADER, header);
    Ok(response)
}

/// `POST /v1/typed/decide` (TSV-7).
pub(super) async fn native_decide(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    caller_request_id: Option<Extension<RequestId>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<NativeDecideResponse>, TypedApiError> {
    let (decided, answers) = decide_common(
        &state,
        &connection,
        &headers,
        &body,
        DecideRoute::Native,
        caller_request_id.map(|Extension(RequestId(id))| id),
    )
    .await?;
    let decisions = decided
        .questions
        .keys()
        .zip(&decided.decisions)
        .map(|(question, decision)| (question.clone(), decision.to_string()))
        .collect();
    Ok(Json(NativeDecideResponse {
        model: decided.model,
        answers,
        usage: Usage {
            input_tokens: decided.input_tokens as u64,
            output_tokens: 0,
        },
        decisions,
        state_truncated: decided.state_truncated,
    }))
}

#[derive(Serialize)]
pub struct TypedModelObject {
    name: String,
    version: u64,
    digest: String,
    description: String,
    loaded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    reserved_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    peak_bytes: Option<u64>,
}

#[derive(Serialize)]
pub struct TypedModelList {
    object: &'static str,
    data: Vec<TypedModelObject>,
}

/// `GET /v1/typed/models` (TSV-4).
pub(super) async fn list(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<TypedModelList>, TypedApiError> {
    let session = state
        .authenticate(&connection, &headers)
        .map_err(|error| state.settle(&connection, error))?;
    state
        .access
        .authorize(&session, Action::ReadModels, Resource::Engine)
        .map_err(|error| state.settle(&connection, error.into()))?;
    let typed = Arc::clone(&state.typed);
    let listing = tokio::task::spawn_blocking(move || typed.list(&session))
        .await
        .map_err(|error| ServeError::Engine(format!("the listing task failed: {error}")))??;
    Ok(Json(TypedModelList {
        object: "list",
        data: listing
            .into_iter()
            .map(|model| TypedModelObject {
                name: model.name,
                version: model.version,
                digest: model.digest.to_string(),
                description: model.description,
                loaded: model.loaded,
                reserved_bytes: model.reserved_bytes,
                peak_bytes: model.peak_bytes,
            })
            .collect(),
    }))
}

#[derive(Serialize)]
pub struct LoadedObject {
    name: String,
    loaded: bool,
}

#[derive(Serialize)]
pub struct UnloadedObject {
    name: String,
    unloaded: bool,
}

/// `POST /v1/typed/models/{name}/load` (TSV-5).
pub(super) async fn load(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
) -> Result<Json<LoadedObject>, TypedApiError> {
    let session = state
        .authenticate(&connection, &headers)
        .map_err(|error| state.settle(&connection, error))?;
    let typed = Arc::clone(&state.typed);
    let model = tokio::task::spawn_blocking(move || typed.load(&session, &name))
        .await
        .map_err(|error| ServeError::Engine(format!("the load task failed: {error}")))?
        .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(LoadedObject {
        name: model.name.clone(),
        loaded: true,
    }))
}

/// `POST /v1/typed/models/{name}/unload` (TSV-5).
pub(super) async fn unload(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
) -> Result<Json<UnloadedObject>, TypedApiError> {
    let session = state
        .authenticate(&connection, &headers)
        .map_err(|error| state.settle(&connection, error))?;
    let typed = Arc::clone(&state.typed);
    let model = name.clone();
    let unloaded = tokio::task::spawn_blocking(move || typed.unload(&session, &model))
        .await
        .map_err(|error| ServeError::Engine(format!("the unload task failed: {error}")))?
        .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(UnloadedObject { name, unloaded }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TypedActionRequest {
    model: String,
    action: Option<String>,
    assignee: Option<String>,
    comment: Option<String>,
}

/// The typed routes' parsers, for the request-body fuzz target
/// (specs/0067, TMF-13): the decision body, the action body and the import
/// header.
#[cfg(fuzzing)]
pub(super) fn fuzz_body(body: &[u8], settings: &anet_trust::ServeSettings) {
    if let Ok(parsed) = anet_typed_api::validate::parse_body(body) {
        let _ = anet_typed_api::validate::system_one_request(parsed);
    }
    if let Ok(request) = super::parse_body::<TypedActionRequest>(body, settings) {
        let _ = check_typed_model_name(&request.model);
        let _ = bound_action(
            ActionRequest {
                action: request.action,
                assignee: request.assignee,
                comment: request.comment,
            },
            settings,
        );
    }
    if let Ok(header) = serde_json::from_slice::<ImportHeader>(body) {
        let _ = entry_for(&header, settings.typed_max_import_bytes);
    }
}

/// `POST /v1/typed/decisions/{id}/actions` (TSV-10).
pub(super) async fn act(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<StatusCode, TypedApiError> {
    let settings = state.settings();
    let session = state
        .authenticate(&connection, &headers)
        .map_err(|error| state.settle(&connection, error))?;
    let id = state.refuse_recorded(&session, decision_id(&id))?;
    let request: TypedActionRequest =
        state.refuse_recorded(&session, super::parse_body(&body, &settings))?;
    check_typed_model_name(&request.model).map_err(|reason| ServeError::Bound {
        field: "model",
        reason,
    })?;
    let (action, comment) = state.refuse_recorded(
        &session,
        bound_action(
            ActionRequest {
                action: request.action,
                assignee: request.assignee,
                comment: request.comment,
            },
            &settings,
        ),
    )?;
    let task = typed_task(&request.model);
    state
        .access
        .authorize(&session, Action::ActOnDecision, Resource::Task(&task))
        .map_err(|error| state.settle(&connection, error.into()))?;
    let records = Arc::clone(state.tasks.records()?);
    let input = ActionInput {
        decision: id,
        time: state.access.clock().now(),
        operator: session.principal().to_string(),
        action,
        comment,
    };
    tokio::task::spawn_blocking(move || records.record_action(input))
        .await
        .map_err(|error| ServeError::Engine(format!("the action task failed: {error}")))?
        .map_err(|error| state.settle(&connection, error.into()))?;
    Ok(StatusCode::NO_CONTENT)
}

/// The import's JSON header: the model's name, version and description, and the files that
/// follow it in the body, in order.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportHeader {
    name: String,
    version: u64,
    #[serde(default)]
    description: String,
    files: Vec<ImportFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportFile {
    name: String,
    size: u64,
}

#[derive(Serialize)]
pub struct TypedImported {
    name: String,
    version: u64,
    digest: String,
}

fn refused(reason: impl Into<String>) -> ServeError {
    ServeError::TypedImportRefused(reason.into())
}

/// The entry the import writes, from the files the client sent (TSV-3): one graph, the
/// tokenizer, the decision configuration, an optional calibration and the graph's weight files.
fn entry_for(header: &ImportHeader, total_limit: u64) -> Result<TypedModelEntry, ServeError> {
    check_typed_model_name(&header.name).map_err(refused)?;
    if header.version == 0 {
        return Err(refused("the version must be at least 1"));
    }
    let mut total: u64 = 0;
    let mut graph = None;
    let mut weights = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let (mut tokenizer, mut decision, mut calibration) = (false, false, false);
    for file in &header.files {
        let name = file.name.as_str();
        let plain = !name.is_empty()
            && name.len() <= MAX_FILE_NAME_BYTES
            && !name.starts_with('.')
            && !name.contains(['/', '\\', '\0', ':'])
            && name != TYPED_ENTRY_FILE;
        if !plain {
            return Err(refused(format!(
                "{name:?} is not a file name the import takes"
            )));
        }
        if !seen.insert(name) {
            return Err(refused(format!("{name:?} is sent twice")));
        }
        total = total
            .checked_add(file.size)
            .ok_or_else(|| refused("the files' sizes overflow"))?;
        match name {
            TOKENIZER_FILE => tokenizer = true,
            DECISION_FILE => decision = true,
            CALIBRATION_FILE => calibration = true,
            graph_name if graph_name.ends_with(".onnx") => {
                if graph.replace(graph_name.to_string()).is_some() {
                    return Err(refused("the import holds more than one .onnx graph"));
                }
            }
            weight => weights.push(weight.to_string()),
        }
    }
    if total > total_limit {
        return Err(refused(format!(
            "the files hold {total} bytes; the site allows {total_limit}"
        )));
    }
    let graph = graph.ok_or_else(|| refused("the import holds no .onnx graph"))?;
    if !tokenizer || !decision {
        return Err(refused(format!(
            "the import must hold {TOKENIZER_FILE} and {DECISION_FILE}"
        )));
    }
    weights.sort();
    let entry = TypedModelEntry {
        format_version: TYPED_FORMAT_VERSION,
        name: header.name.clone(),
        engine: TYPED_ENGINE_ONNX.to_string(),
        graph,
        weights,
        tokenizer: TOKENIZER_FILE.to_string(),
        decision: DECISION_FILE.to_string(),
        calibration: calibration.then(|| CALIBRATION_FILE.to_string()),
        description: header.description.clone(),
    };
    let bytes = serde_json::to_vec(&entry)
        .map_err(|error| refused(format!("the entry could not be written: {error}")))?;
    TypedModelEntry::parse(&bytes).map_err(|error| refused(error.to_string()))
}

/// `POST /v1/typed/import` (TSV-3): the files arrive over the connection, the service writes the
/// entry, signs the bundle with the site key and imports it. No path the caller names is read.
pub(super) async fn import(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Body,
) -> Result<Json<TypedImported>, TypedApiError> {
    let session = state
        .authenticate(&connection, &headers)
        .map_err(|error| state.settle(&connection, error))?;
    state
        .access
        .authorize(&session, Action::ImportBundle, Resource::Engine)
        .map_err(|error| state.settle(&connection, error.into()))?;
    // The version check below reads the store, so two imports beside each
    // other could both pass it; the typed route takes the one model-import
    // lock the other routes take (specs/0144, LCF-11).
    let import_hold = state.hold_model_import()?;
    let settings = state.settings();
    let (header, mut reader): (ImportHeader, _) = read_import_description(
        &headers,
        IMPORT_HEADER_BYTES,
        body,
        ServeError::TypedImportRefused,
    )
    .await?;
    let entry = entry_for(&header, settings.typed_max_import_bytes)?;
    // The store counts versions per role, and every typed model has the role `typed-decision`,
    // so a new import's version must be above every typed model's, whatever its name.
    let store = Arc::clone(&state.store);
    let session_for_listing = session.clone();
    let highest = tokio::task::spawn_blocking(move || {
        store.list(&session_for_listing).map(|bundles| {
            bundles
                .iter()
                .filter(|bundle| bundle.role.is_typed_decision())
                .map(|bundle| bundle.version)
                .max()
        })
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the listing task failed: {error}")))?
    .map_err(ServeError::from)?;
    if let Some(highest) = highest
        && header.version <= highest
    {
        return Err(refused(format!(
            "version {} is not above {highest}, the highest typed-decision version in the store; versions count across every typed model",
            header.version
        ))
        .into());
    }
    let staging = crate::service::StagingDirectory::create(&state.import_directory)?;
    let outcome = async {
        let files: Vec<(String, u64)> = header
            .files
            .iter()
            .map(|file| (file.name.clone(), file.size))
            .collect();
        let staged_entries = stage_files(&mut reader, staging.path(), &files).await?;
        let entry_path = staging.path().join(TYPED_ENTRY_FILE);
        let entry_bytes = serde_json::to_vec_pretty(&entry)
            .map_err(|error| refused(format!("the entry could not be written: {error}")))?;
        create_staged_file(&entry_path)?
            .write_all(&entry_bytes)
            .map_err(ServeError::io("write", &entry_path))?;
        let signer = state.access.site_signing_key_pair(&session)?;
        let staged_directory = staging.path().to_path_buf();
        let session_for_import = session.clone();
        let store = Arc::clone(&state.store);
        let version = header.version;
        super::import_blocking(Some(import_hold), move || {
            sign_bundle_directory_with_digests(
                &staged_directory,
                &BundleSpec {
                    role: ModelRole::typed_decision(),
                    kind: BundleKind::Base,
                    version,
                    base_bundle: None,
                    entry: TYPED_ENTRY_FILE.to_string(),
                },
                &signer,
                &staged_entries,
            )?;
            Ok::<_, ServeError>(store.import(&session_for_import, &staged_directory)?)
        })
        .await?
    }
    .await;
    let removed = staging.remove();
    let digest = outcome.map_err(|error| state.settle(&connection, error))?;
    removed?;
    Ok(Json(TypedImported {
        name: entry.name,
        version: header.version,
        digest: digest.to_string(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(files: &[(&str, u64)]) -> ImportHeader {
        ImportHeader {
            name: "largha:v1".to_string(),
            version: 1,
            description: String::new(),
            files: files
                .iter()
                .map(|(name, size)| ImportFile {
                    name: name.to_string(),
                    size: *size,
                })
                .collect(),
        }
    }

    #[test]
    fn the_entry_names_the_files_by_kind() {
        let entry = entry_for(
            &header(&[
                ("model.onnx", 10),
                ("sha256-w", 100),
                ("tokenizer.json", 5),
                ("decision.json", 1),
                ("calibration.json", 1),
            ]),
            1000,
        )
        .unwrap();
        assert_eq!(entry.graph, "model.onnx");
        assert_eq!(entry.weights, vec!["sha256-w".to_string()]);
        assert_eq!(entry.calibration.as_deref(), Some("calibration.json"));
    }

    #[test]
    fn bad_imports_are_refused() {
        let refused_for = |files: &[(&str, u64)], limit: u64| {
            entry_for(&header(files), limit).unwrap_err().to_string()
        };
        assert!(
            refused_for(&[("tokenizer.json", 1), ("decision.json", 1)], 100)
                .contains("no .onnx graph")
        );
        assert!(
            refused_for(
                &[
                    ("a.onnx", 1),
                    ("b.onnx", 1),
                    ("tokenizer.json", 1),
                    ("decision.json", 1)
                ],
                100
            )
            .contains("more than one")
        );
        assert!(
            refused_for(&[("a.onnx", 1), ("decision.json", 1)], 100).contains("tokenizer.json")
        );
        assert!(
            refused_for(
                &[("a.onnx", 60), ("tokenizer.json", 60), ("decision.json", 1)],
                100
            )
            .contains("the site allows 100")
        );
        for bad in ["../x", "a/b", ".hidden", "typed-model.json", "c:d", ""] {
            assert!(
                refused_for(
                    &[
                        ("a.onnx", 1),
                        ("tokenizer.json", 1),
                        ("decision.json", 1),
                        (bad, 1)
                    ],
                    100
                )
                .contains("not a file name"),
                "{bad:?}"
            );
        }
        assert!(refused_for(&[("a.onnx", 1), ("a.onnx", 1)], 100).contains("twice"));
    }

    #[test]
    fn question_ids_are_percent_encoded() {
        assert_eq!(percent_encode("is_urgent"), "is_urgent");
        assert_eq!(percent_encode("a=b,c d"), "a%3Db%2Cc%20d");
        assert_eq!(percent_encode("ü"), "%C3%BC");
    }
}

//! The decision loop's routes (specs/0023, VEN-2 to VEN-6, VEN-11): tasks
//! listed, loaded and unloaded, cases decided, explanations read, operator
//! actions recorded, and the site settings read and replaced, each under
//! the session's own rules.

use super::program_requests::RequestId;
use super::{ApiError, AppState, parse_body};
use crate::decisions::{ExplanationOutcome, LoadParts, LoadedTask};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_records::{DecisionId, OperatorAction};
use anet_trust::{Action, Resource, Settings, Sha256Digest};
use axum::body::Bytes;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::{Extension, Json};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Serialize)]
pub struct TaskObject {
    pub name: String,
    pub configured: bool,
    pub threshold: Option<f64>,
    pub device: Option<&'static str>,
    pub bundle: Option<BundleRef>,
    pub loaded: bool,
}

#[derive(Debug, Serialize)]
pub struct BundleRef {
    pub digest: String,
    pub version: u64,
}

#[derive(Debug, Serialize)]
pub struct TaskList {
    pub object: &'static str,
    pub data: Vec<TaskObject>,
}

/// A loaded task as `load` answers it (VEN-3).
#[derive(Debug, Serialize)]
pub struct LoadedTaskObject {
    pub name: String,
    pub loaded: bool,
    pub threshold: f64,
    pub model: BundleRef,
    pub runtime_digest: String,
    pub explanation_model: String,
}

#[derive(Debug, Serialize)]
pub struct UnloadTaskResponse {
    pub task: String,
    pub unloaded: bool,
}

#[derive(Debug, Deserialize)]
pub struct DecideRequest {
    pub case: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct DecisionObject {
    pub id: String,
    pub task: String,
    pub time: String,
    pub answer: anet_records::Answer,
    pub confidence: f64,
    pub threshold: f64,
    pub route: &'static str,
    pub model: BundleRef,
    pub runtime_digest: String,
}

#[derive(Debug, Serialize)]
pub struct ExplanationObject {
    pub id: String,
    pub outcome: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ActionRequest {
    pub action: Option<String>,
    pub assignee: Option<String>,
    pub comment: Option<String>,
}

fn bound(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

fn loaded_object(task: &LoadedTask) -> LoadedTaskObject {
    LoadedTaskObject {
        name: task.name.clone(),
        loaded: true,
        threshold: task.threshold,
        model: BundleRef {
            digest: task.model_digest.to_string(),
            version: task.model_version,
        },
        runtime_digest: task.runtime_digest.to_string(),
        explanation_model: task.explanation_model.clone(),
    }
}

pub(super) fn decision_id(text: &str) -> Result<DecisionId, ServeError> {
    text.parse::<Sha256Digest>()
        .map(DecisionId)
        .map_err(|_| bound("id", "a decision id is 64 hexadecimal characters"))
}

pub async fn list_tasks(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<TaskList>, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    state
        .access
        .authorize(&session, Action::ReadModels, Resource::Engine)
        .map_err(|error| state.settle(&connection, error.into()))?;
    let settings = state.access.settings();
    let listing = state
        .tasks
        .list(&session, &state.store, &settings)
        .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(TaskList {
        object: "list",
        data: listing
            .into_iter()
            .map(|task| TaskObject {
                name: task.name,
                configured: task.configured,
                threshold: task.threshold,
                device: task.device.map(|device| device.as_str()),
                bundle: task.bundle.map(|(digest, version)| BundleRef {
                    digest: digest.to_string(),
                    version,
                }),
                loaded: task.loaded,
            })
            .collect(),
    }))
}

pub async fn load_task(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(task): Path<String>,
    headers: HeaderMap,
) -> Result<Json<LoadedTaskObject>, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    let runtime = tokio::runtime::Handle::current();
    let state_for_task = state.clone();
    let session_for_task = session.clone();
    let loaded = tokio::task::spawn_blocking(move || {
        state_for_task.tasks.load(
            &task,
            LoadParts {
                session: &session_for_task,
                store: &state_for_task.store,
                access: &state_for_task.access,
                log: &state_for_task.log,
                budget: &state_for_task.budget,
                engine: &state_for_task.engine,
                runtime,
            },
        )
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the task load failed: {error}")))?
    .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(loaded_object(&loaded)))
}

pub async fn unload_task(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(task): Path<String>,
    headers: HeaderMap,
) -> Result<Json<UnloadTaskResponse>, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    let state_for_task = state.clone();
    let session_for_task = session.clone();
    let name = task.clone();
    let unloaded = tokio::task::spawn_blocking(move || {
        state_for_task.tasks.unload(
            &name,
            &session_for_task,
            &state_for_task.access,
            &state_for_task.log,
            &state_for_task.engine,
        )
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the task unload failed: {error}")))?
    .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(UnloadTaskResponse { task, unloaded }))
}

pub async fn decide(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(task): Path<String>,
    caller_request_id: Option<Extension<RequestId>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<DecisionObject>, ApiError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: DecideRequest = state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let case = state.refuse_recorded(
        &session,
        request.case.ok_or_else(|| bound("case", "is required")),
    )?;
    let _slot = state.take_slot(&session, settings.max_requests_per_session)?;
    let loaded = state.tasks.loaded(&task)?;
    let _turn = state
        .queues
        .turn(&format!("task:{task}"), settings.max_queue)
        .await?;
    let task_for_decision = Arc::clone(&loaded);
    let session_for_decision = session.clone();
    let caller_request_id = caller_request_id.map(|Extension(RequestId(id))| id);
    let decided = tokio::task::spawn_blocking(move || {
        task_for_decision.decide(&session_for_decision, &case, caller_request_id)
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the decision task failed: {error}")))?;
    let decided = state
        .refuse_recorded(&session, decided)
        .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(DecisionObject {
        id: decided.id.to_string(),
        task: loaded.name.clone(),
        time: decided.time.to_rfc3339(),
        answer: decided.answer,
        confidence: decided.confidence,
        threshold: loaded.threshold,
        route: if decided.to_person {
            "to_person"
        } else {
            "advice"
        },
        model: BundleRef {
            digest: loaded.model_digest.to_string(),
            version: loaded.model_version,
        },
        runtime_digest: loaded.runtime_digest.to_string(),
    }))
}

pub async fn explanation(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path((task, id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Result<Json<ExplanationObject>, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    let id = state.refuse_recorded(&session, decision_id(&id))?;
    let loaded = state.tasks.loaded(&task)?;
    // Checked here before the handle is taken, since `wait` consumes it
    // (VEN-5).
    state
        .access
        .authorize(
            &session,
            Action::ReadExplanation,
            Resource::Task(&loaded.name),
        )
        .map_err(|error| state.settle(&connection, error.into()))?;
    let _slot = state.take_slot(&session, state.settings().max_requests_per_session)?;
    let outcome = loaded
        .explanation(&session, id)
        .await
        .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(match outcome {
        ExplanationOutcome::Written(text) => ExplanationObject {
            id: id.to_string(),
            outcome: "written",
            text: Some(text),
            error: None,
        },
        ExplanationOutcome::Failed(error) => ExplanationObject {
            id: id.to_string(),
            outcome: "failed",
            text: None,
            error: Some(error),
        },
    }))
}

pub async fn act(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path((task, id)): Path<(String, String)>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<StatusCode, ApiError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let id = state.refuse_recorded(&session, decision_id(&id))?;
    let request: ActionRequest = state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let bounded = state.refuse_recorded(&session, bound_action(request, &settings))?;
    let loaded = state.tasks.loaded(&task)?;
    let session_for_action = session.clone();
    let (action, comment) = bounded;
    let recorded =
        tokio::task::spawn_blocking(move || loaded.act(&session_for_action, id, action, comment))
            .await
            .map_err(|error| ServeError::Engine(format!("the action task failed: {error}")))?;
    recorded.map_err(|error| state.settle(&connection, error))?;
    Ok(StatusCode::NO_CONTENT)
}

pub(super) fn bound_action(
    request: ActionRequest,
    settings: &anet_trust::ServeSettings,
) -> Result<(OperatorAction, Option<String>), ServeError> {
    let action = match request.action.as_deref() {
        Some("confirm") => {
            if request.assignee.is_some() {
                return Err(bound("assignee", "is only given with reassign"));
            }
            OperatorAction::Confirm
        }
        Some("dismiss") => {
            if request.assignee.is_some() {
                return Err(bound("assignee", "is only given with reassign"));
            }
            OperatorAction::Dismiss
        }
        Some("reassign") => {
            let assignee = request
                .assignee
                .filter(|assignee| !assignee.is_empty())
                .ok_or_else(|| bound("assignee", "is required for reassign"))?;
            OperatorAction::Reassign { assignee }
        }
        Some(other) => {
            return Err(bound(
                "action",
                format!("unknown action {other:?}; confirm, dismiss and reassign are allowed"),
            ));
        }
        None => return Err(bound("action", "is required")),
    };
    if let Some(comment) = &request.comment
        && comment.len() > settings.max_comment_bytes as usize
    {
        return Err(bound(
            "comment",
            format!("at most {} bytes", settings.max_comment_bytes),
        ));
    }
    Ok((action, request.comment))
}

pub async fn read_settings(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<Settings>, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    state
        .access
        .authorize(&session, Action::ChangeSettings, Resource::Engine)
        .map_err(|error| state.settle(&connection, error.into()))?;
    Ok(Json(state.access.settings()))
}

/// Replaces the site settings through the access layer, which validates
/// them and records `settings_changed` (VEN-11); a loaded task keeps the
/// settings it was loaded with.
pub async fn write_settings(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Settings>, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    let settings: Settings = parse_body(&body, &state.settings())?;
    // The vision routes change their part of the settings under the models
    // lock; read and written outside it, the settings here could put back
    // an active set, outbound set or listener set those routes had just
    // changed (specs/0144, LCF-21). A service without the vision tier has
    // no vision route to race.
    #[cfg(unix)]
    let vision = state.vision.clone();
    #[cfg(unix)]
    let _changing = match &vision {
        Some(vision) => Some(vision.models_lock.lock().await),
        None => None,
    };
    let current = state.settings();
    #[cfg(unix)]
    super::vision_models::refuse_active_set_change(&current, &settings.serve)?;
    #[cfg(unix)]
    super::vision_egress::refuse_egress_change(&current, &settings.serve)?;
    #[cfg(unix)]
    super::vision_listeners::refuse_listeners_change(&current, &settings.serve)?;
    #[cfg(unix)]
    let openvino_device_changed =
        current.vision_openvino_device != settings.serve.vision_openvino_device;
    state
        .access
        .set_settings(&session, settings)
        .map_err(|error| state.settle(&connection, error.into()))?;
    // The worker reads its OpenVINO device in the hello (specs/0037, OVN-3);
    // a service without the vision tier has no worker to restart.
    #[cfg(unix)]
    if openvino_device_changed && let Some(vision) = &vision {
        vision.restart_with_new_settings();
    }
    Ok(Json(state.access.settings()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actions_are_bounded() {
        let settings = anet_trust::ServeSettings::default();
        let request =
            |body: serde_json::Value| -> ActionRequest { serde_json::from_value(body).unwrap() };
        let (action, comment) = bound_action(
            request(serde_json::json!({ "action": "reassign", "assignee": "night shift", "comment": "see log" })),
            &settings,
        )
        .unwrap();
        assert_eq!(
            action,
            OperatorAction::Reassign {
                assignee: "night shift".to_string()
            }
        );
        assert_eq!(comment.as_deref(), Some("see log"));
        let field = |body: serde_json::Value| match bound_action(request(body), &settings) {
            Err(ServeError::Bound { field, .. }) => field,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            field(serde_json::json!({ "action": "reassign" })),
            "assignee"
        );
        assert_eq!(
            field(serde_json::json!({ "action": "confirm", "assignee": "x" })),
            "assignee"
        );
        assert_eq!(field(serde_json::json!({ "action": "ignore" })), "action");
        assert_eq!(field(serde_json::json!({})), "action");
        assert_eq!(
            field(serde_json::json!({ "action": "dismiss", "comment": "x".repeat(1025) })),
            "comment"
        );
        assert!(decision_id("zz").is_err());
        assert!(decision_id(&"a".repeat(64)).is_ok());
    }
}

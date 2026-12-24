//! The address for editors (specs/0172): `PUT` and `DELETE /v1/editor`,
//! with which a personal site's owner opens and closes it, and the few
//! routes it answers itself (FIM-40).

use super::local::LocalError;
use super::{
    ApiError, AppState, completions, count_request, generated_mark, local, models, parse_body,
};
use crate::caller_check::CallerCheck;
use crate::editor::{RefusedRequests, TurnedAway, WantedAddress};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::{ServeSettings, Session};
use axum::body::{Body, to_bytes};
use axum::extract::{ConnectInfo, DefaultBodyLimit, State};
use axum::http::header::{AUTHORIZATION, CONNECTION, HeaderName, HeaderValue};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::middleware::{Next, from_fn_with_state, map_response};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// A body that never ends would otherwise hold up the service's stop.
const BODY_DEADLINE: Duration = Duration::from_secs(10);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wanted {
    #[serde(default)]
    port: Option<u16>,
    #[serde(default)]
    new_key: bool,
}

#[derive(Serialize)]
pub(super) struct Opened {
    base_url: String,
    port: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    key: Option<String>,
}

#[derive(Serialize)]
pub(super) struct Closed {
    closed: bool,
}

fn owner_session(
    state: &AppState,
    connection: &ConnectionInfo,
    headers: &HeaderMap,
) -> Result<Session, ServeError> {
    if !connection.is_over_own_socket() {
        return Err(ServeError::EditorAddressOverNetwork);
    }
    state.authenticate(connection, headers)
}

/// Runs a change to its end even when its caller leaves, since one left
/// half way would have the store and the port disagree.
async fn to_the_end<T: Send + 'static>(
    change: impl Future<Output = Result<T, ServeError>> + Send + 'static,
) -> Result<T, ServeError> {
    tokio::spawn(change)
        .await
        .map_err(|source| ServeError::BackgroundTask {
            task: "address for editors",
            source,
        })?
}

pub(super) async fn open(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Opened>, ApiError> {
    let session = owner_session(&state, &connection, &headers)?;
    let wanted: Wanted = parse_body(&body, &state.settings())?;
    let wanted = WantedAddress {
        port: wanted.port,
        new_key: wanted.new_key,
    };
    let changing = state.clone();
    let opened = to_the_end(async move {
        let editor = Arc::clone(&changing.editor);
        editor.open(&changing, &session, wanted).await
    })
    .await
    .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(Opened {
        base_url: format!("http://127.0.0.1:{}", opened.port),
        port: opened.port,
        key: opened.key.map(|key| key.reveal().to_string()),
    }))
}

pub(super) async fn close(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<Closed>, ApiError> {
    let session = owner_session(&state, &connection, &headers)?;
    let changing = state.clone();
    let closed = to_the_end(async move {
        let editor = Arc::clone(&changing.editor);
        editor.close(&changing, &session).await
    })
    .await
    .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(Closed { closed }))
}

/// What the address itself answers. It has a router of its own, so a route
/// added to the site is not offered here until it is added here.
pub(crate) fn router(state: AppState, check: CallerCheck, refused: Arc<RefusedRequests>) -> Router {
    let door = Arc::new(Door {
        check,
        refused,
        state: state.clone(),
    });
    Router::new()
        .route(
            "/v1/completions",
            post(completions::completions).layer(map_response(generated_mark::mark_generated)),
        )
        .route(
            "/api/generate",
            post(local::answer_generate_for_editor)
                .layer(map_response(generated_mark::mark_generated)),
        )
        .route("/v1/models", get(models))
        .route("/api/tags", get(local::tags).head(local::tags))
        .route("/api/show", post(local::show))
        .fallback(no_such_route)
        .method_not_allowed_fallback(no_such_route)
        .layer(DefaultBodyLimit::disable())
        .layer(from_fn_with_state(door, admit))
        .layer(from_fn_with_state(state.clone(), count_request))
        .with_state(state)
}

/// The site's own bound, which no setting puts above
/// [`ServeSettings::MAX_REQUEST_BYTES`].
fn most_body_bytes(settings: &ServeSettings) -> usize {
    settings
        .max_request_bytes
        .min(ServeSettings::MAX_REQUEST_BYTES) as usize
}

struct Door {
    check: CallerCheck,
    refused: Arc<RefusedRequests>,
    state: AppState,
}

/// Lets in the holder of the key before anything of the request but its
/// head is read. The key is no token of the site's, so it goes no further.
async fn admit(
    State(door): State<Arc<Door>>,
    mut request: axum::extract::Request,
    next: Next,
) -> Response {
    if let Err(refusal) = door.check.check(request.headers()) {
        door.refused.note(TurnedAway::Caller(refusal));
        let mut response = in_the_shape_of(request.uri(), refusal.into());
        response
            .headers_mut()
            .insert(CONNECTION, HeaderValue::from_static("close"));
        return response;
    }
    for credential in [AUTHORIZATION, HeaderName::from_static("x-api-key")] {
        request.headers_mut().remove(credential);
    }
    let (head, body) = request.into_parts();
    let most_bytes = most_body_bytes(&door.state.settings());
    let body = match tokio::time::timeout(BODY_DEADLINE, to_bytes(body, most_bytes)).await {
        Ok(Ok(body)) => body,
        Ok(Err(_)) => return StatusCode::PAYLOAD_TOO_LARGE.into_response(),
        Err(_) => {
            return in_the_shape_of(
                &head.uri,
                ServeError::EditorBodyLate(BODY_DEADLINE.as_secs()),
            );
        }
    };
    next.run(axum::extract::Request::from_parts(head, Body::from(body)))
        .await
}

async fn no_such_route(uri: Uri) -> Response {
    in_the_shape_of(&uri, ServeError::EditorRouteUnknown)
}

/// An error as the API whose path was asked for writes it.
fn in_the_shape_of(uri: &Uri, error: ServeError) -> Response {
    if uri.path().starts_with("/api/") {
        LocalError::from(error).into_response()
    } else {
        ApiError(error).into_response()
    }
}

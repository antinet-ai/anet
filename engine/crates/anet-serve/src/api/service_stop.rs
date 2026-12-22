//! `POST /v1/service/stop` (specs/0156, CMD-11): a personal site's owner
//! stops the service that `anet` started in the background for them.

use super::types::StoppingResponse;
use super::{ApiError, AppState, SOURCE};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::access::SiteProfile;
use anet_trust::{Action, SecurityEvent, SecurityEventKind};
use axum::Json;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;

/// Only over the site's own socket or pipe: a page in the browser reaches
/// the loopback port, and another machine the network listener. An
/// enterprise site's process belongs to the operating system's service
/// manager.
pub(super) async fn stop(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<StoppingResponse>, ApiError> {
    let session = state.authorized_session(&connection, &headers, Action::ChangeSettings)?;
    let over_own_socket =
        !connection.loopback && crate::sessions::network_address(&connection).is_none();
    let personal = state.access.settings().profile == SiteProfile::Personal;
    if !over_own_socket || !personal {
        return Err(ServeError::StopNotOffered.into());
    }
    let principal = state.access.pseudonym(session.principal())?;
    state
        .log
        .record(
            SecurityEvent::new(SecurityEventKind::ServeStopRequested, SOURCE)
                .field("principal", principal),
        )
        .map_err(ServeError::from)?;
    state.process.ask_to_stop();
    Ok(Json(StoppingResponse { stopping: true }))
}

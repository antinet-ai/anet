//! The outbound connections the vision worker may open (specs/0033, VEG-1
//! and VEG-2): read by a session with `ManageVisionSystem`, changed only
//! here, recorded, and applied by restarting the worker.

use super::{ApiError, AppState, parse_body};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::{Action, SecurityEvent, SecurityEventKind, ServeSettings, VisionEgress};
use axum::Json;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const SOURCE: &str = env!("CARGO_PKG_NAME");

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionEgressSet {
    pub egress: Vec<VisionEgress>,
    pub discovery_interface: Option<String>,
}

impl VisionEgressSet {
    fn of(settings: &ServeSettings) -> Self {
        Self {
            egress: settings.vision_egress.clone(),
            discovery_interface: settings.vision_discovery_interface.clone(),
        }
    }

    fn describe(&self) -> String {
        let kinds: Vec<&str> = self.egress.iter().map(|kind| kind.name()).collect();
        format!(
            "[{}] interface {}",
            kinds.join(","),
            self.discovery_interface.as_deref().unwrap_or("none")
        )
    }
}

pub(super) async fn read_egress(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<VisionEgressSet>, ApiError> {
    state.vision()?;
    state.authorized_session(&connection, &headers, Action::ManageVisionSystem)?;
    Ok(Json(VisionEgressSet::of(&state.settings())))
}

pub(super) async fn change_egress(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<VisionEgressSet>, ApiError> {
    let vision = Arc::clone(state.vision()?);
    let session = state.authorized_session(&connection, &headers, Action::ManageVisionSystem)?;
    let requested: VisionEgressSet = parse_body(&body, &state.settings())?;
    let _changing = vision.models_lock.lock().await;
    let mut site_settings = state.access.settings();
    let before = VisionEgressSet::of(&site_settings.serve);
    site_settings.serve.vision_egress = requested.egress;
    site_settings.serve.vision_discovery_interface = requested.discovery_interface;
    let after = VisionEgressSet::of(&site_settings.serve);
    let recorded = (|| -> Result<(), ServeError> {
        state.access.set_settings(&session, site_settings)?;
        state.log.record(
            SecurityEvent::new(SecurityEventKind::VisionEgressChanged, SOURCE)
                .field("principal", state.access.pseudonym(session.principal())?)
                .field("before", before.describe())
                .field("after", after.describe()),
        )?;
        Ok(())
    })();
    recorded.map_err(|error| state.settle(&connection, error))?;
    vision.restart_with_new_settings();
    Ok(Json(after))
}

/// The outbound set changes only through `PUT /v1/vision/egress`, which
/// records it and restarts the worker (VEG-1).
pub(crate) fn refuse_egress_change(
    current: &ServeSettings,
    requested: &ServeSettings,
) -> Result<(), ServeError> {
    if current.vision_egress != requested.vision_egress
        || current.vision_discovery_interface != requested.vision_discovery_interface
    {
        return Err(ServeError::VisionEgressRefused(
            "the vision worker's outbound connections change only through PUT /v1/vision/egress"
                .to_string(),
        ));
    }
    Ok(())
}

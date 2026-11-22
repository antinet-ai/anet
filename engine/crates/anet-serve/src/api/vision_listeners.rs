//! The listeners the vision worker may open (specs/0044, GBR-1): GB28181's
//! SIP and media addresses and the discovery responder's interface, read by
//! a session with `ManageVisionSystem`, changed only here, recorded, and
//! applied by restarting the worker.

use super::{ApiError, AppState, parse_body};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::{Action, SecurityEvent, SecurityEventKind, ServeSettings, VisionGb28181Listeners};
use axum::Json;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const SOURCE: &str = env!("CARGO_PKG_NAME");

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionListenersSet {
    pub gb28181: Option<VisionGb28181Listeners>,
    pub responder_interface: Option<String>,
}

impl VisionListenersSet {
    fn of(settings: &ServeSettings) -> Self {
        Self {
            gb28181: settings.vision_gb28181,
            responder_interface: settings.vision_responder_interface.clone(),
        }
    }

    fn describe(&self) -> String {
        let gb28181 = match &self.gb28181 {
            Some(listeners) => format!(
                "sip {} media {}",
                listeners.sip_address, listeners.media_address
            ),
            None => "off".to_string(),
        };
        format!(
            "gb28181 {gb28181}, responder {}",
            self.responder_interface.as_deref().unwrap_or("off")
        )
    }
}

pub(super) async fn read_listeners(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<VisionListenersSet>, ApiError> {
    state.vision()?;
    state.authorized_session(&connection, &headers, Action::ManageVisionSystem)?;
    Ok(Json(VisionListenersSet::of(&state.settings())))
}

pub(super) async fn change_listeners(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<VisionListenersSet>, ApiError> {
    let vision = Arc::clone(state.vision()?);
    let session = state.authorized_session(&connection, &headers, Action::ManageVisionSystem)?;
    let requested: VisionListenersSet = parse_body(&body, &state.settings())?;
    let _changing = vision.models_lock.lock().await;
    let mut site_settings = state.access.settings();
    let before = VisionListenersSet::of(&site_settings.serve);
    site_settings.serve.vision_gb28181 = requested.gb28181;
    site_settings.serve.vision_responder_interface = requested.responder_interface;
    let after = VisionListenersSet::of(&site_settings.serve);
    let recorded = (|| -> Result<(), ServeError> {
        state.access.set_settings(&session, site_settings)?;
        state.log.record(
            SecurityEvent::new(SecurityEventKind::VisionListenersChanged, SOURCE)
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

/// The listeners change only through `PUT /v1/vision/listeners`, which
/// records the change and restarts the worker (GBR-1).
pub(crate) fn refuse_listeners_change(
    current: &ServeSettings,
    requested: &ServeSettings,
) -> Result<(), ServeError> {
    if current.vision_gb28181 != requested.vision_gb28181
        || current.vision_responder_interface != requested.vision_responder_interface
    {
        return Err(ServeError::VisionListenersRefused(
            "the vision worker's listeners change only through PUT /v1/vision/listeners"
                .to_string(),
        ));
    }
    Ok(())
}

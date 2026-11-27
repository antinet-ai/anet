//! The site's device key for boards (specs/0073, DGW-2): the Ed25519 half of the site signing key,
//! which a board's firmware is built with so it accepts only models this site signed.

use super::{ApiError, AppState};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use axum::Json;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use serde::Serialize;

#[derive(Serialize)]
pub(super) struct DeviceKey {
    /// The 32-byte public key, in hex.
    device_key: String,
}

/// The key is public, so any authenticated caller may read it.
pub(super) async fn device_key(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<DeviceKey>, ApiError> {
    state.authenticate(&connection, &headers)?;
    let keys = state.access.site_signing_public_keys().ok_or_else(|| {
        ServeError::Engine("the site has no signing key; `anet setup` makes one".to_string())
    })?;
    Ok(Json(DeviceKey {
        device_key: keys
            .micro_device_key()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    }))
}

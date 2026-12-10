//! Vision model bundles: the import over the connection and the site's
//! active set (specs/0032, VMT-5 and VMT-7). Both are served by the service
//! itself, so they answer whatever state the vision worker is in, and a
//! site whose active bundle broke can always see it and roll back.

use super::signed_bundle::{
    BundleChecks, BundleRead, ImportedBundle, RefusedBundle, import_signed_bundle, record_refusal,
};
use super::{ApiError, AppState, parse_body};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use crate::vision::supervisor::VisionWorker;
use anet_trust::vision::{
    VISION_CHANGE_REPORT_FILE, VISION_CONFIG_FILE, VisionBundleFiles, VisionRole,
    check_vision_bundle, check_vision_config, check_vision_manifest,
};
use anet_trust::{
    Action, CheckedManifest, SecurityEvent, SecurityEventKind, ServeSettings, Session, Sha256Digest,
};
use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

const SOURCE: &str = env!("CARGO_PKG_NAME");

#[derive(Debug, Serialize)]
pub struct VisionModels {
    pub chip: String,
    pub worker: String,
    pub active: Vec<String>,
    pub models: Vec<VisionModel>,
}

#[derive(Debug, Serialize)]
pub struct VisionModel {
    pub digest: String,
    pub role: String,
    pub algorithm_code: String,
    pub chip: String,
    pub version: u64,
    pub signer: String,
    pub active: bool,
    pub change_report: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChangeVisionModels {
    /// The active set the caller read; a change against any other is stale.
    pub current: Vec<Sha256Digest>,
    pub active: Vec<Sha256Digest>,
}

/// A vision bundle's files checked for this machine: the shape, the chip
/// and, once read, the config (VMT-2, VMT-4).
fn check_for_machine(
    checked: &CheckedManifest,
    vision: &VisionWorker,
) -> Result<VisionBundleFiles, ServeError> {
    let files = check_vision_manifest(&checked.manifest)
        .map_err(|error| ServeError::VisionBundleRefused(error.to_string()))?;
    if files.role.chip() != vision.chip() {
        return Err(ServeError::VisionBundleRefused(format!(
            "it is built for {}, and this machine's vision worker for {}",
            files.role.chip(),
            vision.chip()
        )));
    }
    Ok(files)
}

#[cfg(unix)]
fn free_bytes(directory: &Path) -> Result<u64, ServeError> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(directory.as_os_str().as_bytes()).map_err(|_| {
        ServeError::Engine(format!(
            "{} holds a NUL byte, so its free space cannot be read",
            directory.display()
        ))
    })?;
    let mut status: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(path.as_ptr(), &mut status) } != 0 {
        return Err(ServeError::io("read the free space of", directory)(
            std::io::Error::last_os_error(),
        ));
    }
    // The field types differ between C libraries, so they are widened
    // through a generic conversion that is no conversion where they are
    // already 64 bits.
    fn widen(value: impl Into<u64>) -> u64 {
        value.into()
    }
    Ok(widen(status.f_bavail).saturating_mul(widen(status.f_frsize)))
}

/// The vision route's checks on a signed bundle: the shape, the chip, the
/// free space and the config (VMT-2, VMT-4, VMT-5).
struct VisionBundle<'a> {
    vision: &'a VisionWorker,
}

impl BundleChecks for VisionBundle<'_> {
    fn check_manifest(&self, checked: &CheckedManifest) -> Result<(), ServeError> {
        check_for_machine(checked, self.vision).map(|_| ())
    }

    fn keeps(&self, name: &str) -> bool {
        name == VISION_CONFIG_FILE || name == VISION_CHANGE_REPORT_FILE
    }

    fn check_content(&self, checked: &CheckedManifest, name: &str, bytes: &[u8]) -> Option<String> {
        if name == VISION_CONFIG_FILE {
            let files = match check_for_machine(checked, self.vision) {
                Ok(files) => files,
                Err(error) => return Some(error.to_string()),
            };
            return check_vision_config(&files, bytes)
                .err()
                .map(|error| error.to_string());
        }
        if std::str::from_utf8(bytes).is_err() {
            return Some(format!("{VISION_CHANGE_REPORT_FILE} is not UTF-8 text"));
        }
        None
    }

    fn before_staging(&self, total_bytes: u64, staging: &Path) -> Result<(), ServeError> {
        let available = free_bytes(staging)?;
        if total_bytes > available {
            return Err(ServeError::VisionImportNoSpace {
                needed: total_bytes,
                available,
            });
        }
        Ok(())
    }
}

pub(super) async fn import_bundle(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Body,
) -> Result<Json<ImportedBundle>, ApiError> {
    let vision = Arc::clone(state.vision()?);
    let session = state.authorized_session(&connection, &headers, Action::ImportBundle)?;
    let Ok(_import) = vision.import_lock.try_lock() else {
        let principal = state.access.pseudonym(session.principal())?;
        record_refusal(
            &state,
            SecurityEventKind::VisionBundleImportRefused,
            &principal,
            &ServeError::VisionImportBusy,
            &RefusedBundle::default(),
        )?;
        return Err(ServeError::VisionImportBusy.into());
    };
    let settings = state.settings();
    let read = BundleRead {
        refused: ServeError::VisionBundleRefused,
        too_large: |limit| ServeError::VisionBundleTooLarge { limit },
        max_bytes: settings.vision_max_import_bytes,
        wait: Duration::from_secs(u64::from(settings.vision_request_seconds)),
        checks: &VisionBundle { vision: &vision },
        refusal_event: SecurityEventKind::VisionBundleImportRefused,
    };
    let imported =
        import_signed_bundle(&state, &connection, &session, &headers, body, read, None).await?;
    Ok(Json(imported))
}

fn vision_models(
    state: &AppState,
    vision: &VisionWorker,
    session: &Session,
) -> Result<VisionModels, ServeError> {
    let active = state.access.settings().serve.vision_models;
    let mut models = Vec::new();
    for summary in state.store.list(session)? {
        let Some(role) = VisionRole::of(&summary.role) else {
            continue;
        };
        let role = role.map_err(|error| ServeError::Engine(error.to_string()))?;
        let report = state
            .store
            .read_verified_file(summary.digest, VISION_CHANGE_REPORT_FILE)?;
        let change_report = String::from_utf8(report).map_err(|_| {
            ServeError::Engine(format!(
                "the change report of bundle {} is not UTF-8 text",
                summary.digest
            ))
        })?;
        models.push(VisionModel {
            digest: summary.digest.to_string(),
            role: summary.role.to_string(),
            algorithm_code: role.algorithm_code().to_string(),
            chip: role.chip().to_string(),
            version: summary.version,
            signer: summary.signer,
            active: active.contains(&summary.digest),
            change_report,
        });
    }
    Ok(VisionModels {
        chip: vision.chip().to_string(),
        worker: vision.state_description(),
        active: active.iter().map(ToString::to_string).collect(),
        models,
    })
}

pub(super) async fn list_models(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<VisionModels>, ApiError> {
    let vision = Arc::clone(state.vision()?);
    let session = state.authorized_session(&connection, &headers, Action::ViewVision)?;
    let state_for_task = state.clone();
    let listed =
        tokio::task::spawn_blocking(move || vision_models(&state_for_task, &vision, &session))
            .await
            .map_err(|error| ServeError::Engine(format!("the listing task failed: {error}")))?
            .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(listed))
}

/// The bundles of a new active set, verified and checked for this machine
/// before anything is saved (VMT-7).
fn check_active_set(
    state: &AppState,
    vision: &VisionWorker,
    active: &[Sha256Digest],
    settings: &ServeSettings,
) -> Result<Vec<(Sha256Digest, String, u64)>, ServeError> {
    if active.len() > ServeSettings::MAX_VISION_MODELS {
        return Err(ServeError::VisionModelsRefused(format!(
            "at most {} vision models may be active",
            ServeSettings::MAX_VISION_MODELS
        )));
    }
    let mut checked: Vec<(Sha256Digest, String, u64)> = Vec::with_capacity(active.len());
    let mut active_bytes: u64 = 0;
    for digest in active {
        let refused =
            |reason: String| ServeError::VisionModelsRefused(format!("bundle {digest}: {reason}"));
        let bundle = state
            .store
            .verified_bundle(*digest)
            .map_err(|error| refused(error.to_string()))?;
        let files = check_vision_bundle(&bundle).map_err(|error| refused(error.to_string()))?;
        if files.role.chip() != vision.chip() {
            return Err(refused(format!(
                "it is built for {}, and this machine's vision worker for {}",
                files.role.chip(),
                vision.chip()
            )));
        }
        let config = bundle
            .read_file(VISION_CONFIG_FILE)
            .map_err(|error| refused(error.to_string()))?;
        check_vision_config(&files, &config).map_err(|error| refused(error.to_string()))?;
        let role = files.role.to_model_role().to_string();
        if checked.iter().any(|(_, other, _)| *other == role) {
            return Err(refused(format!(
                "another bundle in the set has the role {role}"
            )));
        }
        active_bytes = active_bytes.saturating_add(files.handed_bytes());
        checked.push((*digest, role, bundle.version()));
    }
    if active_bytes > settings.vision_max_active_bytes {
        return Err(ServeError::VisionModelsRefused(format!(
            "the set holds {active_bytes} bytes of models, above the bound of {}",
            settings.vision_max_active_bytes
        )));
    }
    Ok(checked)
}

/// Each digest of a set with its role and version as the store lists them,
/// for the record of a change. A digest the store no longer lists (one
/// whose envelope stopped verifying fails the whole listing) is named as
/// such, since the change that replaces it must still be recorded.
fn describe_set(
    state: &AppState,
    session: &Session,
    set: &[Sha256Digest],
) -> Result<String, ServeError> {
    let summaries = match state.store.list(session) {
        Ok(summaries) => summaries,
        Err(error) => {
            return Ok(set
                .iter()
                .map(|digest| format!("{digest} (the store could not be listed: {error})"))
                .collect::<Vec<_>>()
                .join(","));
        }
    };
    Ok(set
        .iter()
        .map(
            |digest| match summaries.iter().find(|summary| summary.digest == *digest) {
                Some(summary) => format!("{digest} {} v{}", summary.role, summary.version),
                None => format!("{digest} (not in the store)"),
            },
        )
        .collect::<Vec<_>>()
        .join(","))
}

pub(super) async fn change_models(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<VisionModels>, ApiError> {
    let vision = Arc::clone(state.vision()?);
    let session = state.authorized_session(&connection, &headers, Action::ManageVisionSystem)?;
    let settings = state.settings();
    let request: ChangeVisionModels = parse_body(&body, &settings)?;
    let _changing = vision.models_lock.lock().await;
    let mut site_settings = state.access.settings();
    if request.current != site_settings.serve.vision_models {
        return Err(ServeError::VisionModelsStale.into());
    }
    let state_for_task = state.clone();
    let vision_for_task = Arc::clone(&vision);
    let session_for_task = session.clone();
    let active = request.active.clone();
    let listed = tokio::task::spawn_blocking(move || -> Result<VisionModels, ServeError> {
        let state = state_for_task;
        let before = state.access.settings().serve;
        let checked = check_active_set(&state, &vision_for_task, &active, &before)?;
        let before_described = describe_set(&state, &session_for_task, &before.vision_models)?;
        site_settings.serve.vision_models = active;
        state
            .access
            .set_settings(&session_for_task, site_settings)?;
        let after: Vec<String> = checked
            .iter()
            .map(|(digest, role, version)| format!("{digest} {role} v{version}"))
            .collect();
        state.log.record(
            SecurityEvent::new(SecurityEventKind::VisionModelsChanged, SOURCE)
                .field(
                    "principal",
                    state.access.pseudonym(session_for_task.principal())?,
                )
                .field("before", before_described)
                .field("after", after.join(",")),
        )?;
        vision_for_task.restart_with_new_settings();
        vision_models(&state, &vision_for_task, &session_for_task)
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the change task failed: {error}")))?
    .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(listed))
}

/// The active set changes only through `PUT /v1/vision/models`, which
/// verifies it, records it and restarts the worker (VMT-7).
pub(crate) fn refuse_active_set_change(
    current: &ServeSettings,
    requested: &ServeSettings,
) -> Result<(), ServeError> {
    if current.vision_models != requested.vision_models {
        return Err(ServeError::VisionModelsRefused(
            "the active vision models change only through PUT /v1/vision/models".to_string(),
        ));
    }
    Ok(())
}

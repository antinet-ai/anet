//! Vision model bundles: the import over the connection and the site's
//! active set (specs/0032, VMT-5 and VMT-7). Both are served by the service
//! itself, so they answer whatever state the vision worker is in, and a
//! site whose active bundle broke can always see it and roll back.

use super::{ApiError, AppState, parse_body};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use crate::vision::supervisor::VisionWorker;
use anet_trust::envelope::MAX_ENVELOPE_BYTES;
use anet_trust::vision::{
    VISION_CHANGE_REPORT_FILE, VISION_CONFIG_FILE, VisionBundleFiles, VisionRole,
    check_vision_bundle, check_vision_config, check_vision_manifest,
};
use anet_trust::{
    Action, CheckedManifest, ENVELOPE_FILE_NAME, SecurityEvent, SecurityEventKind, ServeSettings,
    Session, Sha256Digest,
};
use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio_stream::StreamExt;

const SOURCE: &str = env!("CARGO_PKG_NAME");
pub(crate) const ENVELOPE_BYTES_HEADER: &str = "x-anet-envelope-bytes";

#[derive(Debug, Serialize)]
pub struct ImportedBundle {
    pub digest: String,
    pub role: String,
    pub version: u64,
    pub signer: String,
    pub already_imported: bool,
}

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

/// What is known of a bundle whose import was refused, for the record.
#[derive(Default)]
struct RefusedBundle {
    signer: Option<String>,
    role: Option<String>,
    version: Option<u64>,
}

struct ImportRefusal {
    error: ServeError,
    bundle: RefusedBundle,
    /// The store records its own refusals; everything before it is
    /// recorded here.
    recorded_by_store: bool,
}

impl ImportRefusal {
    fn before_store(error: ServeError, bundle: RefusedBundle) -> Box<Self> {
        Box::new(Self {
            error,
            bundle,
            recorded_by_store: false,
        })
    }
}

impl From<ServeError> for Box<ImportRefusal> {
    fn from(error: ServeError) -> Self {
        ImportRefusal::before_store(error, RefusedBundle::default())
    }
}

fn known(checked: &CheckedManifest) -> RefusedBundle {
    RefusedBundle {
        signer: Some(checked.signer.clone()),
        role: Some(checked.manifest.role.to_string()),
        version: Some(checked.manifest.version),
    }
}

/// The request body read in exact amounts, with a bounded wait for each
/// piece so a client that stops sending cannot hold the import.
struct BodyReader {
    stream: axum::body::BodyDataStream,
    pending: Bytes,
    wait: Duration,
}

impl BodyReader {
    async fn next_piece(&mut self) -> Result<Option<Bytes>, ServeError> {
        if !self.pending.is_empty() {
            return Ok(Some(std::mem::take(&mut self.pending)));
        }
        loop {
            match tokio::time::timeout(self.wait, self.stream.next()).await {
                Err(_) => {
                    return Err(ServeError::VisionBundleRefused(format!(
                        "no part of the body arrived within {} seconds",
                        self.wait.as_secs()
                    )));
                }
                Ok(None) => return Ok(None),
                Ok(Some(Err(error))) => {
                    return Err(ServeError::VisionBundleRefused(format!(
                        "the body could not be read: {error}"
                    )));
                }
                Ok(Some(Ok(piece))) if piece.is_empty() => continue,
                Ok(Some(Ok(piece))) => return Ok(Some(piece)),
            }
        }
    }

    async fn read_exact(
        &mut self,
        count: u64,
        what: &str,
        mut sink: impl FnMut(&[u8]) -> Result<(), ServeError>,
    ) -> Result<(), ServeError> {
        let mut remaining = count;
        while remaining > 0 {
            let mut piece = self.next_piece().await?.ok_or_else(|| {
                ServeError::VisionBundleRefused(format!(
                    "the body ended {remaining} bytes before the end of {what}"
                ))
            })?;
            let take = usize::try_from(remaining)
                .unwrap_or(usize::MAX)
                .min(piece.len());
            sink(&piece[..take])?;
            self.pending = piece.split_off(take);
            remaining -= take as u64;
        }
        Ok(())
    }

    async fn expect_end(&mut self) -> Result<(), ServeError> {
        match self.next_piece().await? {
            None => Ok(()),
            Some(_) => Err(ServeError::VisionBundleRefused(
                "the body is longer than the files the manifest lists".to_string(),
            )),
        }
    }
}

fn envelope_length(headers: &HeaderMap) -> Result<u64, ServeError> {
    let length = headers
        .get(ENVELOPE_BYTES_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.parse::<u64>().ok())
        .ok_or_else(|| {
            ServeError::VisionBundleRefused(format!(
                "the {ENVELOPE_BYTES_HEADER} header must give the envelope's length in bytes"
            ))
        })?;
    if length == 0 || length > MAX_ENVELOPE_BYTES {
        return Err(ServeError::VisionBundleRefused(format!(
            "the envelope must be between 1 byte and {MAX_ENVELOPE_BYTES} bytes, not {length}"
        )));
    }
    Ok(length)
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

fn create_staged_file(path: &Path) -> Result<std::fs::File, ServeError> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    options.open(path).map_err(ServeError::io("create", path))
}

async fn import_steps(
    state: &AppState,
    vision: &VisionWorker,
    session: &Session,
    headers: &HeaderMap,
    body: Body,
    settings: &ServeSettings,
    staging: &Path,
) -> Result<ImportedBundle, Box<ImportRefusal>> {
    let envelope_bytes = envelope_length(headers)?;
    let mut reader = BodyReader {
        stream: body.into_data_stream(),
        pending: Bytes::new(),
        wait: Duration::from_secs(u64::from(settings.vision_request_seconds)),
    };
    let mut envelope = Vec::with_capacity(envelope_bytes as usize);
    reader
        .read_exact(envelope_bytes, "the envelope", |piece| {
            envelope.extend_from_slice(piece);
            Ok(())
        })
        .await?;
    let store = Arc::clone(&state.store);
    let envelope_for_check = envelope.clone();
    let checked =
        tokio::task::spawn_blocking(move || store.check_envelope_bytes(&envelope_for_check))
            .await
            .map_err(|error| ServeError::Engine(format!("the envelope check failed: {error}")))?
            .map_err(|error| ServeError::VisionBundleRefused(error.to_string()))?;
    let files = check_for_machine(&checked, vision)
        .map_err(|error| ImportRefusal::before_store(error, known(&checked)))?;
    let total = checked
        .manifest
        .files
        .iter()
        .fold(envelope_bytes, |sum, file| sum.saturating_add(file.size));
    if total > settings.vision_max_import_bytes {
        return Err(ImportRefusal::before_store(
            ServeError::VisionBundleTooLarge {
                limit: settings.vision_max_import_bytes,
            },
            known(&checked),
        ));
    }
    let imported = |already_imported| ImportedBundle {
        digest: checked.digest.to_string(),
        role: checked.manifest.role.to_string(),
        version: checked.manifest.version,
        signer: checked.signer.clone(),
        already_imported,
    };
    if state
        .store
        .contains(checked.digest)
        .map_err(|error| ImportRefusal::before_store(error.into(), known(&checked)))?
    {
        // The rest of the body is read, bounded by the signed sizes and
        // written nowhere, so the sender finishes its request and sees the
        // answer instead of a connection cut while it was still sending.
        for listed in &checked.manifest.files {
            reader
                .read_exact(listed.size, &listed.name, |_| Ok(()))
                .await
                .map_err(|error| ImportRefusal::before_store(error, known(&checked)))?;
        }
        reader
            .expect_end()
            .await
            .map_err(|error| ImportRefusal::before_store(error, known(&checked)))?;
        return Ok(imported(true));
    }
    let available = free_bytes(staging)?;
    if total > available {
        return Err(ImportRefusal::before_store(
            ServeError::VisionImportNoSpace {
                needed: total,
                available,
            },
            known(&checked),
        ));
    }

    for listed in &checked.manifest.files {
        let path = staging.join(&listed.name);
        let mut file = tokio::task::block_in_place(|| create_staged_file(&path))?;
        let mut kept = Vec::new();
        let keep = listed.name == VISION_CONFIG_FILE || listed.name == VISION_CHANGE_REPORT_FILE;
        reader
            .read_exact(listed.size, &listed.name, |piece| {
                if keep {
                    kept.extend_from_slice(piece);
                }
                tokio::task::block_in_place(|| file.write_all(piece))
                    .map_err(ServeError::io("write", &path))
            })
            .await
            .map_err(|error| ImportRefusal::before_store(error, known(&checked)))?;
        tokio::task::block_in_place(|| file.sync_all()).map_err(ServeError::io("sync", &path))?;
        let content_refused = if listed.name == VISION_CONFIG_FILE {
            check_vision_config(&files.role, &kept)
                .err()
                .map(|error| error.to_string())
        } else if listed.name == VISION_CHANGE_REPORT_FILE && std::str::from_utf8(&kept).is_err() {
            Some(format!("{VISION_CHANGE_REPORT_FILE} is not UTF-8 text"))
        } else {
            None
        };
        if let Some(reason) = content_refused {
            return Err(ImportRefusal::before_store(
                ServeError::VisionBundleRefused(reason),
                known(&checked),
            ));
        }
    }
    reader
        .expect_end()
        .await
        .map_err(|error| ImportRefusal::before_store(error, known(&checked)))?;
    let envelope_path = staging.join(ENVELOPE_FILE_NAME);
    tokio::task::block_in_place(|| {
        let mut file = create_staged_file(&envelope_path)?;
        file.write_all(&envelope)
            .and_then(|()| file.sync_all())
            .map_err(ServeError::io("write", &envelope_path))
    })?;

    let store = Arc::clone(&state.store);
    let session = session.clone();
    let source = staging.to_path_buf();
    tokio::task::spawn_blocking(move || store.import(&session, &source))
        .await
        .map_err(|error| ServeError::Engine(format!("the import task failed: {error}")))?
        .map_err(|error| {
            Box::new(ImportRefusal {
                error: error.into(),
                bundle: known(&checked),
                recorded_by_store: true,
            })
        })?;
    Ok(imported(false))
}

pub(super) async fn import_bundle(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Body,
) -> Result<Json<ImportedBundle>, ApiError> {
    let vision = Arc::clone(state.vision()?);
    let session = state.vision_session(&connection, &headers, Action::ImportBundle)?;
    let principal = state.access.pseudonym(session.principal())?;
    let record_refusal = |reason: &ServeError, bundle: &RefusedBundle| -> Result<(), ServeError> {
        let mut event = SecurityEvent::new(SecurityEventKind::VisionBundleImportRefused, SOURCE)
            .field("principal", principal.clone())
            .display_field("reason", reason);
        if let Some(signer) = &bundle.signer {
            event = event.field("signer", signer.as_str());
        }
        if let Some(role) = &bundle.role {
            event = event.field("role", role.as_str());
        }
        if let Some(version) = bundle.version {
            event = event.field("version", version);
        }
        state.log.record(event)?;
        Ok(())
    };
    let Ok(_import) = vision.import_lock.try_lock() else {
        record_refusal(&ServeError::VisionImportBusy, &RefusedBundle::default())?;
        return Err(ServeError::VisionImportBusy.into());
    };
    let settings = state.settings();
    let staging = crate::service::private_subdirectory(&state.import_directory)?;
    let outcome = import_steps(
        &state, &vision, &session, &headers, body, &settings, &staging,
    )
    .await;
    let removed = tokio::task::block_in_place(|| std::fs::remove_dir_all(&staging))
        .map_err(ServeError::io("remove", &staging));
    match outcome {
        Ok(imported) => {
            removed?;
            Ok(Json(imported))
        }
        Err(refusal) => {
            if !refusal.recorded_by_store {
                record_refusal(&refusal.error, &refusal.bundle)?;
            }
            if let Err(error) = removed {
                tracing::error!(%error, "the refused import's staging directory could not be removed");
            }
            Err(state.settle(&connection, refusal.error).into())
        }
    }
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
    let session = state.vision_session(&connection, &headers, Action::ViewVision)?;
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
        check_vision_config(&files.role, &config).map_err(|error| refused(error.to_string()))?;
        let role = files.role.to_model_role().to_string();
        if checked.iter().any(|(_, other, _)| *other == role) {
            return Err(refused(format!(
                "another bundle in the set has the role {role}"
            )));
        }
        active_bytes = active_bytes
            .saturating_add(files.model_bytes)
            .saturating_add(files.config_bytes);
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
    let session = state.vision_session(&connection, &headers, Action::ManageVisionSystem)?;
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

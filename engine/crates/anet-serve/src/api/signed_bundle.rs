//! A signed bundle read from a request body: the envelope, then each file
//! its manifest lists, in order (specs/0032 VMT-5, specs/0086 PSM-1). The
//! vision route and the general bundle route share it and pass what
//! differs between them as a `BundleChecks`.

use super::AppState;
use super::body::{BodyReader, create_staged_file};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::envelope::MAX_ENVELOPE_BYTES;
use anet_trust::{CheckedManifest, ENVELOPE_FILE_NAME, SecurityEvent, SecurityEventKind, Session};
use axum::body::{Body, Bytes};
use axum::http::HeaderMap;
use serde::Serialize;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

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

/// What is known of a bundle whose import was refused, for the record.
#[derive(Default)]
pub(super) struct RefusedBundle {
    signer: Option<String>,
    role: Option<String>,
    version: Option<u64>,
}

struct ImportRefusal {
    error: ServeError,
    bundle: RefusedBundle,
    /// The store records its own refusals; everything before it is
    /// recorded by the route.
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

/// Runs blocking file work from the import. `block_in_place` panics on a
/// current-thread runtime, which a product that embeds the service may
/// run, so there the work runs directly, as the other imports do.
fn run_blocking<T>(work: impl FnOnce() -> T) -> T {
    match tokio::runtime::Handle::current().runtime_flavor() {
        tokio::runtime::RuntimeFlavor::MultiThread => tokio::task::block_in_place(work),
        _ => work(),
    }
}

/// The checks that differ between the routes that take signed bundles.
pub(super) trait BundleChecks: Sync {
    /// Checks the verified manifest before any file byte is read.
    fn check_manifest(&self, checked: &CheckedManifest) -> Result<(), ServeError>;
    /// Whether a file's bytes are kept in memory for `check_content`.
    fn keeps(&self, _name: &str) -> bool {
        false
    }
    /// The reason a kept file's content is refused, if it is.
    fn check_content(
        &self,
        _checked: &CheckedManifest,
        _name: &str,
        _bytes: &[u8],
    ) -> Option<String> {
        None
    }
    /// Runs once the bundle is known to be new, before anything is staged.
    fn before_staging(&self, _total_bytes: u64, _staging: &Path) -> Result<(), ServeError> {
        Ok(())
    }
}

/// How one route reads a signed bundle.
pub(super) struct BundleRead<'a> {
    /// The error a refused bundle is answered with.
    pub refused: fn(String) -> ServeError,
    /// The error a bundle over `max_bytes` is answered with.
    pub too_large: fn(u64) -> ServeError,
    pub max_bytes: u64,
    pub wait: Duration,
    pub checks: &'a dyn BundleChecks,
    /// The security event a refusal before the store is recorded as.
    pub refusal_event: SecurityEventKind,
}

fn envelope_length(
    headers: &HeaderMap,
    refused: fn(String) -> ServeError,
) -> Result<u64, ServeError> {
    let length = headers
        .get(ENVELOPE_BYTES_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.parse::<u64>().ok())
        .ok_or_else(|| {
            refused(format!(
                "the {ENVELOPE_BYTES_HEADER} header must give the envelope's length in bytes"
            ))
        })?;
    if length == 0 || length > MAX_ENVELOPE_BYTES {
        return Err(refused(format!(
            "the envelope must be between 1 byte and {MAX_ENVELOPE_BYTES} bytes, not {length}"
        )));
    }
    Ok(length)
}

async fn read_and_import(
    state: &AppState,
    session: &Session,
    headers: &HeaderMap,
    body: Body,
    staging: &Path,
    read: &BundleRead<'_>,
    import_hold: Option<super::ModelImportHold>,
) -> Result<ImportedBundle, Box<ImportRefusal>> {
    let checks = read.checks;
    let envelope_bytes = envelope_length(headers, read.refused)?;
    let mut reader = BodyReader {
        refuse: read.refused,
        stream: body.into_data_stream(),
        pending: Bytes::new(),
        wait: read.wait,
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
            .map_err(|error| (read.refused)(error.to_string()))?;
    let refuse = |error: ServeError| ImportRefusal::before_store(error, known(&checked));
    checks.check_manifest(&checked).map_err(refuse)?;
    let total = checked
        .manifest
        .files
        .iter()
        .fold(envelope_bytes, |sum, file| sum.saturating_add(file.size));
    if total > read.max_bytes {
        return Err(refuse((read.too_large)(read.max_bytes)));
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
        .map_err(|error| refuse(error.into()))?
    {
        // The rest of the body is read, bounded by the signed sizes and
        // written nowhere, so the sender finishes its request and sees the
        // answer instead of a connection cut while it was still sending.
        for listed in &checked.manifest.files {
            reader
                .read_exact(listed.size, &listed.name, |_| Ok(()))
                .await
                .map_err(refuse)?;
        }
        reader.expect_end().await.map_err(refuse)?;
        return Ok(imported(true));
    }
    checks.before_staging(total, staging).map_err(refuse)?;

    for listed in &checked.manifest.files {
        let path = staging.join(&listed.name);
        let mut file = run_blocking(|| create_staged_file(&path))?;
        let mut kept = Vec::new();
        let keep = checks.keeps(&listed.name);
        reader
            .read_exact(listed.size, &listed.name, |piece| {
                if keep {
                    kept.extend_from_slice(piece);
                }
                run_blocking(|| file.write_all(piece)).map_err(ServeError::io("write", &path))
            })
            .await
            .map_err(refuse)?;
        run_blocking(|| file.sync_all()).map_err(ServeError::io("sync", &path))?;
        let content_refused = if keep {
            checks.check_content(&checked, &listed.name, &kept)
        } else if listed.name.ends_with(".onnx") {
            // An ONNX file may name data outside itself, which a runtime
            // would read from wherever it runs; none is stored (specs/0037,
            // OVN-5).
            let bytes =
                run_blocking(|| std::fs::read(&path)).map_err(ServeError::io("read", &path))?;
            anet_onnx::inspect(&bytes)
                .err()
                .map(|error| format!("{}: {error}", listed.name))
        } else {
            None
        };
        if let Some(reason) = content_refused {
            return Err(refuse((read.refused)(reason)));
        }
    }
    reader.expect_end().await.map_err(refuse)?;
    let envelope_path = staging.join(ENVELOPE_FILE_NAME);
    run_blocking(|| {
        let mut file = create_staged_file(&envelope_path)?;
        file.write_all(&envelope)
            .and_then(|()| file.sync_all())
            .map_err(ServeError::io("write", &envelope_path))
    })?;

    let store = Arc::clone(&state.store);
    let session = session.clone();
    let source = staging.to_path_buf();
    super::import_blocking(import_hold, move || store.import(&session, &source))
        .await?
        .map_err(|error| {
            Box::new(ImportRefusal {
                error: error.into(),
                bundle: known(&checked),
                recorded_by_store: true,
            })
        })?;
    Ok(imported(false))
}

/// Records a refused import with the caller's pseudonym and what is known
/// of the bundle.
pub(super) fn record_refusal(
    state: &AppState,
    kind: SecurityEventKind,
    principal: &str,
    reason: &ServeError,
    bundle: &RefusedBundle,
) -> Result<(), ServeError> {
    let mut event = SecurityEvent::new(kind, SOURCE)
        .field("principal", principal)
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
}

/// Reads a signed bundle from the body into a private staging directory
/// and imports it, removing the staging directory whatever the outcome
/// and recording every refusal the store did not record itself. The
/// caller holds the route's import lock and has authorised the session;
/// `import_hold`, the model-import lock, is held until the store's import
/// ends (specs/0144, LCF-11).
pub(super) async fn import_signed_bundle(
    state: &AppState,
    connection: &ConnectionInfo,
    session: &Session,
    headers: &HeaderMap,
    body: Body,
    read: BundleRead<'_>,
    import_hold: Option<super::ModelImportHold>,
) -> Result<ImportedBundle, ServeError> {
    let principal = state.access.pseudonym(session.principal())?;
    let staging = crate::service::StagingDirectory::create(&state.import_directory)?;
    let outcome = read_and_import(
        state,
        session,
        headers,
        body,
        staging.path(),
        &read,
        import_hold,
    )
    .await;
    let removed = run_blocking(|| staging.remove());
    match outcome {
        Ok(imported) => {
            removed?;
            Ok(imported)
        }
        Err(refusal) => {
            if !refusal.recorded_by_store {
                record_refusal(
                    state,
                    read.refusal_event,
                    &principal,
                    &refusal.error,
                    &refusal.bundle,
                )?;
            }
            if let Err(error) = removed {
                tracing::error!(%error, "the refused import's staging directory could not be removed");
            }
            Err(state.settle(connection, refusal.error))
        }
    }
}

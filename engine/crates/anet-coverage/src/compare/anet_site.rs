//! anet as the comparison measures it: the service itself, on a signed
//! model, with access control and the security log on (specs/0064,
//! Design). The model is the file `TEST_MODEL` names, and for a rerank
//! run a reranker is signed and imported beside it (specs/0149, RRK-12).

use super::CompareError;
use anet_serve::{ServeConfig, Service, TaskRegistry};
use anet_test_support::SignedModelSite;
use anet_trust::{ModelRole, ServePriority};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

/// Room for the largest model of the comparison and its contexts.
const MEMORY_BYTES: u64 = 12 << 30;
const WAITING_REQUESTS: u32 = 32;

pub struct AnetSiteOptions {
    pub socket_file: PathBuf,
    pub ready_marker: PathBuf,
    pub threads: NonZeroU32,
    pub requests_at_once: u32,
    pub context_tokens_per_request: u32,
    /// The scheduling class the service computes in (specs/0065, PRI-6).
    pub compute_priority: ServePriority,
    /// The prefix store's limit; `None` keeps the site default of
    /// specs/0077 EFM-10, and 0 keeps no store (specs/0128, PSA-9).
    pub prefix_store_megabytes: Option<u32>,
    /// A reranker's GGUF file, imported as `RERANKER_NAME`.
    pub reranker: Option<PathBuf>,
    /// A drafter's GGUF file. The test model is imported with it a second
    /// time, as `DRAFTED_MODEL_NAME` (specs/0174, DRM-30).
    pub drafter: Option<PathBuf>,
    /// The most tokens drafted ahead; `None` keeps the site default, and 0
    /// drafts nothing.
    pub draft_tokens: Option<u32>,
}

/// The name a rerank run's requests give the reranker.
pub const RERANKER_NAME: &str = "reranker";

/// The name of the test model with its drafter.
pub const DRAFTED_MODEL_NAME: &str = "drafted";

/// The site's own test model is version 1 of its role, and the store takes
/// a version of a role from one signer only once.
const FURTHER_MODEL_VERSION: u64 = 2;

/// Signs `model` with the site's vendor keys, beside `drafter` where there
/// is one, and imports it as `name` as an engineer, before the service opens
/// the store.
fn import_further(
    site: &SignedModelSite,
    name: &str,
    role: ModelRole,
    model: &Path,
    drafter: Option<&Path>,
) -> Result<(), CompareError> {
    use anet_trust::sign::{BundleSpec, sign_bundle_directory};
    let failed = |error: String| CompareError::AnetSite(format!("the import of {name}: {error}"));
    let source = site.workspace.path().join(format!("{name}-source"));
    anet_test_support::private_directory(&source);
    let entry = format!("{name}.gguf");
    let link = |from: &Path, to: &str| {
        std::fs::hard_link(from, source.join(to)).map_err(|error| failed(error.to_string()))
    };
    link(model, &entry)?;
    if let Some(drafter) = drafter {
        link(drafter, anet_trust::DRAFTER_FILE_NAME)?;
    }
    sign_bundle_directory(
        &source,
        &BundleSpec {
            role,
            kind: anet_trust::BundleKind::Base,
            version: FURTHER_MODEL_VERSION,
            base_bundle: None,
            entry,
        },
        &site.vendor_keys,
    )
    .map_err(|error| failed(error.to_string()))?;
    let opened = site.open();
    let engineer = opened
        .access
        .login_person(
            "engineer",
            &anet_trust::Password::new(anet_test_support::PERSON_PASSWORD),
        )
        .map_err(|error| failed(error.to_string()))?;
    opened
        .store
        .import(&engineer, &source)
        .map_err(|error| failed(error.to_string()))?;
    Ok(())
}

pub fn serve(options: &AnetSiteOptions) -> Result<(), CompareError> {
    let requests_at_once = options.requests_at_once;
    // anet's sequences share one context, so each request's share of it
    // is the whole divided by the sequences.
    let context_tokens = options.context_tokens_per_request * requests_at_once;
    let mut settings_error = None;
    let site = SignedModelSite::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.sequences_per_model = requests_at_once;
        settings.serve.context_tokens = context_tokens;
        settings.serve.max_queue = WAITING_REQUESTS;
        settings.serve.compute_priority = options.compute_priority;
        if let Some(megabytes) = options.prefix_store_megabytes {
            settings.serve.prefix_store_megabytes = Some(megabytes);
        }
        if let Some(tokens) = options.draft_tokens {
            settings.serve.draft_tokens = tokens;
        }
        if let Err(error) = fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
        {
            settings_error = Some(error.to_string());
        }
    });
    if let Some(error) = settings_error {
        return Err(CompareError::AnetSite(error));
    }
    if let Some(reranker) = &options.reranker {
        import_further(&site, RERANKER_NAME, ModelRole::reranking(), reranker, None)?;
    }
    if let Some(drafter) = &options.drafter {
        import_further(
            &site,
            DRAFTED_MODEL_NAME,
            ModelRole::explanation(),
            &site.model_path,
            Some(drafter),
        )?;
    }
    let config = ServeConfig {
        listener_path: site.socket_path.clone(),
        store_root: site.store_root.clone(),
        access_directory: site.access_directory.clone(),
        security_log_directory: site.log_directory.clone(),
        records_directory: None,
        site_key: SignedModelSite::site_key(),
        vendor_anchors: vec![site.vendor_anchor()],
        memory_bytes: MEMORY_BYTES,
        threads: options.threads,
        tasks: TaskRegistry::new(),
        worker: None,
        measuring: None,
        network: None,
        local_api: None,
        console: None,
        typed_runner: None,
        npu_card: None,
        lm_worker: None,
        npu_lm_worker: None,
        socket_group: None,
        board_port: None,
        release: None,
    };
    std::fs::write(
        &options.socket_file,
        site.socket_path.to_string_lossy().as_bytes(),
    )
    .map_err(CompareError::EngineLog)?;
    // The clock for the start-up figure starts here: what came before
    // (signing and importing the model) is done once per site, not at
    // every start of the service.
    std::fs::write(&options.ready_marker, b"").map_err(CompareError::EngineLog)?;
    let service =
        Service::open(config).map_err(|error| CompareError::AnetSite(error.to_string()))?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(CompareError::EngineStart)?;
    runtime
        .block_on(service.run(stop_signal()))
        .map_err(|error| CompareError::AnetSite(error.to_string()))?;
    drop(site);
    Ok(())
}

#[cfg(unix)]
async fn stop_signal() {
    use tokio::signal::unix::{SignalKind, signal};
    let (Ok(mut terminate), Ok(mut interrupt)) = (
        signal(SignalKind::terminate()),
        signal(SignalKind::interrupt()),
    ) else {
        return;
    };
    tokio::select! {
        _ = terminate.recv() => {}
        _ = interrupt.recv() => {}
    }
}

#[cfg(not(unix))]
async fn stop_signal() {
    // Ending on an error here is the same as a signal: the service stops.
    let _ = tokio::signal::ctrl_c().await;
}

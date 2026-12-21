//! anet as the comparison measures it: the service itself, on a signed
//! model, with access control and the security log on (specs/0064,
//! Design). The model is the file `TEST_MODEL` names, and for a rerank
//! run a reranker is signed and imported beside it (specs/0149, RRK-12).

use super::CompareError;
use anet_serve::{ServeConfig, Service, TaskRegistry};
use anet_test_support::SignedModelSite;
use anet_trust::ServePriority;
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
}

/// The name a rerank run's requests give the reranker.
pub const RERANKER_NAME: &str = "reranker";

/// Signs the reranker with the site's vendor keys and imports it as an
/// engineer, before the service opens the store.
fn import_reranker(site: &SignedModelSite, reranker: &Path) -> Result<(), CompareError> {
    use anet_trust::sign::{BundleSpec, sign_bundle_directory};
    let failed = |error: String| CompareError::AnetSite(format!("the reranker's import: {error}"));
    let source = site.workspace.path().join("reranker-source");
    anet_test_support::private_directory(&source);
    let entry = format!("{RERANKER_NAME}.gguf");
    std::fs::hard_link(reranker, source.join(&entry)).map_err(|error| failed(error.to_string()))?;
    sign_bundle_directory(
        &source,
        &BundleSpec {
            role: anet_trust::ModelRole::reranking(),
            kind: anet_trust::BundleKind::Base,
            version: 1,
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
        import_reranker(&site, reranker)?;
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

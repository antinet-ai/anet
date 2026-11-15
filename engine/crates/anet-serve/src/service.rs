//! The service process (specs/0015): opens the log, the access store and
//! the model store exactly as the vendor's product would, adds the site
//! anchor, hosts the engine the site chose under one budget, listens on the
//! local socket or pipe, and unloads idle models on the keep-alive timer.

use crate::api::{AppState, router};
use crate::config::ServeConfig;
use crate::decisions::Tasks;
use crate::engine::{Engine, InProcessEngine, UnloadReason};
use crate::errors::ServeError;
use crate::listener::{PeerListener, TlsListener};
use crate::peer::ConnectionInfo;
use crate::scheduler::ModelQueues;
use crate::sessions::ConnectionSessions;
use crate::worker::WorkerEngine;
use anet_explain::EngineBudget;
use anet_records::DecisionRecords;
use anet_trust::{
    AccessConfig, AccessControl, BundleKind, ModelRole, ModelStore, RolePatterns, SecurityEvent,
    SecurityEventKind, SecurityLog, SecurityLogConfig, Sha256Digest, TrustAnchor, TrustAnchors,
};
use aws_lc_rs::rand::SecureRandom;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

const SOURCE: &str = env!("CARGO_PKG_NAME");
const IMPORTS_DIRECTORY: &str = "imports";
const KEEP_ALIVE_TICK: Duration = Duration::from_secs(1);

pub struct Service {
    state: AppState,
    closed_rx: mpsc::UnboundedReceiver<u64>,
    listener_path: PathBuf,
    memory_bytes: u64,
    network: Option<(
        std::net::SocketAddr,
        tokio_rustls::TlsAcceptor,
        Sha256Digest,
    )>,
}

/// What `Service::open_with` hands to the engine's constructor.
pub struct EngineParts {
    pub store: Arc<ModelStore>,
    pub access: Arc<AccessControl>,
    pub log: Arc<SecurityLog>,
    pub budget: Arc<EngineBudget>,
}

impl Service {
    pub fn open(mut config: ServeConfig) -> Result<Self, ServeError> {
        match config.worker.take() {
            None => Self::open_with(config, |parts| {
                let engine: Arc<dyn Engine> = Arc::new(InProcessEngine::new(
                    parts.store,
                    parts.access,
                    parts.log,
                    parts.budget,
                ));
                Ok(engine)
            }),
            Some(worker) => Self::open_with(config, |parts| {
                let engine: Arc<dyn Engine> = Arc::new(WorkerEngine::with_worker(
                    parts.store,
                    parts.access,
                    parts.log,
                    parts.budget,
                    worker,
                )?);
                Ok(engine)
            }),
        }
    }

    /// `open` with another engine behind the same trust layer (SRV-20),
    /// which is how the tests run without a model.
    pub fn open_with(
        config: ServeConfig,
        make_engine: impl FnOnce(EngineParts) -> Result<Arc<dyn Engine>, ServeError>,
    ) -> Result<Self, ServeError> {
        let log = SecurityLog::open(SecurityLogConfig::new(&config.security_log_directory))?;
        let access = AccessControl::open(AccessConfig::new(
            &config.access_directory,
            config.site_key.clone(),
            Arc::clone(&log),
        ))?;
        let mut anchors = config.vendor_anchors;
        if let Some(site_keys) = access.site_signing_public_keys() {
            anchors.push(TrustAnchor::new(
                "site",
                site_keys,
                [BundleKind::Base],
                RolePatterns::exactly([
                    ModelRole::explanation(),
                    ModelRole::embedding(),
                    ModelRole::typed_decision(),
                ])?,
            )?);
        }
        let store = Arc::new(ModelStore::new(
            &config.store_root,
            TrustAnchors::new(anchors)?,
            Arc::clone(&log),
            Arc::clone(&access),
        )?);
        let budget = EngineBudget::new(config.memory_bytes, config.threads)
            .map_err(|error| ServeError::Engine(error.to_string()))?;
        let engine = make_engine(EngineParts {
            store: Arc::clone(&store),
            access: Arc::clone(&access),
            log: Arc::clone(&log),
            budget: Arc::clone(&budget),
        })?;
        let (sessions, closed_rx) = ConnectionSessions::new(Arc::clone(&access), Arc::clone(&log));
        let import_directory = config.store_root.join(IMPORTS_DIRECTORY);
        let records = match &config.records_directory {
            Some(directory) => Some(Arc::new(DecisionRecords::open(
                directory,
                config.site_key.clone(),
                access.settings().serve.records_retention_days,
                Arc::clone(&access),
            )?)),
            None => None,
        };
        #[cfg(unix)]
        let vision = open_vision(config.vision, &store, &log, &access, records.clone())?;
        #[cfg(not(unix))]
        open_vision(config.vision, &store, &log, &access)?;
        let tasks = Arc::new(Tasks::new(config.tasks, records));
        // The network listener's identity is checked before anything listens
        // (specs/0035, NET-2).
        let network = match config.network {
            Some(network) => {
                let acceptor =
                    crate::listener::tls_acceptor(&network.certificate_chain, &network.key)
                        .map_err(ServeError::NetworkConfig)?;
                let leaf = leaf_certificate_digest(&network.certificate_chain)
                    .map_err(ServeError::NetworkConfig)?;
                Some((network.address, acceptor, leaf))
            }
            None => None,
        };
        let typed_runner = match config.typed_runner {
            Some(executable) => {
                let digest = crate::typed::runner::executable_digest(&executable)?;
                Some((executable, digest))
            }
            None => None,
        };
        let typed = Arc::new(crate::typed::TypedModels::new(
            typed_runner,
            Arc::clone(&store),
            Arc::clone(&access),
            Arc::clone(&log),
            Arc::clone(&budget),
        ));
        let state = AppState::new(
            engine,
            Arc::new(ModelQueues::default()),
            sessions,
            access,
            log,
            store,
            budget,
            import_directory,
            tasks,
        );
        let state = state.with_typed(typed);
        #[cfg(unix)]
        let state = state.with_vision(vision);
        let state = state.with_console(config.console);
        Ok(Self {
            state,
            closed_rx,
            listener_path: config.listener_path,
            memory_bytes: config.memory_bytes,
            network,
        })
    }

    pub fn state(&self) -> &AppState {
        &self.state
    }

    /// Listens until `shutdown` resolves, then unloads every model.
    pub async fn run(
        self,
        shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> Result<(), ServeError> {
        let Self {
            state,
            closed_rx,
            listener_path,
            memory_bytes,
            network,
        } = self;
        let listener = bind(&listener_path, &state)?;
        let settings = state.access.settings().serve;
        state.log.record(
            SecurityEvent::new(SecurityEventKind::ServeStarted, SOURCE)
                .display_field("listener", listener_path.display())
                .display_field("device", format_args!("{:?}", settings.device))
                .field("memory_bytes", memory_bytes)
                .field("threads", u64::from(state.budget.threads().get())),
        )?;
        let (stop_closer, closer_stop) = tokio::sync::oneshot::channel();
        let closer = tokio::spawn(Arc::clone(&state.sessions).run_closer(closed_rx, closer_stop));
        #[cfg(unix)]
        if let Some(vision) = &state.vision {
            vision.start()?;
        }
        let keep_alive = tokio::spawn(keep_alive_loop(state.clone()));
        let app = router(state.clone());
        // Both listeners stop on the same signal.
        let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
        let stopping = tokio::spawn(async move {
            shutdown.await;
            let _ = stop_tx.send(true);
        });
        let stopped_on = |mut receiver: tokio::sync::watch::Receiver<bool>| async move {
            let _ = receiver.wait_for(|stop| *stop).await;
        };
        let network_served = match network {
            Some((address, acceptor, certificate)) => {
                let tcp = tokio::net::TcpListener::bind(address)
                    .await
                    .map_err(ServeError::Listener)?;
                let tls = TlsListener::new(
                    tcp,
                    acceptor,
                    settings.max_network_connections as usize,
                    Arc::clone(&state.log),
                    Arc::clone(&state.sessions),
                )
                .map_err(ServeError::Listener)?;
                state.log.record(
                    SecurityEvent::new(SecurityEventKind::NetworkListenerStarted, SOURCE)
                        .display_field("address", tls.address())
                        .field("certificate", certificate),
                )?;
                let network_app = app.clone();
                Some(tokio::spawn(
                    axum::serve(
                        tls,
                        network_app.into_make_service_with_connect_info::<ConnectionInfo>(),
                    )
                    .with_graceful_shutdown(stopped_on(stop_rx.clone()))
                    .into_future(),
                ))
            }
            None => None,
        };
        let served = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<ConnectionInfo>(),
        )
        .with_graceful_shutdown(stopped_on(stop_rx))
        .await;
        stopping.abort();
        let network_result = match network_served {
            Some(task) => task
                .await
                .map_err(|source| ServeError::BackgroundTask {
                    task: "network listener",
                    source,
                })
                .and_then(|served| served.map_err(ServeError::Listener)),
            None => Ok(()),
        };
        keep_alive.abort();
        let keep_alive_result = wait_for_aborted("keep-alive", keep_alive).await;
        let vision_result = stop_vision(&state).await;
        // The tasks go first: a pipeline finishes its queued explanations on
        // the engine before the engine's models are unloaded (EXP-2).
        state.tasks.stop();
        state.typed.stop();
        let stop_result = stop_models(&state);
        let _ = stop_closer.send(());
        let closer_result = closer.await.map_err(|source| ServeError::BackgroundTask {
            task: "session closer",
            source,
        });
        remove_listener(&listener_path);
        let stopped = state
            .log
            .record(SecurityEvent::new(SecurityEventKind::ServeStopped, SOURCE))
            .map_err(ServeError::from);
        served.map_err(ServeError::Listener)?;
        network_result?;
        keep_alive_result?;
        vision_result?;
        stop_result?;
        closer_result?;
        stopped?;
        Ok(())
    }
}

/// The SHA-256 of the first certificate of a PEM chain, as recorded when the
/// listener opens (NET-5).
fn leaf_certificate_digest(chain: &[u8]) -> Result<Sha256Digest, String> {
    use tokio_rustls::rustls::pki_types::CertificateDer;
    use tokio_rustls::rustls::pki_types::pem::PemObject;
    let leaf = CertificateDer::pem_slice_iter(chain)
        .next()
        .ok_or("the certificate file holds no certificate")?
        .map_err(|error| format!("the certificate chain is not PEM: {error}"))?;
    Ok(Sha256Digest::of_bytes(&leaf))
}

#[cfg(unix)]
fn open_vision(
    config: Option<crate::vision::VisionConfig>,
    store: &Arc<ModelStore>,
    log: &Arc<SecurityLog>,
    access: &Arc<AccessControl>,
    records: Option<Arc<DecisionRecords>>,
) -> Result<Option<Arc<crate::vision::VisionWorker>>, ServeError> {
    config
        .map(|config| {
            crate::vision::VisionWorker::new(
                config,
                Arc::clone(store),
                Arc::clone(log),
                Arc::clone(access),
                records.clone(),
            )
            .map(Arc::new)
        })
        .transpose()
}

#[cfg(not(unix))]
fn open_vision(
    config: Option<crate::vision::VisionConfig>,
    _store: &Arc<ModelStore>,
    _log: &Arc<SecurityLog>,
    _access: &Arc<AccessControl>,
) -> Result<(), ServeError> {
    match config {
        Some(config) => config.check(),
        None => Ok(()),
    }
}

#[cfg(unix)]
async fn stop_vision(state: &AppState) -> Result<(), ServeError> {
    let Some(vision) = state.vision.clone() else {
        return Ok(());
    };
    tokio::task::spawn_blocking(move || vision.stop())
        .await
        .map_err(|source| ServeError::BackgroundTask {
            task: "vision worker stop",
            source,
        })
}

#[cfg(not(unix))]
async fn stop_vision(_state: &AppState) -> Result<(), ServeError> {
    Ok(())
}

/// Waits until an aborted task has really stopped, since an abort only
/// takes effect at the task's next await; a cancellation is the expected
/// outcome and a panic is an error.
async fn wait_for_aborted(
    task: &'static str,
    handle: tokio::task::JoinHandle<()>,
) -> Result<(), ServeError> {
    match handle.await {
        Ok(()) => Ok(()),
        Err(source) if source.is_cancelled() => Ok(()),
        Err(source) => Err(ServeError::BackgroundTask { task, source }),
    }
}

fn stop_models(state: &AppState) -> Result<(), ServeError> {
    for model in state.engine.loaded() {
        state
            .engine
            .unload(None, &model.name, UnloadReason::Stopped)?;
    }
    Ok(())
}

async fn keep_alive_loop(state: AppState) {
    let mut ticks = tokio::time::interval(KEEP_ALIVE_TICK);
    loop {
        ticks.tick().await;
        let keep_alive = state.access.settings().serve.keep_alive_seconds;
        if let Err(error) = state.engine.unload_idle(keep_alive) {
            tracing::error!(%error, "could not unload an idle model");
        }
    }
}

#[cfg(unix)]
fn bind(path: &Path, state: &AppState) -> Result<PeerListener, ServeError> {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    let directory = path.parent().ok_or_else(|| {
        ServeError::Listener(std::io::Error::other("the socket path has no parent"))
    })?;
    anet_trust::store::open_private_directory(directory)?;
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_socket() => {
            std::fs::remove_file(path).map_err(ServeError::io("remove", path))?;
        }
        Ok(_) => {
            return Err(ServeError::Listener(std::io::Error::other(format!(
                "{} exists and is not a socket",
                path.display()
            ))));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => return Err(ServeError::io("inspect", path)(source)),
    }
    let listener = tokio::net::UnixListener::bind(path).map_err(|error| {
        ServeError::Listener(std::io::Error::new(
            error.kind(),
            format!(
                "could not bind {} ({error}); a Unix socket path must stay under about 100 bytes",
                path.display()
            ),
        ))
    })?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
        .map_err(ServeError::io("protect", path))?;
    Ok(PeerListener::new(
        listener,
        Arc::clone(&state.log),
        Arc::clone(&state.sessions),
    ))
}

#[cfg(windows)]
fn bind(path: &Path, state: &AppState) -> Result<PeerListener, ServeError> {
    // The engine's account and every authenticated local user may open the
    // pipe; who they are is decided by the login that follows (SRV-4, SRV-6).
    let engine_sid =
        anet_trust::windows_security::current_account_sid().map_err(ServeError::Listener)?;
    let security =
        anet_trust::windows_security::PipeSecurity::for_accounts(&[engine_sid.as_str(), "AU"])
            .map_err(ServeError::Listener)?;
    PeerListener::new(
        path.as_os_str().to_os_string(),
        security,
        Arc::clone(&state.log),
        Arc::clone(&state.sessions),
    )
    .map_err(ServeError::Listener)
}

#[cfg(unix)]
fn remove_listener(path: &Path) {
    if let Err(error) = std::fs::remove_file(path)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::error!(%error, path = %path.display(), "could not remove the socket");
    }
}

#[cfg(windows)]
fn remove_listener(_path: &Path) {}

#[cfg(unix)]
fn private_directory_builder() -> std::fs::DirBuilder {
    use std::os::unix::fs::DirBuilderExt;
    let mut builder = std::fs::DirBuilder::new();
    builder.mode(0o700);
    builder
}

/// Under the store root, whose protected DACL every directory inherits
/// (specs/0002).
#[cfg(windows)]
fn private_directory_builder() -> std::fs::DirBuilder {
    std::fs::DirBuilder::new()
}

/// A fresh private directory under `parent` for one import's staging.
pub fn private_subdirectory(parent: &Path) -> Result<PathBuf, ServeError> {
    create_directory(parent, true)?;
    let mut random = [0u8; 8];
    aws_lc_rs::rand::SystemRandom::new()
        .fill(&mut random)
        .map_err(|_| ServeError::Engine("the random source failed".to_string()))?;
    let directory = parent.join(anet_trust::digest::encode_hex(&random));
    create_directory(&directory, false)?;
    Ok(directory)
}

fn create_directory(path: &Path, may_exist: bool) -> Result<(), ServeError> {
    let builder = private_directory_builder();
    match builder.create(path) {
        Ok(()) => Ok(()),
        Err(error) if may_exist && error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(source) => Err(ServeError::io("create", path)(source)),
    }
}

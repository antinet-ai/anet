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
use crate::measuring::MeasuringProcess;
use crate::npu_card::CardWorkers;
use crate::peer::ConnectionInfo;
use crate::process::ServiceProcess;
use crate::scheduler::ModelQueues;
use crate::sessions::ConnectionSessions;
use crate::worker::WorkerEngine;
use anet_explain::EngineBudget;
use anet_records::DecisionRecords;
use anet_trust::{
    AccessConfig, AccessControl, BundleKind, ModelRole, ModelStore, RolePatterns, SecurityEvent,
    SecurityEventKind, SecurityLog, SecurityLogConfig, SiteKey, TrustAnchor, TrustAnchors,
};
use aws_lc_rs::rand::SecureRandom;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

const SOURCE: &str = env!("CARGO_PKG_NAME");
const IMPORTS_DIRECTORY: &str = "imports";
const KEEP_ALIVE_TICK: Duration = Duration::from_secs(1);
const CHANGES_DIRECTORY: &str = "changes";
/// How often changes that nobody can decide on any more are let go of.
const CHANGES_TIDIED_EVERY: Duration = Duration::from_secs(10 * 60);

pub struct Service {
    state: AppState,
    closed_rx: mpsc::UnboundedReceiver<u64>,
    listener_path: PathBuf,
    socket_group: Option<u32>,
    release: Option<crate::config::RunningRelease>,
    memory_bytes: u64,
    network: Option<Network>,
    local_api: Option<std::net::SocketAddrV4>,
    site_folders: Vec<PathBuf>,
    /// Where changes to what is connected wait, and what seals them
    /// (specs/0177, CHG-27).
    changes_directory: PathBuf,
    site_key: SiteKey,
}

/// The network listener, checked and not yet bound.
struct Network {
    address: std::net::SocketAddr,
    tls: crate::listener::NetworkTls,
    reload_from: Option<crate::certificate_reload::CertificateFiles>,
}

/// What `Service::open_with` hands to the engine's constructor.
pub struct EngineParts {
    pub store: Arc<ModelStore>,
    pub access: Arc<AccessControl>,
    pub log: Arc<SecurityLog>,
    pub budget: Arc<EngineBudget>,
    /// The card worker `--npu-card-worker` names, for language models on
    /// the card (specs/0094).
    pub card_workers: Option<CardWorkers>,
    /// The language workers `--lm-worker` (OpenVINO IR, specs/0100) and `--npu-lm-worker` (the
    /// AMD NPU format, specs/0107) name.
    pub language_workers: crate::lm_worker::LanguageWorkerSet,
    /// The board chat models run on (specs/0073).
    pub boards: crate::board::Boards,
}

/// Measures what the stored models take while nobody waits for it, so that
/// the first listing or load finds the figures (specs/0191, MSR-11).
pub(crate) fn measure_in_background(engine: Arc<dyn Engine>) {
    std::thread::spawn(move || {
        if let Err(error) = engine.measure_stored_models() {
            tracing::warn!(%error, "the stored models could not be measured ahead");
        }
    });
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
                    parts.card_workers,
                    parts.language_workers,
                    parts.boards,
                ));
                Ok(engine)
            }),
            Some(worker) => Self::open_with(config, |parts| {
                let engine: Arc<dyn Engine> = Arc::new(WorkerEngine::with_worker(parts, worker)?);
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
        let socket_group = match &config.socket_group {
            Some(name) => Some(socket_group_id(name)?),
            None => None,
        };
        let site_folders = [
            &config.store_root,
            &config.access_directory,
            &config.security_log_directory,
        ]
        .into_iter()
        .chain(&config.records_directory)
        .cloned()
        .collect();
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
                RolePatterns::exactly(site_signed_roles(&config.tasks)?)?,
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
        if !budget.leaves_a_core_free() {
            tracing::info!(
                cores = budget.cores().get(),
                compute_priority = ?access.settings().serve.compute_priority,
                "the engine leaves no core free for other software"
            );
        }
        let measures_by_itself = config.measuring.is_some();
        if let Some(program) = config.measuring {
            let process =
                MeasuringProcess::new(program.executable, program.arguments, Arc::clone(&budget));
            anet_explain::measure::measure_with(Arc::new(process), budget.threads().get());
        }
        let card_workers = match config.npu_card {
            Some(npu_card) => Some(CardWorkers::new(npu_card)?),
            None => None,
        };
        use crate::lm_worker::{LanguageRuntime, LanguageWorkerSet, LanguageWorkers};
        let language_workers = LanguageWorkerSet {
            intel: match config.lm_worker {
                Some(lm_worker) => Some(LanguageWorkers::new(LanguageRuntime::Intel, lm_worker)?),
                None => None,
            },
            npu_lm: match config.npu_lm_worker {
                Some(npu_lm_worker) => Some(LanguageWorkers::new(
                    LanguageRuntime::AmdNpu,
                    npu_lm_worker,
                )?),
                None => None,
            },
        };
        let records = match &config.records_directory {
            Some(directory) => Some(Arc::new(DecisionRecords::open(
                directory,
                config.site_key.clone(),
                access.settings().serve.records_retention_days,
                Arc::clone(&access),
            )?)),
            None => None,
        };
        // One board per machine, shared by chat models and task models (specs/0133).
        let boards = crate::board::Boards::new(config.board_port.clone(), records.clone());
        let engine = make_engine(EngineParts {
            store: Arc::clone(&store),
            access: Arc::clone(&access),
            log: Arc::clone(&log),
            budget: Arc::clone(&budget),
            card_workers: card_workers.clone(),
            language_workers,
            boards: boards.clone(),
        })?;
        let (sessions, closed_rx) = ConnectionSessions::new(Arc::clone(&access), Arc::clone(&log));
        let import_directory = config.store_root.join(IMPORTS_DIRECTORY);
        let tasks = Arc::new(Tasks::new(
            config.tasks,
            records,
            card_workers.clone(),
            boards,
        ));
        // The network listener's identity is checked before anything listens
        // (specs/0035, NET-2).
        let network = match config.network {
            Some(network) => {
                let tls = crate::listener::tls_acceptor(
                    &network.certificate_chain,
                    &network.key,
                    network.client_authority.as_deref(),
                )
                .map_err(ServeError::NetworkConfig)?;
                Some(Network {
                    address: network.address,
                    tls,
                    reload_from: network.reload_from,
                })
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
        if measures_by_itself {
            measure_in_background(Arc::clone(&engine));
        }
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
        let transcriptions = Arc::new(crate::transcription::Transcriptions::new(
            Arc::clone(&state.store),
            Arc::clone(&state.access),
            Arc::clone(&state.log),
            Arc::clone(&state.budget),
            card_workers.clone(),
        ));
        let state = state.with_transcriptions(transcriptions);
        let state =
            state
                .with_console(config.console)
                .with_process(ServiceProcess::of_this_process(
                    config.release.map(|release| release.number),
                )?);
        Ok(Self {
            state,
            closed_rx,
            listener_path: config.listener_path,
            socket_group,
            release: config.release,
            memory_bytes: config.memory_bytes,
            network,
            local_api: config.local_api,
            site_folders,
            changes_directory: config.access_directory.join(CHANGES_DIRECTORY),
            site_key: config.site_key,
        })
    }

    /// Lets the site's models answer from folders and databases
    /// (specs/0170, CNX-1).
    pub fn with_connections(
        self,
        mut config: crate::connections::ConnectionsConfig,
    ) -> Result<Self, ServeError> {
        config.site_files.extend(self.site_folders.iter().cloned());
        let changes = crate::site_changes::SiteChanges::open(
            Arc::clone(&self.state.access),
            &self.changes_directory,
            &self.site_key,
        )?;
        let connections =
            crate::connections::Connections::new(
                Arc::clone(&self.state.access),
                config,
                changes,
                Arc::clone(&self.state.budget),
            )?;
        Ok(Self {
            state: self.state.with_connections(Arc::new(connections)),
            ..self
        })
    }

    /// Reports the service as one a command started in the background for a
    /// personal site (specs/0156, CMD-14).
    pub fn in_background(self) -> Self {
        let process = self.state.process.in_background();
        Self {
            state: self.state.with_process(process),
            ..self
        }
    }

    pub fn state(&self) -> &AppState {
        &self.state
    }

    /// Listens until `shutdown` resolves, then unloads every model.
    pub async fn run(
        self,
        shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> Result<(), ServeError> {
        self.run_with_ready(shutdown, || {}).await
    }

    /// `run`, calling `ready` once the socket or pipe is bound and
    /// `serve_started` is recorded, so a service manager is told the
    /// service can be reached only when it can (specs/0053, SVC-12).
    pub async fn run_with_ready(
        self,
        shutdown: impl std::future::Future<Output = ()> + Send + 'static,
        ready: impl FnOnce(),
    ) -> Result<(), ServeError> {
        let Self {
            state,
            closed_rx,
            listener_path,
            socket_group,
            release,
            memory_bytes,
            network,
            local_api,
            site_folders: _,
            changes_directory: _,
            site_key: _,
        } = self;
        let listener = bind(&listener_path, socket_group, &state)?;
        let settings = state.access.settings().serve;
        let started = SecurityEvent::new(SecurityEventKind::ServeStarted, SOURCE)
            .display_field("listener", listener_path.display())
            .display_field("device", format_args!("{:?}", settings.device))
            .field("memory_bytes", memory_bytes)
            .field("threads", u64::from(state.budget.threads().get()));
        let started = match release {
            Some(release) => started
                .field("release", release.number)
                .display_field("release_digest", release.digest),
            None => started.field("release", "development"),
        };
        state.log.record(started)?;

        // Both listeners stop on the same signal.
        let (stop, _) = tokio::sync::watch::channel(false);
        let mut running = Running::new(stop);
        let endpoints = Endpoints {
            local: listener,
            closed_connections: closed_rx,
            network,
            local_api,
            max_network_connections: settings.max_network_connections as usize,
        };
        let served = serve_until_stopped(&state, &mut running, endpoints, shutdown, ready).await;
        let stopped = running.stop(&state, &listener_path).await;
        served?;
        stopped
    }
}

/// What the service has started since `serve_started`, kept as each part
/// starts, so that one teardown stops exactly that whether the service was
/// told to stop or a step of its start failed (specs/0120, LCS-26, LCS-27).
struct Running {
    stop: tokio::sync::watch::Sender<bool>,
    session_closer: Option<(
        tokio::sync::oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    )>,
    keep_alive: Option<tokio::task::JoinHandle<()>>,
    /// Turns the caller's shutdown into the stop signal.
    stop_relay: Option<tokio::task::JoinHandle<()>>,
    network_listener: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
    local_listener: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
    certificate_watcher: Option<tokio::task::JoinHandle<()>>,
}

impl Running {
    fn new(stop: tokio::sync::watch::Sender<bool>) -> Self {
        Self {
            stop,
            session_closer: None,
            keep_alive: None,
            stop_relay: None,
            network_listener: None,
            local_listener: None,
            certificate_watcher: None,
        }
    }

    /// Resolves once the stop signal has been given.
    fn stopped(&self) -> impl std::future::Future<Output = ()> + Send + 'static {
        stopped(self.stop.subscribe())
    }

    /// Stops everything that was started, in one order, and records
    /// `serve_stopped`. Every step runs whatever an earlier one returned;
    /// the first failure is the one reported.
    async fn stop(self, state: &AppState, listener_path: &Path) -> Result<(), ServeError> {
        let Self {
            stop,
            session_closer,
            keep_alive,
            stop_relay,
            network_listener,
            local_listener,
            certificate_watcher,
        } = self;
        // Given already when the service was told to stop; given here when
        // its start failed, so the parts that wait for it end.
        stop.send_replace(true);
        if let Some(stop_relay) = stop_relay {
            stop_relay.abort();
        }
        let network_result = match network_listener {
            Some(serving) => serving
                .await
                .map_err(|source| ServeError::BackgroundTask {
                    task: "network listener",
                    source,
                })
                .and_then(|served| served.map_err(ServeError::Listener)),
            None => Ok(()),
        };
        let local_result = match local_listener {
            Some(serving) => serving
                .await
                .map_err(|source| ServeError::BackgroundTask {
                    task: "local API listener",
                    source,
                })
                .and_then(|served| served.map_err(ServeError::Listener)),
            None => Ok(()),
        };
        state.editor.stop(&state.log).await;
        let certificate_watcher_result = match certificate_watcher {
            Some(watcher) => {
                watcher.abort();
                wait_for_aborted("certificate watcher", watcher).await
            }
            None => Ok(()),
        };
        let keep_alive_result = match keep_alive {
            Some(keep_alive) => {
                keep_alive.abort();
                wait_for_aborted("keep-alive", keep_alive).await
            }
            None => Ok(()),
        };
        // The tasks go first: a pipeline finishes its queued explanations on
        // the engine before the engine's models are unloaded (EXP-2).
        state.tasks.stop();
        state.typed.stop();
        let stop_result = stop_models(state);
        let closer_result = match session_closer {
            Some((stop_closer, closer)) => {
                let _ = stop_closer.send(());
                closer.await.map_err(|source| ServeError::BackgroundTask {
                    task: "session closer",
                    source,
                })
            }
            None => Ok(()),
        };
        remove_listener(listener_path);
        let stopped = state
            .log
            .record(SecurityEvent::new(SecurityEventKind::ServeStopped, SOURCE))
            .map_err(ServeError::from);
        network_result?;
        local_result?;
        certificate_watcher_result?;
        keep_alive_result?;
        stop_result?;
        closer_result?;
        stopped?;
        Ok(())
    }
}

/// Resolves once the service's stop signal has been given.
pub(crate) async fn stopped(mut stop: tokio::sync::watch::Receiver<bool>) {
    // An error means the sender is gone, which only happens once the
    // service is past its teardown.
    let _ = stop.wait_for(|stop| *stop).await;
}

/// Where the service listens, bound or about to be.
struct Endpoints {
    local: PeerListener,
    /// The connections the listeners report closed, for the session closer.
    closed_connections: mpsc::UnboundedReceiver<u64>,
    network: Option<Network>,
    local_api: Option<std::net::SocketAddrV4>,
    max_network_connections: usize,
}

fn note_apps_address(state: &AppState, address: std::net::SocketAddrV4, is_open: bool) {
    state
        .apps_address
        .get_or_init(|| crate::loopback::AppsAddress { address, is_open });
}

/// Starts what the service runs beside its local listener, noting each part
/// in `running` as it starts, and serves until the stop signal. A failure
/// at any step returns at once; the caller's teardown stops what `running`
/// holds by then.
async fn serve_until_stopped(
    state: &AppState,
    running: &mut Running,
    endpoints: Endpoints,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    ready: impl FnOnce(),
) -> Result<(), ServeError> {
    let Endpoints {
        local,
        closed_connections,
        network,
        local_api,
        max_network_connections,
    } = endpoints;
    let (stop_closer, closer_stop) = tokio::sync::oneshot::channel();
    let closer =
        tokio::spawn(Arc::clone(&state.sessions).run_closer(closed_connections, closer_stop));
    running.session_closer = Some((stop_closer, closer));

    running.keep_alive = Some(tokio::spawn(housekeeping(state.clone())));
    let app = router(state.clone());
    let stop = running.stop.clone();
    let process = Arc::clone(&state.process);
    running.stop_relay = Some(tokio::spawn(async move {
        tokio::select! {
            () = shutdown => {}
            () = process.asked_to_stop() => {}
        }
        stop.send_replace(true);
    }));
    if let Some(network) = network {
        let tcp = tokio::net::TcpListener::bind(network.address)
            .await
            .map_err(ServeError::Listener)?;
        let client_authority = network.tls.client_authority;
        let tls = TlsListener::new(
            tcp,
            network.tls.acceptor,
            max_network_connections,
            Arc::clone(&state.log),
            Arc::clone(&state.sessions),
            client_authority,
        )
        .map_err(ServeError::Listener)?;
        let started = SecurityEvent::new(SecurityEventKind::NetworkListenerStarted, SOURCE)
            .display_field("address", tls.address())
            .field("certificate", network.tls.certificate);
        let started = match client_authority {
            Some(authority) => started.field("client_authority", authority.to_string()),
            None => started,
        };
        state.log.record(started)?;
        running.certificate_watcher = network.reload_from.map(|files| {
            crate::certificate_reload::watch_certificate_files(
                files,
                network.tls.identity,
                network.tls.provider,
                Arc::clone(&state.log),
            )
        });
        let network_app = app.clone();
        running.network_listener = Some(tokio::spawn(
            axum::serve(
                tls,
                network_app.into_make_service_with_connect_info::<ConnectionInfo>(),
            )
            .with_graceful_shutdown(running.stopped())
            .into_future(),
        ));
    }
    if let Some(address) = local_api {
        let accepting = crate::listener::Accepting::new(
            Arc::clone(&state.log),
            Arc::clone(&state.sessions),
            crate::loopback::FIRST_CONNECTION_ID,
        );
        match crate::loopback::LoopbackListener::bind(address, accepting).await {
            Ok(loopback) => {
                tracing::info!(address = %loopback.address(), "the local API listens on loopback");
                note_apps_address(state, address, true);
                let loopback_app = app.clone();
                running.local_listener = Some(tokio::spawn(
                    axum::serve(
                        loopback,
                        loopback_app.into_make_service_with_connect_info::<ConnectionInfo>(),
                    )
                    .with_graceful_shutdown(running.stopped())
                    .into_future(),
                ));
            }
            // Another program, often another local model service, holds the
            // port: the site still serves on its socket, and says why the
            // apps that expect the port do not reach it.
            Err(error) if error.kind() == std::io::ErrorKind::AddrInUse => {
                note_apps_address(state, address, false);
                tracing::warn!(
                    %address,
                    "the local API is off: another program listens on {address}; stop it and restart anet"
                );
            }
            Err(error) => return Err(ServeError::Listener(error)),
        }
    }
    let editor = Arc::clone(&state.editor);
    editor.start(state, running.stop.subscribe()).await;
    ready();
    axum::serve(
        local,
        app.into_make_service_with_connect_info::<ConnectionInfo>(),
    )
    .with_graceful_shutdown(running.stopped())
    .await
    .map_err(ServeError::Listener)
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

async fn housekeeping(state: AppState) {
    tokio::join!(keep_alive_loop(state.clone()), tidy_changes_loop(state));
}

/// Apart from the other upkeep, since it waits while a change is being made,
/// which can take long on a slow disk.
async fn tidy_changes_loop(state: AppState) {
    loop {
        tokio::time::sleep(CHANGES_TIDIED_EVERY).await;
        if let Err(error) = state.tidy_changes().await {
            tracing::error!(%error, "could not let go of old changes");
        }
    }
}

async fn keep_alive_loop(state: AppState) {
    let mut ticks = tokio::time::interval(KEEP_ALIVE_TICK);
    loop {
        ticks.tick().await;
        let keep_alive = state.access.settings().serve.keep_alive_seconds;
        if let Err(error) = state.engine.unload_idle(keep_alive) {
            tracing::error!(%error, "could not unload an idle model");
        }
        state.sessions.end_unused_shared();
        state.editor.record_refused_if_due(&state.log);
        let access = Arc::clone(&state.access);
        let forgotten = state
            .engine
            .forget_owners(&|owner| !access.cache_owner_is_current(owner));
        if let Err(error) = forgotten {
            tracing::error!(%error, "could not drop the cached prefixes of a principal that is gone");
        }
    }
}

/// The address of a too-long socket path is refused before the system is
/// asked (`InvalidInput`), so only that case names the length; any other
/// refusal, such as `EPERM` from a sandbox, is named as it came (specs/0087 SOK-1).
#[cfg(unix)]
fn socket_bind_error(path: &Path, error: std::io::Error) -> std::io::Error {
    let message = if error.kind() == std::io::ErrorKind::InvalidInput {
        format!(
            "could not bind {} ({error}); the path is {} bytes, and a Unix socket path must stay under about 100 bytes",
            path.display(),
            path.as_os_str().len()
        )
    } else {
        format!("could not bind {} ({error})", path.display())
    };
    std::io::Error::new(error.kind(), message)
}

#[cfg(unix)]
fn bind(
    path: &Path,
    socket_group: Option<u32>,
    state: &AppState,
) -> Result<PeerListener, ServeError> {
    use std::os::unix::fs::PermissionsExt;
    let directory = path.parent().ok_or_else(|| {
        ServeError::Listener(std::io::Error::other("the socket path has no parent"))
    })?;
    match socket_group {
        Some(group) => anet_trust::store::open_socket_directory_for_group(directory, group)?,
        None => anet_trust::store::open_private_directory(directory)?,
    };
    remove_stale_socket(path)?;
    let listener = tokio::net::UnixListener::bind(path)
        .map_err(|error| ServeError::Listener(socket_bind_error(path, error)))?;
    let mode = match socket_group {
        Some(group) => {
            std::os::unix::fs::chown(path, None, Some(group))
                .map_err(ServeError::io("give its group to", path))?;
            0o660
        }
        None => 0o600,
    };
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
        .map_err(ServeError::io("protect", path))?;
    Ok(PeerListener::new(
        listener,
        Arc::clone(&state.log),
        Arc::clone(&state.sessions),
    ))
}

/// A socket left by a service that stopped without removing it is removed;
/// one that still accepts connections belongs to a running service, which
/// is never taken over (specs/0053, SVC-10).
#[cfg(unix)]
fn remove_stale_socket(path: &Path) -> Result<(), ServeError> {
    use std::os::unix::fs::FileTypeExt;
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_socket() => {
            match std::os::unix::net::UnixStream::connect(path) {
                Ok(_) => Err(ServeError::Listener(std::io::Error::new(
                    std::io::ErrorKind::AddrInUse,
                    format!(
                        "another service is listening on {}; stop it or give this one another --socket",
                        path.display()
                    ),
                ))),
                Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused => {
                    std::fs::remove_file(path).map_err(ServeError::io("remove", path))
                }
                Err(source) => Err(ServeError::io("check whether a service listens on", path)(
                    source,
                )),
            }
        }
        Ok(_) => Err(ServeError::Listener(std::io::Error::other(format!(
            "{} exists and is not a socket",
            path.display()
        )))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(ServeError::io("inspect", path)(source)),
    }
}

/// The group named for the socket, which this account must belong to so
/// the socket can be given to it (specs/0053, SVC-9).
#[cfg(unix)]
fn socket_group_id(name: &str) -> Result<u32, ServeError> {
    let refused = |reason: String| {
        ServeError::Listener(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("the socket group {name:?} {reason}"),
        ))
    };
    let c_name = std::ffi::CString::new(name).map_err(|_| refused("holds a NUL byte".into()))?;
    let mut buffer: Vec<libc::c_char> = vec![0; 4096];
    let group_id = loop {
        // SAFETY: `group` and `buffer` outlive the call, the buffer's length
        // is passed with it, and `found` is only read after a zero return.
        let mut group: libc::group = unsafe { std::mem::zeroed() };
        let mut found: *mut libc::group = std::ptr::null_mut();
        let code = unsafe {
            libc::getgrnam_r(
                c_name.as_ptr(),
                &mut group,
                buffer.as_mut_ptr(),
                buffer.len(),
                &mut found,
            )
        };
        match code {
            0 if found.is_null() => return Err(refused("does not exist".into())),
            0 => break group.gr_gid,
            libc::ERANGE if buffer.len() < 1 << 20 => buffer.resize(buffer.len() * 2, 0),
            code => {
                return Err(refused(format!(
                    "could not be looked up: {}",
                    std::io::Error::from_raw_os_error(code)
                )));
            }
        }
    };
    if !account_in_group(group_id)? {
        return Err(refused(
            "does not include this account, so the socket cannot be given to it".into(),
        ));
    }
    Ok(group_id)
}

#[cfg(unix)]
fn account_in_group(group_id: u32) -> Result<bool, ServeError> {
    // SAFETY: getegid has no preconditions.
    if unsafe { libc::getegid() } == group_id {
        return Ok(true);
    }
    // SAFETY: a zero count asks only for the number of groups.
    let count = unsafe { libc::getgroups(0, std::ptr::null_mut()) };
    if count < 0 {
        return Err(ServeError::Listener(std::io::Error::last_os_error()));
    }
    let mut groups: Vec<libc::gid_t> = vec![0; count as usize];
    // SAFETY: the buffer holds `count` entries, which is passed with it.
    let filled = unsafe { libc::getgroups(count, groups.as_mut_ptr()) };
    if filled < 0 {
        return Err(ServeError::Listener(std::io::Error::last_os_error()));
    }
    groups.truncate(filled as usize);
    Ok(groups.contains(&group_id))
}

#[cfg(windows)]
fn socket_group_id(_name: &str) -> Result<u32, ServeError> {
    Err(ServeError::Listener(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "a socket group exists on Unix only; on Windows the pipe admits authenticated users, whom their binding then names",
    )))
}

#[cfg(windows)]
fn bind(
    path: &Path,
    _socket_group: Option<u32>,
    state: &AppState,
) -> Result<PeerListener, ServeError> {
    // A personal site's one person is the service's own account, so no other
    // account may open the pipe or serve its name (specs/0151, QIN-11). An
    // enterprise site admits every authenticated local user; who they are is
    // decided by the login that follows (SRV-4, SRV-6).
    let engine_sid =
        anet_trust::windows_security::current_account_sid().map_err(ServeError::Listener)?;
    let mut accounts = vec![engine_sid.as_str()];
    if state.access.settings().profile != anet_trust::SiteProfile::Personal {
        accounts.push("AU");
    }
    let security = anet_trust::windows_security::PipeSecurity::for_accounts(&accounts)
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

/// One import's staging directory, removed when the import is over however
/// it ends: finished, refused, or dropped because the caller left while
/// the files were still arriving (specs/0120, LCS-35).
pub(crate) struct StagingDirectory {
    path: PathBuf,
    removed: bool,
}

impl StagingDirectory {
    pub(crate) fn create(parent: &Path) -> Result<Self, ServeError> {
        Ok(Self {
            path: private_subdirectory(parent)?,
            removed: false,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Removes the directory now and reports a failure to, for the path
    /// that answers the caller.
    pub(crate) fn remove(mut self) -> Result<(), ServeError> {
        self.removed = true;
        std::fs::remove_dir_all(&self.path).map_err(ServeError::io("remove", &self.path))
    }
}

impl Drop for StagingDirectory {
    fn drop(&mut self) {
        if self.removed {
            return;
        }
        if let Err(error) = std::fs::remove_dir_all(&self.path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::error!(%error, "an import's staging directory could not be removed");
        }
    }
}

fn create_directory(path: &Path, may_exist: bool) -> Result<(), ServeError> {
    let builder = private_directory_builder();
    match builder.create(path) {
        Ok(()) => Ok(()),
        Err(error) if may_exist && error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(source) => Err(ServeError::io("create", path)(source)),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::{StagingDirectory, site_signed_roles, socket_bind_error};
    use std::path::Path;

    /// A role the import route accepts but the site key may not sign was
    /// refused at signing, after the whole download (specs/0149, RRK-1).
    #[test]
    fn the_site_key_signs_every_role_a_site_may_import() {
        let signed = site_signed_roles(&Vec::new()).unwrap();
        for requested in [
            None,
            Some("explanation"),
            Some("embedding"),
            Some("reranking"),
            Some("micro-chat"),
        ] {
            let role = crate::api::import_role(requested).unwrap();
            assert!(
                signed.contains(&role),
                "the site key does not sign {role:?}"
            );
        }
    }

    #[test]
    fn a_staging_directory_is_removed_however_its_import_ends() {
        let imports = anet_test_support::private_temp_dir();

        let dropped = StagingDirectory::create(imports.path()).unwrap();
        let dropped_path = dropped.path().to_path_buf();
        std::fs::write(dropped_path.join("model.gguf"), b"part of a model").unwrap();
        drop(dropped);
        assert!(!dropped_path.exists());

        let finished = StagingDirectory::create(imports.path()).unwrap();
        let finished_path = finished.path().to_path_buf();
        finished.remove().unwrap();
        assert!(!finished_path.exists());

        let taken_away = StagingDirectory::create(imports.path()).unwrap();
        std::fs::remove_dir_all(taken_away.path()).unwrap();
        assert!(taken_away.remove().is_err());
    }

    #[tokio::test]
    async fn a_too_long_socket_path_names_its_length() {
        let path_text = format!("/tmp/{}.sock", "s".repeat(200));
        let path = Path::new(&path_text);
        let error = tokio::net::UnixListener::bind(path).unwrap_err();
        let named = socket_bind_error(path, error);
        assert_eq!(named.kind(), std::io::ErrorKind::InvalidInput);
        let message = named.to_string();
        assert!(message.contains("the path is 210 bytes"), "{message}");
        assert!(message.contains("about 100 bytes"), "{message}");
    }

    #[test]
    fn a_refused_socket_is_named_without_the_length_hint() {
        let path = Path::new("/site/run/anet.sock");
        let refused = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        let named = socket_bind_error(path, refused);
        assert_eq!(named.kind(), std::io::ErrorKind::PermissionDenied);
        let message = named.to_string();
        assert!(
            message.starts_with("could not bind /site/run/anet.sock ("),
            "{message}"
        );
        assert!(!message.contains("bytes"), "{message}");
    }
}

/// The roles the site key signs: the models a site imports itself, and the registered tasks'
/// models a site imports for a board, whose device signature only the site key can make
/// (specs/0133 BDG-12). The import route signs a task's role only with `for_board`.
fn site_signed_roles(tasks: &crate::decisions::TaskRegistry) -> Result<Vec<ModelRole>, ServeError> {
    let mut roles = vec![
        ModelRole::explanation(),
        ModelRole::embedding(),
        ModelRole::reranking(),
        ModelRole::typed_decision(),
        ModelRole::transcription(),
        ModelRole::micro_chat(),
    ];
    for task in tasks {
        roles.push(
            ModelRole::new(task.name())
                .map_err(|error| ServeError::Engine(format!("task {}: {error}", task.name())))?,
        );
    }
    Ok(roles)
}

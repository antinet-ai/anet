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
use crate::npu_card::CardWorkers;
use crate::peer::ConnectionInfo;
use crate::scheduler::ModelQueues;
use crate::sessions::ConnectionSessions;
use crate::worker::WorkerEngine;
use anet_explain::EngineBudget;
use anet_records::DecisionRecords;
use anet_trust::{
    AccessConfig, AccessControl, BundleKind, ModelRole, ModelStore, RolePatterns, SecurityEvent,
    SecurityEventKind, SecurityLog, SecurityLogConfig, TrustAnchor, TrustAnchors,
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
    socket_group: Option<u32>,
    release: Option<crate::config::RunningRelease>,
    memory_bytes: u64,
    network: Option<Network>,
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
                    ModelRole::transcription(),
                    ModelRole::micro_chat(),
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
        let engine = make_engine(EngineParts {
            store: Arc::clone(&store),
            access: Arc::clone(&access),
            log: Arc::clone(&log),
            budget: Arc::clone(&budget),
            card_workers: card_workers.clone(),
            language_workers,
            boards: crate::board::Boards::new(config.board_port.clone(), records.clone()),
        })?;
        let (sessions, closed_rx) = ConnectionSessions::new(Arc::clone(&access), Arc::clone(&log));
        let import_directory = config.store_root.join(IMPORTS_DIRECTORY);
        #[cfg(unix)]
        let vision = open_vision(config.vision, &store, &log, &access, records.clone())?;
        #[cfg(not(unix))]
        open_vision(config.vision, &store, &log, &access)?;
        let tasks = Arc::new(Tasks::new(config.tasks, records, card_workers.clone()));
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
        #[cfg(unix)]
        let state = state.with_vision(vision);
        let state = state.with_console(config.console);
        Ok(Self {
            state,
            closed_rx,
            listener_path: config.listener_path,
            socket_group,
            release: config.release,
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
            Some(network) => {
                let tcp = tokio::net::TcpListener::bind(network.address)
                    .await
                    .map_err(ServeError::Listener)?;
                let client_authority = network.tls.client_authority;
                let tls = TlsListener::new(
                    tcp,
                    network.tls.acceptor,
                    settings.max_network_connections as usize,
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
                let certificate_watcher = network.reload_from.map(|files| {
                    crate::certificate_reload::watch_certificate_files(
                        files,
                        network.tls.identity,
                        network.tls.provider,
                        Arc::clone(&state.log),
                    )
                });
                let network_app = app.clone();
                let serving = tokio::spawn(
                    axum::serve(
                        tls,
                        network_app.into_make_service_with_connect_info::<ConnectionInfo>(),
                    )
                    .with_graceful_shutdown(stopped_on(stop_rx.clone()))
                    .into_future(),
                );
                Some((serving, certificate_watcher))
            }
            None => None,
        };
        ready();
        let served = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<ConnectionInfo>(),
        )
        .with_graceful_shutdown(stopped_on(stop_rx))
        .await;
        stopping.abort();
        let (network_result, certificate_watcher_result) = match network_served {
            Some((serving, certificate_watcher)) => {
                let network_result = serving
                    .await
                    .map_err(|source| ServeError::BackgroundTask {
                        task: "network listener",
                        source,
                    })
                    .and_then(|served| served.map_err(ServeError::Listener));
                let certificate_watcher_result = match certificate_watcher {
                    Some(watcher) => {
                        watcher.abort();
                        wait_for_aborted("certificate watcher", watcher).await
                    }
                    None => Ok(()),
                };
                (network_result, certificate_watcher_result)
            }
            None => (Ok(()), Ok(())),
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
        certificate_watcher_result?;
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

#[cfg(all(test, unix))]
mod tests {
    use super::socket_bind_error;
    use std::path::Path;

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

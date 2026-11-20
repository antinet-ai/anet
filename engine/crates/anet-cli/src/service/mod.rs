//! The engine as an operating-system service (specs/0053) and its updates
//! (specs/0054): `anet service install|uninstall`, `anet update` and
//! `anet update rollback`. One binary installs, updates and runs itself, as
//! the service manager starts it with `anet serve`.

#[cfg(target_os = "linux")]
pub mod host_helper;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub mod notify;
#[cfg(target_os = "linux")]
mod unit;
mod update;
#[cfg(windows)]
pub mod windows;

#[cfg(target_os = "linux")]
use linux as platform;
#[cfg(windows)]
use windows as platform;

pub use update::{rollback, update};

use crate::release::ReleaseError;
use anet_client::{Client, ConnectOptions};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The service's name and its account's (SVC-2, SVC-13).
pub const ACCOUNT: &str = "anet";
/// Where releases are installed on Linux (specs/0053).
#[cfg(target_os = "linux")]
pub const INSTALL_PREFIX: &str = unit::PREFIX;

/// Memory the service needs outside its model budget (SVC-15): measured
/// as the peak of an idle service with a typed runner and no model, then
/// rounded up to the next 128 MiB with at least half again in hand.
pub const MEMORY_ALLOWANCE_MIB: u64 = 512;

const HEALTH_WAIT: Duration = Duration::from_secs(60);
const HEALTH_POLL: Duration = Duration::from_millis(500);

#[derive(Debug, thiserror::Error)]
pub enum ServiceError {
    #[error("{0} must run as root (Administrator on Windows)")]
    NotAdministrator(&'static str),
    #[cfg(target_os = "linux")]
    #[error("This machine was not booted with systemd, which the service needs")]
    NoServiceManager,
    #[error(
        "This anet does not run from a signed release folder; unpack the release and run its own anet"
    )]
    NotFromRelease,
    #[error("The service is already installed; `anet update <release folder>` updates it")]
    AlreadyInstalled,
    #[error("The service is not installed; `anet service install` installs it")]
    NotInstalled,
    #[error(
        "`anet update` must be run by the installed engine ({0}), so the installed release decides what it trusts"
    )]
    NotTheInstalledEngine(PathBuf),
    #[cfg(target_os = "linux")]
    #[error(
        "{0} exists and is not anet's link into the installed release; move it away, then install again"
    )]
    LinkTaken(PathBuf),
    #[cfg(target_os = "linux")]
    #[error("An account or group {name} exists but {reason}; remove or fix it, then install again")]
    AccountMismatch { name: String, reason: String },
    #[cfg(target_os = "linux")]
    #[error("The host helper cannot be installed: {0}")]
    HostHelper(String),
    #[error("`{command}` failed: {detail}")]
    Command { command: String, detail: String },
    #[error(
        "The service did not answer on {socket} within {} s; `{log_command}` shows why",
        HEALTH_WAIT.as_secs()
    )]
    NotAnswering {
        socket: PathBuf,
        log_command: &'static str,
    },
    #[error(
        "Release {new} did not start ({cause}), so the service was returned to release {previous}; `{log_command}` shows why"
    )]
    UpdateReverted {
        new: u64,
        previous: u64,
        cause: Box<ServiceError>,
        log_command: &'static str,
    },
    #[error(
        "Release {new} did not start ({cause}), and returning to release {previous} failed too ({revert}); `{log_command}` shows why"
    )]
    RevertFailed {
        new: u64,
        previous: u64,
        cause: Box<ServiceError>,
        revert: Box<ServiceError>,
        log_command: &'static str,
    },
    #[error(
        "No installed release is older than the current release {0}, so there is nothing to roll back to"
    )]
    NothingToRollBackTo(u64),
    #[error("The site setup failed; the service was not installed")]
    SetupFailed,
    #[error(transparent)]
    Release(#[from] ReleaseError),
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

pub fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> ServiceError {
    let path = path.to_path_buf();
    move |source| ServiceError::Io {
        action,
        path,
        source,
    }
}

/// The budget the service runs with (SVC-6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub memory_mib: u64,
    pub threads: u32,
}

pub async fn install(budget: Budget, admin: Option<&str>) -> Result<(), ServiceError> {
    platform::install(budget, admin).await
}

pub fn uninstall() -> Result<(), ServiceError> {
    platform::uninstall()
}

/// Waits until the service answers `GET /health` on its socket (SVC-7).
async fn wait_for_health(socket: &Path, log_command: &'static str) -> Result<(), ServiceError> {
    let deadline = tokio::time::Instant::now() + HEALTH_WAIT;
    loop {
        if answers_health(socket).await {
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(ServiceError::NotAnswering {
                socket: socket.to_path_buf(),
                log_command,
            });
        }
        tokio::time::sleep(HEALTH_POLL).await;
    }
}

/// Whether the service answers its health route yet. A refused or failed
/// connection means "not yet": the caller polls until its deadline and then
/// fails naming the socket and the log command.
async fn answers_health(socket: &Path) -> bool {
    let options = ConnectOptions {
        socket: Some(socket.to_path_buf()),
        ..ConnectOptions::default()
    };
    let Ok(mut client) = Client::connect(&options).await else {
        return false;
    };
    client.request_json("GET", "/health", None).await.is_ok()
}

/// Runs a system command and fails with its own words when it fails.
#[cfg(target_os = "linux")]
fn run_command(program: &str, arguments: &[&str]) -> Result<String, ServiceError> {
    let command = format!("{program} {}", arguments.join(" "));
    let output = std::process::Command::new(program)
        .args(arguments)
        .output()
        .map_err(|error| ServiceError::Command {
            command: command.clone(),
            detail: error.to_string(),
        })?;
    if !output.status.success() {
        return Err(ServiceError::Command {
            command,
            detail: format!(
                "{}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

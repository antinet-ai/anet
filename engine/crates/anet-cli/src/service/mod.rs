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
    #[error(
        "{cause}; undoing the steps already taken failed too, so these are left as they are: {left}"
    )]
    UndoFailed {
        cause: Box<ServiceError>,
        left: String,
    },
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

type UndoStep = Box<dyn FnOnce() -> Result<(), ServiceError>>;

/// The steps an install, update or uninstall has taken so far, each with
/// what puts it back, so a step that fails leaves the machine as it was
/// before the command ran (specs/0144, LCF-15).
#[derive(Default)]
pub struct UndoLog {
    steps: Vec<(String, UndoStep)>,
}

impl UndoLog {
    /// Notes a step just taken and how to put it back.
    pub fn taken(
        &mut self,
        step: impl Into<String>,
        undo: impl FnOnce() -> Result<(), ServiceError> + 'static,
    ) {
        self.steps.push((step.into(), Box::new(undo)));
    }

    /// Puts back every step taken, newest first, and returns the error
    /// that stopped the command, naming any step that could not be put
    /// back.
    pub fn undo(self, cause: ServiceError) -> ServiceError {
        let mut left = Vec::new();
        for (step, undo) in self.steps.into_iter().rev() {
            if let Err(error) = undo() {
                left.push(format!("{step} ({error})"));
            }
        }
        if left.is_empty() {
            cause
        } else {
            ServiceError::UndoFailed {
                cause: Box::new(cause),
                left: left.join("; "),
            }
        }
    }

    /// Runs `command` against this log, undoing its steps when it fails.
    /// The Linux install and uninstall run their steps through it.
    #[cfg(any(target_os = "linux", test))]
    pub fn run<T>(
        mut self,
        command: impl FnOnce(&mut Self) -> Result<T, ServiceError>,
    ) -> Result<T, ServiceError> {
        match command(&mut self) {
            Ok(value) => Ok(value),
            Err(cause) => Err(self.undo(cause)),
        }
    }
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

#[cfg(test)]
mod undo_tests {
    use super::{ServiceError, UndoLog};
    use std::sync::{Arc, Mutex};

    fn failure(text: &str) -> ServiceError {
        ServiceError::Command {
            command: text.to_string(),
            detail: "failed".to_string(),
        }
    }

    /// specs/0144, LCF-15: a failed step puts back every step before it,
    /// newest first, and names a step that could not be put back.
    #[test]
    fn a_failed_step_undoes_the_steps_before_it_newest_first() {
        let undone = Arc::new(Mutex::new(Vec::new()));
        let result: Result<(), ServiceError> = UndoLog::default().run(|log| {
            for step in ["account", "release", "unit"] {
                let undone = Arc::clone(&undone);
                log.taken(step, move || {
                    undone.lock().unwrap().push(step);
                    Ok(())
                });
            }
            Err(failure("systemctl enable"))
        });
        assert!(matches!(result, Err(ServiceError::Command { .. })));
        assert_eq!(*undone.lock().unwrap(), vec!["unit", "release", "account"]);

        let result: Result<(), ServiceError> = UndoLog::default().run(|log| {
            log.taken("links", || Err(failure("rm")));
            log.taken("unit", || Ok(()));
            Err(failure("systemctl enable"))
        });
        match result {
            Err(ServiceError::UndoFailed { cause, left }) => {
                assert!(matches!(*cause, ServiceError::Command { .. }));
                assert!(left.starts_with("links"), "{left}");
            }
            other => panic!("{other:?}"),
        }

        let kept = Arc::new(Mutex::new(false));
        let flag = Arc::clone(&kept);
        let value = UndoLog::default()
            .run(|log| {
                log.taken("unit", move || {
                    *flag.lock().unwrap() = true;
                    Ok(())
                });
                Ok(7)
            })
            .unwrap();
        assert_eq!(value, 7);
        assert!(!*kept.lock().unwrap());
    }
}

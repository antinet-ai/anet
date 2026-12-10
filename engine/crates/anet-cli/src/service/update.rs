//! `anet update` and `anet update rollback` (specs/0054, REL-6 to REL-8):
//! the installed engine checks a release with its own anchor, installs it,
//! points the service at it and keeps it only if it answers.

use super::platform::{
    LOG_COMMAND, current_release, point_at, prefix, require_administrator, require_installed,
    restart,
};
use super::{ServiceError, UndoLog};
use crate::release::{self, check_release, install_release, installed_releases};
use std::path::Path;

pub async fn update(folder: &Path) -> Result<(), ServiceError> {
    require_administrator("anet update")?;
    require_installed()?;
    require_installed_engine()?;
    let release = check_release(
        folder,
        &release::release_anchors()?,
        release::host_platform()?,
    )?;
    let prefix = prefix()?;
    let previous = current_release()?;
    let record_before = release::ReleaseState::read(&prefix)?;
    let copied = install_release(&release, &prefix)?;
    if !copied && previous == release.number {
        eprintln!("anet: release {previous} is already installed and running");
        return Ok(());
    }
    let mut undo = UndoLog::default();
    if copied {
        let number = release.number;
        undo.taken(format!("release {number}"), move || {
            release::take_back_install(&prefix, number, record_before).map_err(ServiceError::from)
        });
    }
    if let Err(cause) = switch(release.number, previous).await {
        return Err(after_failed_switch(cause, undo));
    }
    eprintln!(
        "anet: the service runs release {} (it ran {previous})",
        release.number
    );
    Ok(())
}

pub async fn rollback() -> Result<(), ServiceError> {
    require_administrator("anet update rollback")?;
    require_installed()?;
    let current = current_release()?;
    let target = installed_releases(&prefix()?)?
        .into_iter()
        .filter(|number| *number < current)
        .max()
        .ok_or(ServiceError::NothingToRollBackTo(current))?;
    switch(target, current).await?;
    eprintln!("anet: the service runs release {target} (it ran {current})");
    Ok(())
}

/// Points the service at `new` and restarts it; when it does not answer,
/// points it back at `previous` and restarts that (REL-7).
async fn switch(new: u64, previous: u64) -> Result<(), ServiceError> {
    point_at(new)?;
    let Err(cause) = restart().await else {
        return Ok(());
    };
    let reverted = match point_at(previous) {
        Ok(()) => restart().await,
        Err(error) => Err(error),
    };
    match reverted {
        Ok(()) => Err(ServiceError::UpdateReverted {
            new,
            previous,
            cause: Box::new(cause),
            log_command: LOG_COMMAND,
        }),
        Err(revert) => Err(ServiceError::RevertFailed {
            new,
            previous,
            cause: Box::new(cause),
            revert: Box::new(revert),
            log_command: LOG_COMMAND,
        }),
    }
}

/// A switch that pointed the service back at the release before takes
/// back what the update installed (specs/0144, LCF-15). One whose revert
/// failed may still point at the new release, so its folder stays.
fn after_failed_switch(cause: ServiceError, undo: UndoLog) -> ServiceError {
    match cause {
        ServiceError::UpdateReverted { .. } => undo.undo(cause),
        cause => cause,
    }
}

/// The trust in a new release comes from the release already installed,
/// so `anet update` must be that release's own executable (REL-6).
fn require_installed_engine() -> Result<(), ServiceError> {
    let installed = release::release_folder(&prefix()?, current_release()?);
    let running = release::running_release()?
        .ok_or_else(|| ServiceError::NotTheInstalledEngine(installed.clone()))?;
    let installed =
        std::fs::canonicalize(&installed).map_err(super::io_error("resolve", &installed))?;
    if running.folder != installed {
        return Err(ServiceError::NotTheInstalledEngine(installed));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ServiceError, UndoLog, after_failed_switch};
    use std::sync::{Arc, Mutex};

    fn failure() -> ServiceError {
        ServiceError::Command {
            command: "systemctl restart anet".to_string(),
            detail: "failed".to_string(),
        }
    }

    fn log_that_notes_its_undo(undone: &Arc<Mutex<bool>>) -> UndoLog {
        let mut undo = UndoLog::default();
        let undone = Arc::clone(undone);
        undo.taken("release 2", move || {
            *undone.lock().unwrap() = true;
            Ok(())
        });
        undo
    }

    /// specs/0144, LCF-15: an update the service was pointed back from
    /// takes back the release it installed.
    #[test]
    fn a_reverted_update_takes_back_the_release_it_installed() {
        let undone = Arc::new(Mutex::new(false));
        let reverted = ServiceError::UpdateReverted {
            new: 2,
            previous: 1,
            cause: Box::new(failure()),
            log_command: "journalctl -u anet",
        };
        let error = after_failed_switch(reverted, log_that_notes_its_undo(&undone));
        assert!(
            matches!(error, ServiceError::UpdateReverted { .. }),
            "{error}"
        );
        assert!(*undone.lock().unwrap());
    }

    /// One whose revert failed may still run the new release, so the
    /// release stays where it is.
    #[test]
    fn an_update_whose_revert_failed_keeps_the_release() {
        let undone = Arc::new(Mutex::new(false));
        let revert_failed = ServiceError::RevertFailed {
            new: 2,
            previous: 1,
            cause: Box::new(failure()),
            revert: Box::new(failure()),
            log_command: "journalctl -u anet",
        };
        let error = after_failed_switch(revert_failed, log_that_notes_its_undo(&undone));
        assert!(
            matches!(error, ServiceError::RevertFailed { .. }),
            "{error}"
        );
        assert!(!*undone.lock().unwrap());
    }
}

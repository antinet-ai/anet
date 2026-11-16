//! `anet update` and `anet update rollback` (specs/0054, REL-6 to REL-8):
//! the installed engine checks a release with its own anchor, installs it,
//! points the service at it and keeps it only if it answers.

use super::ServiceError;
use super::platform::{
    LOG_COMMAND, current_release, point_at, prefix, require_administrator, require_installed,
    restart,
};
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
    let previous = current_release()?;
    let copied = install_release(&release, &prefix()?)?;
    if !copied && previous == release.number {
        eprintln!("anet: release {previous} is already installed and running");
        return Ok(());
    }
    switch(release.number, previous).await?;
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

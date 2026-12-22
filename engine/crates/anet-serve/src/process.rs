//! The process a service runs in (specs/0156): the mark of its build, by
//! which a command tells whether a running service is its own, and the
//! request to stop it.

use crate::errors::ServeError;
use anet_trust::Sha256Digest;
use std::time::UNIX_EPOCH;

/// What a service reports about its process, and the way it is asked to
/// stop. The default is a service in a test, which has neither.
#[derive(Debug, Default)]
pub struct ServiceProcess {
    pub release: Option<u64>,
    pub build: String,
    /// Started by a command in the background, so a later build of anet may
    /// replace it without asking (CMD-14).
    pub background: bool,
    stop: tokio::sync::Notify,
}

impl ServiceProcess {
    pub fn of_this_process(release: Option<u64>) -> Result<Self, ServeError> {
        Ok(Self {
            release,
            build: build_mark()?,
            background: false,
            stop: tokio::sync::Notify::new(),
        })
    }

    pub(crate) fn in_background(&self) -> Self {
        Self {
            release: self.release,
            build: self.build.clone(),
            background: true,
            stop: tokio::sync::Notify::new(),
        }
    }

    /// Asks the service to stop. The request is kept until the service
    /// waits for it, so one made while it starts is not lost.
    pub fn ask_to_stop(&self) {
        self.stop.notify_one();
    }

    pub async fn asked_to_stop(&self) {
        self.stop.notified().await;
    }
}

/// A mark that is the same for two processes started from one executable
/// and changes when it is replaced or rebuilt: the digest of its resolved
/// path, size and modification time (CMD-14). It names no path to a caller.
pub fn build_mark() -> Result<String, ServeError> {
    let executable = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .map_err(ServeError::io("find", "this executable"))?;
    let metadata =
        std::fs::metadata(&executable).map_err(ServeError::io("inspect", &executable))?;
    let modified = metadata
        .modified()
        .map_err(ServeError::io("inspect", &executable))?
        .duration_since(UNIX_EPOCH)
        .map_err(|error| {
            ServeError::io("read the age of", &executable)(std::io::Error::other(error))
        })?;
    let identity = format!(
        "{}\n{}\n{}",
        executable.display(),
        metadata.len(),
        modified.as_nanos()
    );
    Ok(Sha256Digest::of_bytes(identity.as_bytes()).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mark_is_stable_and_names_no_path() {
        let mark = build_mark().unwrap();
        assert_eq!(mark, build_mark().unwrap());
        assert_eq!(mark.len(), 64, "{mark}");
        assert!(mark.chars().all(|c| c.is_ascii_hexdigit()), "{mark}");
    }

    #[tokio::test]
    async fn a_request_to_stop_made_before_anyone_waits_is_kept() {
        let process = ServiceProcess::default();
        process.ask_to_stop();
        tokio::time::timeout(std::time::Duration::from_secs(1), process.asked_to_stop())
            .await
            .expect("the request was lost");
    }
}

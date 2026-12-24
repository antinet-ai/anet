//! Language models in a worker process (specs/0028): a second engine
//! behind the boundary of SRV-20 whose models live in a child the service
//! starts, hands verified files to, supervises and records.

pub(crate) mod cap;
pub mod child;
pub mod lifetime;
mod priority;
pub mod protocol;
mod runtime;
mod supervisor;
pub(crate) mod transport;

pub use runtime::{WorkerEngine, WorkerModel, WorkerRuntime};
pub use supervisor::WorkerConfig;

/// How long the service waits for a new worker's answer, and a worker for
/// its service. Ten seconds refused workers that were only slow to start, and a
/// stopped service has sixty before the system ends it (specs/0028, WRK-17).
pub(crate) const GREETING_DEADLINE: std::time::Duration = std::time::Duration::from_secs(45);

/// Starts a worker so that nothing it runs can gain privileges, such as through a set-user-ID
/// file (specs/0031; specs/0088 NPC-8).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn forbid_new_privileges(command: &mut std::process::Command) {
    use std::os::unix::process::CommandExt;
    // SAFETY: the closure runs in the child between fork and exec and calls only prctl, which is
    // async-signal-safe.
    unsafe {
        command.pre_exec(|| {
            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

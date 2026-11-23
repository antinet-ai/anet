//! The privileged host helper (specs/0039): a root process that makes a
//! closed set of typed host changes for the engine's account and nothing
//! else. The engine's service is its only client; the vision worker reaches
//! it only through the service, which authorises and records each change.

pub mod apply;
pub mod change;
#[cfg(unix)]
pub mod client;
pub mod config;
#[cfg(unix)]
pub mod server;

pub use change::{HostAnswer, HostChange};
pub use config::HelperConfig;

/// Where the helper listens; its directory is root's and the engine's group's.
pub const SOCKET: &str = "/run/anet-host-helper/socket";
/// The site's choices, written by `anet service install --host-helper`.
pub const CONFIG: &str = "/etc/anet/host-helper.json";

#[derive(Debug, thiserror::Error)]
pub enum HelperError {
    /// The change is not one the helper makes, or not one the site allowed.
    #[error("{0}")]
    Refused(String),
    /// The configuration cannot be trusted or read.
    #[error("the host helper's configuration: {0}")]
    Config(String),
    /// The change was allowed but did not happen.
    #[error("{0}")]
    Failed(String),
    /// The helper could not be reached or answered out of form.
    #[error("the host helper: {0}")]
    Connection(String),
}

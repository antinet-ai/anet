//! What the service is started with (specs/0015). Everything else it needs
//! is in the access store's settings, which a ConfigureAdmin changes while
//! the engine runs.

use anet_trust::{SiteKey, TrustAnchor};
use std::num::NonZeroU32;
use std::path::PathBuf;

pub struct ServeConfig {
    /// The socket path (Unix) or pipe name (Windows). On Unix its parent
    /// directory must pass the protection checks of specs/0002.
    pub listener_path: PathBuf,
    pub store_root: PathBuf,
    pub access_directory: PathBuf,
    pub security_log_directory: PathBuf,
    pub site_key: SiteKey,
    /// The vendor's anchors; the site anchor is added from the access store
    /// when a site signing key exists (SRV-23).
    pub vendor_anchors: Vec<TrustAnchor>,
    /// The whole engine budget of specs/0004 for this process.
    pub memory_bytes: u64,
    pub threads: NonZeroU32,
}

//! What the service is started with (specs/0015). Everything else it needs
//! is in the access store's settings, which a ConfigureAdmin changes while
//! the engine runs.

use crate::decisions::TaskRegistry;
use crate::vision::VisionConfig;
use crate::worker::WorkerConfig;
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
    /// The decision records stream (specs/0009), already created by the
    /// product with the site key; without one the service serves no
    /// decision loop and the task and records routes answer 503 (VEN-9).
    pub records_directory: Option<PathBuf>,
    pub site_key: SiteKey,
    /// The vendor's anchors; the site anchor is added from the access store
    /// when a site signing key exists (SRV-23).
    pub vendor_anchors: Vec<TrustAnchor>,
    /// The whole engine budget of specs/0004 for this process.
    pub memory_bytes: u64,
    pub threads: NonZeroU32,
    /// Where the language models run: in this process when `None`, in a
    /// worker process started from the named executable otherwise
    /// (specs/0028, WRK-1).
    pub worker: Option<WorkerConfig>,
    /// The tasks the product registers (VEN-1), which the service never
    /// names itself (VEN-10).
    pub tasks: TaskRegistry,
    pub vision: Option<VisionConfig>,
}

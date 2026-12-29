//! What the service is started with (specs/0015). Everything else it needs
//! is in the access store's settings, which a ConfigureAdmin changes while
//! the engine runs.

use crate::decisions::TaskRegistry;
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
    /// The program that measures what a model takes, in a process of its
    /// own (specs/0191, MSR-8). Without one the service measures by itself,
    /// and a header the runtime does not survive ends it.
    pub measuring: Option<MeasuringProgram>,
    /// The tasks the product registers (VEN-1), which the service never
    /// names itself (VEN-10).
    pub tasks: TaskRegistry,
    /// The network listener over TLS, off unless the site configures it
    /// (specs/0035, NET-1).
    pub network: Option<NetworkConfig>,
    /// The personal site's loopback listener for desktop apps (specs/0147,
    /// TWI-7); `None` on an enterprise site.
    pub local_api: Option<std::net::SocketAddrV4>,
    /// The built console served at `/console/` (specs/0042, CON-1).
    pub console: Option<PathBuf>,
    /// The typed-decision runner executable (specs/0047, TSV-5); without it
    /// the typed models are listed but cannot be loaded.
    pub typed_runner: Option<PathBuf>,
    /// The NPU card worker and the cgroup directory each of its processes is capped under
    /// (specs/0088, NPC-8); without it a task whose model is compiled for a card cannot load.
    pub npu_card: Option<crate::npu_card::NpuCardConfig>,
    /// The Intel language-model worker and the cgroup directory each of its processes is capped
    /// under (specs/0100, ILM-4); without it a language model in OpenVINO IR cannot load.
    pub lm_worker: Option<crate::lm_worker::LmWorkerConfig>,
    /// The AMD NPU language-model worker and the cgroup directory each of its processes is capped
    /// under (specs/0107, NAB-6); without it a language model in the AMD NPU format cannot load.
    pub npu_lm_worker: Option<crate::lm_worker::LmWorkerConfig>,
    /// The group whose members may open the socket (Unix, specs/0053,
    /// SVC-9); without one the socket is the engine account's alone.
    pub socket_group: Option<String>,
    /// The serial port of the board chat models run on (specs/0073, DGW-4); without it the one
    /// ESP32-S3 plugged in over USB is found by its USB IDs.
    pub board_port: Option<String>,
    /// The signed release this executable was installed from (specs/0054,
    /// REL-9); `None` for a development build.
    pub release: Option<RunningRelease>,
}

/// A program and the arguments by which it measures one model and ends.
#[derive(Clone, Debug)]
pub struct MeasuringProgram {
    pub executable: PathBuf,
    pub arguments: Vec<std::ffi::OsString>,
}

impl MeasuringProgram {
    /// The program of this process, whose `main` hands the command to
    /// [`crate::measuring::run_measuring_process`].
    pub fn this_one() -> std::io::Result<Self> {
        // An update may put another release under the program's path while
        // this one runs, and Linux still finds the one that runs here.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let executable = PathBuf::from("/proc/self/exe");
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let executable = std::env::current_exe()?;
        Ok(Self {
            executable,
            arguments: vec![crate::measuring::MEASURE_COMMAND.into()],
        })
    }
}

/// A release's number and bundle digest, as `serve_started` records them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunningRelease {
    pub number: u64,
    pub digest: anet_trust::Sha256Digest,
}

/// An address, a PEM certificate chain and its PEM private key.
pub struct NetworkConfig {
    pub address: std::net::SocketAddr,
    pub certificate_chain: Vec<u8>,
    pub key: zeroize::Zeroizing<Vec<u8>>,
    /// The one client authority whose certificates identify bound programs
    /// (specs/0118, PCC-1), PEM.
    pub client_authority: Option<Vec<u8>>,
    /// The files the chain and key above were read from. With them, a
    /// running listener takes a replaced pair into use (specs/0119);
    /// without them it keeps what it started with.
    pub reload_from: Option<crate::certificate_reload::CertificateFiles>,
}

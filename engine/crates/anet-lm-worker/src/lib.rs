//! The language-model workers (specs/0100, specs/0107, specs/0108): which of a bundle's files each
//! runtime reads, the protocol loop every worker shares, and, with a runtime feature, the worker
//! itself: `runtime` builds `anet-lm-worker` against the engine/lm (Intel) runtime, `amd-npu`
//! builds `anet-npu-lm-worker` against the engine/npu-lm (AMD NPU) runtime. Each speaks
//! `anet-worker-protocol`.

pub mod files;
pub mod npu_lm_files;

#[cfg(target_os = "linux")]
pub mod backend;
#[cfg(target_os = "linux")]
pub mod link_folder;
#[cfg(target_os = "linux")]
pub mod worker;

#[cfg(all(feature = "runtime", target_os = "linux"))]
mod bridge;
#[cfg(all(feature = "runtime", target_os = "linux"))]
pub mod intel;

#[cfg(all(feature = "amd-npu", target_os = "linux"))]
pub mod npu_lm;
#[cfg(all(feature = "amd-npu", target_os = "linux"))]
mod npu_lm_bridge;

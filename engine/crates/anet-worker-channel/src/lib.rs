//! The private channel between the service and its workers, and the packets
//! that travel on it (specs/0028, WRK-2 and WRK-7; specs/0047, TSV-13): one
//! implementation for the service, its language-model worker, the
//! typed-decision runner and the NPU card worker (specs/0088).

pub mod framing;
#[cfg(any(target_os = "linux", target_os = "android"))]
pub mod sealed;
pub mod transport;

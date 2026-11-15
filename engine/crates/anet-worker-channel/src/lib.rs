//! The private channel between the service and its workers, and the packets
//! that travel on it (specs/0028, WRK-2 and WRK-7; specs/0047, TSV-13): one
//! implementation for the service, its language-model worker and the
//! typed-decision runner.

pub mod framing;
pub mod transport;

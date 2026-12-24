//! The process that keeps a connected program, for a product that holds the engine and for this
//! crate's tests. The service starts its own executable in this role instead.

use std::process::ExitCode;

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn main() -> ExitCode {
    anet_connections::run_program_keeper()
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn main() -> ExitCode {
    eprintln!("programs are connected on Linux and macOS only");
    ExitCode::FAILURE
}

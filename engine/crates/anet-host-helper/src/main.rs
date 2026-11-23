//! `anet-host-helper`: run as root by its own unit (specs/0039, HHL-1).

use anet_host_helper::HelperError;
#[cfg(unix)]
use anet_host_helper::{CONFIG, HelperConfig, SOCKET, apply::Programs};
#[cfg(unix)]
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-host-helper: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(unix)]
fn run() -> Result<(), HelperError> {
    if std::env::args().len() != 1 {
        return Err(HelperError::Config(format!(
            "anet-host-helper takes no arguments; it reads {CONFIG} and listens on {SOCKET}"
        )));
    }
    let config = HelperConfig::load(Path::new(CONFIG))?;
    let (engine_uid, engine_gid) = anet_host_helper::server::account(&config.engine_user)?;
    let listener = anet_host_helper::server::bind(Path::new(SOCKET), engine_gid)?;
    eprintln!(
        "anet-host-helper: serving {} on {SOCKET}",
        config.engine_user
    );
    anet_host_helper::server::serve(&listener, engine_uid, &config, &Programs::system())
}

#[cfg(not(unix))]
fn run() -> Result<(), HelperError> {
    Err(HelperError::Config(
        "the host helper runs on Linux only".to_string(),
    ))
}

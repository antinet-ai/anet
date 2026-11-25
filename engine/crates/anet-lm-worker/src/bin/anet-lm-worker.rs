//! The Intel language-model worker, started by `anet serve --lm-worker` (specs/0100 ILM-4).

#[cfg(target_os = "linux")]
fn main() -> std::process::ExitCode {
    match anet_lm_worker::worker::run::<anet_lm_worker::intel::IntelBackend>() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-lm-worker: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn main() -> std::process::ExitCode {
    eprintln!("anet-lm-worker: the Intel language worker is built for Linux only");
    std::process::ExitCode::FAILURE
}

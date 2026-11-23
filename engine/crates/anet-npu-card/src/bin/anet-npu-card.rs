//! The NPU card worker of `anet serve` (specs/0088). It takes no arguments: everything it needs
//! arrives on the private channel that is its standard input.

#[cfg(target_os = "linux")]
fn main() -> std::process::ExitCode {
    match anet_npu_card::worker::run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-npu-card: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn main() -> std::process::ExitCode {
    eprintln!("anet-npu-card: the card runtime is built for Linux only");
    std::process::ExitCode::FAILURE
}

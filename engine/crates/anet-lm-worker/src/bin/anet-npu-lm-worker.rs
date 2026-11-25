//! The AMD NPU language-model worker, started by `anet serve --npu-lm-worker` (specs/0107 NAB-6).

#[cfg(target_os = "linux")]
fn main() -> std::process::ExitCode {
    match anet_lm_worker::worker::run::<anet_lm_worker::npu_lm::NpuLmBackend>() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-npu-lm-worker: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn main() -> std::process::ExitCode {
    eprintln!("anet-npu-lm-worker: the AMD NPU language worker is built for Linux only");
    std::process::ExitCode::FAILURE
}

//! Language models on the Intel runtime (specs/0100 ILM-4): a language-model bundle whose entry is
//! OpenVINO IR runs in a worker the service starts for it from `--lm-worker`, capped in a cgroup of
//! its own, handed the sealed copies of the bundle's files, on the site's device. The worker
//! speaks the worker protocol, so the chat model of the NPU card serves it (`npu_card::chat`).

use crate::errors::ServeError;
#[cfg(any(target_os = "linux", target_os = "android"))]
use crate::npu_card::Launch;
#[cfg(any(target_os = "linux", target_os = "android"))]
use anet_trust::{ServeDevice, Sha256Digest};
use std::path::{Path, PathBuf};

#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) const INTEL_WORKER_LABEL: &str = "the Intel language worker";
/// How the chat routes name where such a model runs, in refusals.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) const INTEL_HOST: &str = "the Intel language worker";

const ENTRY_EXTENSION: &str = "xml";
const WEIGHTS_EXTENSION: &str = "bin";
const CONFIGURATION_FILE: &str = "config.json";
const MAX_CONFIGURATION_BYTES: u64 = 1024 * 1024;
/// The key-value cache is reserved at four bytes a value: the arm64 CPU plugin computes in f32
/// (specs/0083 finding), and no device keeps it wider.
const CACHE_BYTES_PER_VALUE: u64 = 4;

/// What `anet serve --lm-worker <file> --lm-cgroup <dir>` names.
#[derive(Debug, Clone)]
pub struct LmWorkerConfig {
    pub executable: PathBuf,
    /// The cgroup directory the site delegated to the engine's account; each worker gets a group
    /// of its own under it.
    pub cgroup_directory: PathBuf,
}

/// The configured worker and the SHA-256 of its executable, taken when the service starts and
/// recorded as the runtime of every model it runs.
#[derive(Debug, Clone)]
pub struct IntelWorkers {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    config: LmWorkerConfig,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) digest: Sha256Digest,
}

impl IntelWorkers {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn new(config: LmWorkerConfig) -> Result<Self, ServeError> {
        crate::worker::cap::check_configuration(Some(&config.cgroup_directory))?;
        let digest = crate::typed::runner::executable_digest(&config.executable)?;
        Ok(Self { config, digest })
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    pub fn new(config: LmWorkerConfig) -> Result<Self, ServeError> {
        Err(ServeError::WorkerConfig(format!(
            "the Intel language worker {} runs on Linux only",
            config.executable.display()
        )))
    }

    /// The worker computes on the CPU when the site's device is the CPU, so its cgroup holds it to
    /// the engine's thread budget.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn launch(&self, threads: u32) -> Launch<'_> {
        Launch {
            executable: &self.config.executable,
            cgroup_directory: &self.config.cgroup_directory,
            group_name: "anet-lm-worker",
            label: INTEL_WORKER_LABEL,
            cpu_cores: Some(f64::from(threads)),
            environment: &[],
        }
    }
}

/// The device the Intel runtime is asked for, from the site's setting.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn device_name(device: ServeDevice) -> &'static str {
    match device {
        ServeDevice::Cpu => "CPU",
        ServeDevice::Gpu => "GPU",
    }
}

/// The name the security log records the device by.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn logged_device(device: ServeDevice) -> &'static str {
    match device {
        ServeDevice::Cpu => "cpu",
        ServeDevice::Gpu => "gpu",
    }
}

/// A language-model bundle whose entry is OpenVINO IR runs on the Intel worker.
pub(crate) fn runs_on_intel(entry: &str) -> bool {
    Path::new(entry)
        .extension()
        .is_some_and(|extension| extension == ENTRY_EXTENSION)
}

/// ILM-4: what a load reserves: the weights twice (the sealed copy the worker maps and the
/// runtime's compiled copy) and the key-value cache at the site's context size, from the
/// configuration beside the entry in the store.
pub(crate) fn estimated_bytes(entry_path: &Path, context_tokens: u32) -> Result<u64, String> {
    let weights = entry_path.with_extension(WEIGHTS_EXTENSION);
    let weights_bytes = std::fs::metadata(&weights)
        .map_err(|error| format!("its weights {} cannot be read: {error}", weights.display()))?
        .len();
    let configuration_path = entry_path.with_file_name(CONFIGURATION_FILE);
    let configuration_bytes = std::fs::metadata(&configuration_path)
        .map_err(|error| format!("it has no readable {CONFIGURATION_FILE}: {error}"))?
        .len();
    if configuration_bytes > MAX_CONFIGURATION_BYTES {
        return Err(format!(
            "its {CONFIGURATION_FILE} is {configuration_bytes} bytes, above {MAX_CONFIGURATION_BYTES}"
        ));
    }
    let configuration: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&configuration_path)
            .map_err(|error| format!("its {CONFIGURATION_FILE} cannot be read: {error}"))?,
    )
    .map_err(|error| format!("its {CONFIGURATION_FILE} is not JSON: {error}"))?;
    let cache = cache_bytes(&configuration, context_tokens)?;
    weights_bytes
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(cache))
        .ok_or_else(|| "its estimate overflows".to_string())
}

fn cache_bytes(configuration: &serde_json::Value, context_tokens: u32) -> Result<u64, String> {
    let number = |key: &str| configuration.get(key).and_then(serde_json::Value::as_u64);
    let layers = number("num_hidden_layers")
        .ok_or_else(|| format!("its {CONFIGURATION_FILE} names no num_hidden_layers"))?;
    let attention_heads = number("num_attention_heads")
        .filter(|heads| *heads > 0)
        .ok_or_else(|| format!("its {CONFIGURATION_FILE} names no num_attention_heads"))?;
    let key_value_heads = number("num_key_value_heads").unwrap_or(attention_heads);
    let head_dimension = match number("head_dim") {
        Some(head_dimension) => head_dimension,
        None => {
            number("hidden_size")
                .ok_or_else(|| format!("its {CONFIGURATION_FILE} names no hidden_size"))?
                / attention_heads
        }
    };
    // A key and a value per layer, head and position.
    [
        layers,
        key_value_heads,
        head_dimension,
        2,
        u64::from(context_tokens),
        CACHE_BYTES_PER_VALUE,
    ]
    .into_iter()
    .try_fold(1u64, u64::checked_mul)
    .ok_or_else(|| "its cache estimate overflows".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_follows_the_configuration() {
        let qwen3 = serde_json::json!({
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_size": 1024,
        });
        assert_eq!(
            cache_bytes(&qwen3, 4096).unwrap(),
            28 * 8 * 128 * 2 * 4096 * 4
        );
        let without_head_dim = serde_json::json!({
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "hidden_size": 64,
        });
        assert_eq!(
            cache_bytes(&without_head_dim, 10).unwrap(),
            2 * 4 * 16 * 2 * 10 * 4
        );
        assert!(cache_bytes(&serde_json::json!({}), 10).is_err());
    }

    #[test]
    fn only_ir_entries_run_on_the_intel_worker() {
        assert!(runs_on_intel("openvino_model.xml"));
        assert!(!runs_on_intel("model.gguf"));
        assert!(!runs_on_intel("model.hef"));
    }
}

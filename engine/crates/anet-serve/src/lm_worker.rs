//! Language models in a language worker (specs/0100 ILM-4, specs/0107 NAB-6): a language-model
//! bundle whose entry is OpenVINO IR runs in the Intel worker `--lm-worker` names, one whose entry
//! is weights in the AMD NPU format (`.q4nx`) in the AMD NPU worker `--npu-lm-worker` names. The
//! service starts the worker per model, capped in a cgroup of its own, and hands it the sealed
//! copies of the bundle's files. Both workers speak the worker protocol, so the chat model of the
//! NPU card serves them (`npu_card::chat`).

use crate::errors::ServeError;
#[cfg(any(target_os = "linux", target_os = "android"))]
use crate::npu_card::Launch;
#[cfg(any(target_os = "linux", target_os = "android"))]
use anet_trust::{ServeDevice, Sha256Digest};
use std::path::{Path, PathBuf};

const CONFIGURATION_FILE: &str = "config.json";
const MAX_CONFIGURATION_BYTES: u64 = 1024 * 1024;
/// The key-value cache is reserved at four bytes a value: the arm64 CPU plugin computes in f32
/// (specs/0083 finding), and no device keeps it wider.
const CACHE_BYTES_PER_VALUE: u64 = 4;

/// The runtime a language worker drives, picked by the bundle's entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LanguageRuntime {
    /// OpenVINO IR on the Intel runtime (specs/0100), on the site's device.
    Intel,
    /// The AMD NPU format on the AMD NPU runtime (specs/0107), on the NPU.
    AmdNpu,
}

impl LanguageRuntime {
    /// The runtime of a language-model bundle whose entry is `entry`, when a worker runs it.
    pub(crate) fn of_entry(entry: &str) -> Option<Self> {
        match Path::new(entry).extension()?.to_str()? {
            "xml" => Some(Self::Intel),
            "q4nx" => Some(Self::AmdNpu),
            _ => None,
        }
    }

    /// How refusals and failures name the worker.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Intel => "the Intel language worker",
            Self::AmdNpu => "the AMD NPU language worker",
        }
    }

    /// Who a refusal of the model comes from, at the start of a sentence.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn refuser(self) -> &'static str {
        match self {
            Self::Intel => "The Intel language worker",
            Self::AmdNpu => "The AMD NPU language worker",
        }
    }

    /// The option of `anet serve` that names the worker.
    pub(crate) fn option(self) -> &'static str {
        match self {
            Self::Intel => "--lm-worker",
            Self::AmdNpu => "--npu-lm-worker",
        }
    }

    /// The model format, as refusals name it.
    pub(crate) fn format(self) -> &'static str {
        match self {
            Self::Intel => "OpenVINO IR",
            Self::AmdNpu => "the AMD NPU format",
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn group_name(self) -> &'static str {
        match self {
            Self::Intel => "anet-lm-worker",
            Self::AmdNpu => "anet-npu-lm-worker",
        }
    }

    /// The file holding the model's weights: the IR's `.bin` beside its `.xml`, or the entry.
    fn weights_path(self, entry_path: &Path) -> PathBuf {
        match self {
            Self::Intel => entry_path.with_extension("bin"),
            Self::AmdNpu => entry_path.to_path_buf(),
        }
    }
}

/// What `anet serve --lm-worker <file> --lm-cgroup <dir>` or `--npu-lm-worker <file>
/// --npu-lm-cgroup <dir>` names.
#[derive(Debug, Clone)]
pub struct LmWorkerConfig {
    pub executable: PathBuf,
    /// The cgroup directory the site delegated to the engine's account; each worker gets a group
    /// of its own under it.
    pub cgroup_directory: PathBuf,
}

/// The configured worker of one runtime and the SHA-256 of its executable, taken when the service
/// starts and recorded as the runtime of every model it runs.
#[derive(Debug, Clone)]
pub struct LanguageWorkers {
    pub(crate) runtime: LanguageRuntime,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    config: LmWorkerConfig,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) digest: Sha256Digest,
}

impl LanguageWorkers {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn new(runtime: LanguageRuntime, config: LmWorkerConfig) -> Result<Self, ServeError> {
        crate::worker::cap::check_configuration(Some(&config.cgroup_directory))?;
        let digest = crate::typed::runner::executable_digest(&config.executable)?;
        Ok(Self {
            runtime,
            config,
            digest,
        })
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    pub fn new(runtime: LanguageRuntime, config: LmWorkerConfig) -> Result<Self, ServeError> {
        Err(ServeError::WorkerConfig(format!(
            "{} {} runs on Linux only",
            runtime.label(),
            config.executable.display()
        )))
    }

    /// The worker's cgroup holds it to the engine's thread budget: the Intel worker computes on
    /// the CPU when the site's device is the CPU, and either runtime prepares its device's work
    /// there.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn launch(&self, threads: u32) -> Launch<'_> {
        Launch {
            executable: &self.config.executable,
            cgroup_directory: &self.config.cgroup_directory,
            group_name: self.runtime.group_name(),
            label: self.runtime.label(),
            cpu_cores: Some(f64::from(threads)),
            environment: &[],
        }
    }
}

/// The language workers the service was started with, one per runtime; without a runtime's
/// worker its models are refused naming the option.
#[derive(Debug, Clone, Default)]
pub struct LanguageWorkerSet {
    pub intel: Option<LanguageWorkers>,
    pub npu_lm: Option<LanguageWorkers>,
}

impl LanguageWorkerSet {
    pub(crate) fn get(&self, runtime: LanguageRuntime) -> Option<&LanguageWorkers> {
        match runtime {
            LanguageRuntime::Intel => self.intel.as_ref(),
            LanguageRuntime::AmdNpu => self.npu_lm.as_ref(),
        }
    }
}

/// The device the runtime is asked for, from the site's setting; the AMD NPU runtime runs only on
/// its NPU.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn device_name(runtime: LanguageRuntime, device: ServeDevice) -> &'static str {
    match (runtime, device) {
        (LanguageRuntime::AmdNpu, _) | (LanguageRuntime::Intel, ServeDevice::Npu) => "NPU",
        (LanguageRuntime::Intel, ServeDevice::Cpu) => "CPU",
        (LanguageRuntime::Intel, ServeDevice::Gpu) => "GPU",
    }
}

/// The name the security log records the device by.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn logged_device(runtime: LanguageRuntime, device: ServeDevice) -> &'static str {
    match (runtime, device) {
        (LanguageRuntime::AmdNpu, _) | (LanguageRuntime::Intel, ServeDevice::Npu) => "npu",
        (LanguageRuntime::Intel, ServeDevice::Cpu) => "cpu",
        (LanguageRuntime::Intel, ServeDevice::Gpu) => "gpu",
    }
}

/// ILM-4 and NAB-6: what a load reserves: the weights twice (the sealed copy the worker maps and
/// the runtime's own copy) and the key-value cache at the site's context size, from the
/// configuration beside the entry in the store.
pub(crate) fn estimated_bytes(
    runtime: LanguageRuntime,
    entry_path: &Path,
    context_tokens: u32,
) -> Result<u64, String> {
    let weights = runtime.weights_path(entry_path);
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

    /// specs/0107 NAB-6: the entry's extension picks the worker.
    #[test]
    fn the_entry_picks_the_worker() {
        assert_eq!(
            LanguageRuntime::of_entry("openvino_model.xml"),
            Some(LanguageRuntime::Intel)
        );
        assert_eq!(
            LanguageRuntime::of_entry("qwen3-0.6b.q4nx"),
            Some(LanguageRuntime::AmdNpu)
        );
        assert_eq!(LanguageRuntime::of_entry("model.gguf"), None);
        assert_eq!(LanguageRuntime::of_entry("model.hef"), None);
        assert_eq!(LanguageRuntime::of_entry("q4nx"), None);
        assert_eq!(LanguageRuntime::AmdNpu.option(), "--npu-lm-worker");
        assert_eq!(LanguageRuntime::Intel.option(), "--lm-worker");
    }

    /// NAB-6: an AMD NPU model reserves its weights file twice plus the cache from its
    /// configuration; an IR model its `.bin` twice.
    #[test]
    fn the_estimate_takes_each_runtime_s_weights() {
        let folder =
            std::env::temp_dir().join(format!("lm-worker-estimate-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("model.q4nx"), vec![0u8; 1000]).unwrap();
        std::fs::write(folder.join("model.xml"), vec![0u8; 10]).unwrap();
        std::fs::write(folder.join("model.bin"), vec![0u8; 300]).unwrap();
        std::fs::write(
            folder.join(CONFIGURATION_FILE),
            br#"{"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8}"#,
        )
        .unwrap();
        let cache = 2 * 2 * 8 * 2 * 16 * 4;
        assert_eq!(
            estimated_bytes(LanguageRuntime::AmdNpu, &folder.join("model.q4nx"), 16).unwrap(),
            2 * 1000 + cache
        );
        assert_eq!(
            estimated_bytes(LanguageRuntime::Intel, &folder.join("model.xml"), 16).unwrap(),
            2 * 300 + cache
        );
        std::fs::remove_file(folder.join(CONFIGURATION_FILE)).unwrap();
        let error =
            estimated_bytes(LanguageRuntime::AmdNpu, &folder.join("model.q4nx"), 16).unwrap_err();
        assert!(error.contains(CONFIGURATION_FILE), "{error}");
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn the_npu_runs_the_amd_runtime_and_the_intel_runtime_when_the_site_names_it() {
        assert_eq!(
            device_name(LanguageRuntime::AmdNpu, ServeDevice::Cpu),
            "NPU"
        );
        assert_eq!(device_name(LanguageRuntime::Intel, ServeDevice::Npu), "NPU");
        assert_eq!(device_name(LanguageRuntime::Intel, ServeDevice::Gpu), "GPU");
        assert_eq!(
            logged_device(LanguageRuntime::AmdNpu, ServeDevice::Gpu),
            "npu"
        );
    }
}

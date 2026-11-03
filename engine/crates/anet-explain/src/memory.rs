use crate::errors::MemoryError;
use crate::llm::Placement;
use std::path::Path;
use tracing::warn;

const ALL_LAYERS: u32 = u32::MAX;

pub(crate) struct ModelArchitecture {
    pub n_layers: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
}

pub(crate) struct GpuOffload {
    pub device_index: usize,
    pub gpu_layers: u32,
}

fn device_free(d: &llama_cpp_2::LlamaBackendDevice) -> u64 {
    let memory_free = d.memory_free as u64;
    let memory_total = d.memory_total as u64;

    if memory_free > memory_total {
        warn!("Detected more free memory on the device than the total memory of the device. This should not happen.");
    }

    memory_free.min(memory_total)
}

fn select_best_gpu() -> Option<llama_cpp_2::LlamaBackendDevice> {
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .filter(|d| {
            matches!(
                d.device_type,
                llama_cpp_2::LlamaBackendDeviceType::Gpu
                    | llama_cpp_2::LlamaBackendDeviceType::IntegratedGpu
            )
        })
        .max_by_key(|d| {
            let is_gpu = matches!(d.device_type, llama_cpp_2::LlamaBackendDeviceType::Gpu);
            (is_gpu, device_free(d))
        })
}

fn find_device(device_index: usize) -> Option<llama_cpp_2::LlamaBackendDevice> {
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .find(|d| d.index == device_index)
}

fn find_cpu_device() -> Option<llama_cpp_2::LlamaBackendDevice> {
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .find(|d| matches!(d.device_type, llama_cpp_2::LlamaBackendDeviceType::Cpu))
}

pub(crate) fn plan_gpu_offload(model_path: &Path) -> Result<GpuOffload, MemoryError> {
    let gpu = select_best_gpu().ok_or(MemoryError::NoGpuDevice)?;
    let model_bytes = std::fs::metadata(model_path)
        .map_err(|source| MemoryError::ModelFileUnreadable {
            path: model_path.display().to_string(),
            source,
        })?
        .len();
    let gpu_free = device_free(&gpu);

    if model_bytes > gpu_free {
        return Err(MemoryError::InsufficientGpuMemory {
            required_gb: model_bytes as f64 / 1e9,
            available_gb: gpu_free as f64 / 1e9,
        });
    }

    Ok(GpuOffload {
        device_index: gpu.index,
        gpu_layers: ALL_LAYERS,
    })
}

fn estimate_kv_cache_bytes(arch: &ModelArchitecture, n_ctx: u32) -> Result<u64, MemoryError> {
    // KV cache: 2 (K+V) * n_layers * n_ctx * n_head_kv * head_dim * 2 bytes (f16)
    let head_dim = arch
        .n_embd
        .checked_div(arch.n_head)
        .ok_or(MemoryError::InvalidArchitecture(
            "attention head count is 0".to_string(),
        ))? as u64;
    Ok(2 * arch.n_layers as u64 * n_ctx as u64 * arch.n_head_kv as u64 * head_dim * 2)
}

/// The memory a context takes from the engine budget (specs/0004, CAP-4):
/// the KV cache plus a bound on llama.cpp's compute buffer. The bound is
/// the logits of one micro-batch, which dominate, plus 32 floats per
/// embedding dimension per token for the activations and the attention
/// scores over the whole context. Calibrated on Qwen3 0.6B, where it gives
/// 489 MiB against 312.76 MiB measured at a context of 4096.
pub(crate) fn estimate_context_bytes(
    arch: &ModelArchitecture,
    n_ctx: u32,
    n_ubatch: u32,
    n_vocab: u32,
) -> Result<u64, MemoryError> {
    let kv_cache = estimate_kv_cache_bytes(arch, n_ctx)?;
    let per_token_floats =
        n_vocab as u64 + 32 * arch.n_embd as u64 + n_ctx as u64 * arch.n_head as u64;
    let compute = n_ubatch as u64 * 4 * per_token_floats;
    Ok(kv_cache + compute)
}

// --- Context planning ---

pub struct ContextPlan {
    pub n_ctx: u32,
    pub n_ubatch: u32,
}

/// Plan context parameters and check that the KV cache fits on the model's device.
pub(crate) fn plan_context(
    n_ctx: u32,
    placement: Placement,
    arch: &ModelArchitecture,
) -> Result<ContextPlan, MemoryError> {
    let n_ubatch = n_ctx.min(512);

    let available = match placement {
        Placement::Cpu => find_cpu_device()
            .map(|d| device_free(&d))
            .ok_or(MemoryError::NoCpuDevice)?,
        Placement::Gpu { device_index } => find_device(device_index)
            .map(|d| device_free(&d))
            .ok_or(MemoryError::GpuDeviceMissing(device_index))?,
    };

    let kv_estimate = estimate_kv_cache_bytes(arch, n_ctx)?;

    if kv_estimate > available {
        let max_n_ctx = (available * n_ctx as u64 / kv_estimate) as u32;
        return Err(MemoryError::InsufficientMemory {
            required_gb: kv_estimate as f64 / 1e9,
            available_gb: available as f64 / 1e9,
            suggestion: format!("reduce n_ctx to {max_n_ctx}"),
        });
    }

    Ok(ContextPlan { n_ctx, n_ubatch })
}

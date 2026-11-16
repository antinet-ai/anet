//! Where a model runs and what it takes there: the device placement of
//! specs/0004 and the estimate of specs/0022.

pub mod estimate;
pub mod shape;

pub use estimate::{
    context_memory, matmul_rank, model_memory, runtime_ubatch, with_margin, ContextMemory,
    LoadEstimate, ModelMemory, RepackCpu, MARGIN_PERCENT, RUNTIME_SWA_FULL,
};
pub use shape::ModelShape;

use crate::errors::MemoryError;
use crate::llm::Placement;
use tracing::warn;

const ALL_LAYERS: u32 = u32::MAX;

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

pub(crate) fn plan_gpu_offload(model_bytes: u64) -> Result<GpuOffload, MemoryError> {
    let gpu = select_best_gpu().ok_or(MemoryError::NoGpuDevice)?;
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

// --- Context planning ---

pub struct ContextPlan {
    pub n_ctx: u32,
    pub n_ubatch: u32,
}

/// Plans the context parameters and checks that its cache fits on the
/// model's device.
pub(crate) fn plan_context(
    n_ctx: u32,
    n_ubatch: u32,
    placement: Placement,
    shape: &ModelShape,
) -> Result<(ContextPlan, ContextMemory), MemoryError> {
    let memory = context_memory(shape, n_ctx, n_ubatch, 1, RUNTIME_SWA_FULL)?;

    let available = match placement {
        Placement::Cpu => find_cpu_device()
            .map(|d| device_free(&d))
            .ok_or(MemoryError::NoCpuDevice)?,
        Placement::Gpu { device_index } => find_device(device_index)
            .map(|d| device_free(&d))
            .ok_or(MemoryError::GpuDeviceMissing(device_index))?,
    };

    let cache = memory.cache();
    if cache > available {
        let max_n_ctx = (available * n_ctx as u64 / cache) as u32;
        return Err(MemoryError::InsufficientMemory {
            required_gb: cache as f64 / 1e9,
            available_gb: available as f64 / 1e9,
            suggestion: format!("reduce n_ctx to {max_n_ctx}"),
        });
    }

    Ok((ContextPlan { n_ctx, n_ubatch }, memory))
}

/// `plan_context` for a context whose sequences share one cache of `n_ctx`
/// cells (specs/0063, PCH-6): the cache is that of one sequence, and only
/// the recurrent state and the output buffer exist once per sequence.
pub(crate) fn plan_shared_context(
    n_ctx: u32,
    n_ubatch: u32,
    sequence_count: std::num::NonZeroU32,
    placement: Placement,
    shape: &ModelShape,
) -> Result<(ContextPlan, ContextMemory), MemoryError> {
    let (plan, one_sequence) = plan_context(n_ctx, n_ubatch, placement, shape)?;
    let sequences = u64::from(sequence_count.get());
    let memory = ContextMemory {
        kv: one_sequence.kv,
        recurrent: one_sequence
            .recurrent
            .checked_mul(sequences)
            .ok_or(MemoryError::SizeOverflow)?,
        compute: one_sequence.compute,
        output: one_sequence
            .output
            .checked_mul(sequences)
            .ok_or(MemoryError::SizeOverflow)?,
    };
    Ok((plan, memory))
}

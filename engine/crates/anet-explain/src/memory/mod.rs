//! Where a model runs and what it takes there: the device placement of
//! specs/0004, and the figures the runtime states for it (specs/0191).

mod build_facts;
pub mod estimate;
pub mod layout;
pub mod placement;
pub mod precision;
pub mod reservation;
pub mod serving;
pub mod shape;

pub use build_facts::RepackCpu;
pub use estimate::{
    context_memory, runtime_ubatch, with_margin, ContextMemory, ModelMemory, MARGIN_PERCENT,
};
pub use layout::{ContextLayout, Purpose, WindowCells};
pub use precision::{CacheChoice, CachePrecision, ModelKind, PrecisionReason};
pub use reservation::{
    projector_formula, projector_reservation, stored_projector_reservation, CpuLoad, CpuWeights,
    LoadReservation, WeightFiles,
};
pub use serving::{
    plan_serving_context, plan_serving_contexts, ContextUse, PlannedContext, ServingContext,
};
pub use shape::{HeaderFacts, ModelShape};

use crate::errors::{InitWorkerError, MemoryError};
use crate::llm::Placement;
use crate::measure::{account_of, between_measurements, WeightsPlace};
use tracing::warn;

/// `n_gpu_layers` for every layer on the GPU; expert weights kept on the
/// host are moved by the placement pattern instead (specs/0126).
pub(crate) const ALL_LAYERS_ON_GPU: u32 = u32::MAX;

/// The memory the device says is free. A driver that reports more than the
/// device has is believed only up to that.
fn device_free(device: &anet_lm::LmBackendDevice) -> u64 {
    let free = device.memory_free as u64;
    let total = device.memory_total as u64;
    if free > total {
        warn!(free, total, "A device reports more free memory than it has");
        return total;
    }
    free
}

pub(crate) fn select_best_gpu() -> Option<anet_lm::LmBackendDevice> {
    anet_lm::list_runtime_backend_devices()
        .into_iter()
        .filter(|d| {
            matches!(
                d.device_type,
                anet_lm::LmBackendDeviceType::Gpu | anet_lm::LmBackendDeviceType::IntegratedGpu
            )
        })
        .max_by_key(gpu_preference)
}

/// The backend name the runtime registers for NVIDIA GPUs.
const CUDA_BACKEND: &str = "CUDA";

/// Orders GPUs for `select_best_gpu` (specs/0085, CUD-2): a discrete GPU
/// first, then a CUDA device, then the most free memory. A CUDA build also
/// carries the Vulkan backend, which lists the same NVIDIA GPU a second time.
fn gpu_preference(d: &anet_lm::LmBackendDevice) -> (bool, bool, u64) {
    let is_discrete = matches!(d.device_type, anet_lm::LmBackendDeviceType::Gpu);
    let is_cuda = d.backend == CUDA_BACKEND;
    (is_discrete, is_cuda, device_free(d))
}

/// Whether a GPU's memory is the host's own RAM (an integrated GPU such as
/// a Jetson's). Metal reports Apple GPUs as discrete.
pub(crate) fn shares_host_memory(d: &anet_lm::LmBackendDevice) -> bool {
    matches!(d.device_type, anet_lm::LmBackendDeviceType::IntegratedGpu)
}

/// What a language model load on a GPU reserves of the engine's budget
/// (specs/0102, JET-5): the entry size for the host's share, and on a GPU
/// that shares the host's memory the copy on the device as well.
pub fn gpu_model_reservation(entry_bytes: u64, gpu_shares_host_memory: bool) -> u64 {
    if gpu_shares_host_memory {
        entry_bytes.saturating_mul(2)
    } else {
        entry_bytes
    }
}

fn find_device(device_index: usize) -> Option<anet_lm::LmBackendDevice> {
    anet_lm::list_runtime_backend_devices()
        .into_iter()
        .find(|d| d.index == device_index)
}

fn find_cpu_device() -> Option<anet_lm::LmBackendDevice> {
    anet_lm::list_runtime_backend_devices()
        .into_iter()
        .find(|d| matches!(d.device_type, anet_lm::LmBackendDeviceType::Cpu))
}

/// The oldest CUDA the driver must support for this build (specs/0106,
/// CRL-6), as the driver reports it (`1000 * major + 10 * minor`): CUDA
/// 13.0 for the CUDA 13 build, whose static runtime runs on any 13.x driver,
/// and 12.6 for the JetPack 6 build.
#[cfg(feature = "cuda")]
const MINIMUM_CUDA_DRIVER_VERSION: i32 = if cfg!(feature = "jetpack6") {
    12060
} else {
    13000
};

/// Refuses a driver older than `required` (specs/0106, CRL-6).
#[cfg(any(feature = "cuda", test))]
fn check_cuda_driver(found: i32, required: i32) -> Result<(), MemoryError> {
    if found >= required {
        return Ok(());
    }
    Err(MemoryError::CudaDriverTooOld {
        found_major: found / 1000,
        found_minor: (found % 1000) / 10,
        required_major: required / 1000,
        required_minor: (required % 1000) / 10,
    })
}

#[cfg(feature = "cuda")]
mod cuda_driver {
    // The driver API's version query; the CUDA build links libcuda.so.1 already
    // (specs/0085 CUD-4).
    unsafe extern "C" {
        fn cuDriverGetVersion(driver_version: *mut i32) -> i32;
    }

    pub(super) fn version() -> Result<i32, super::MemoryError> {
        let mut version = 0;
        // The call writes one int through a pointer to a live local.
        let status = unsafe { cuDriverGetVersion(&mut version) };
        if status != 0 {
            return Err(super::MemoryError::CudaDriverUnreadable(status));
        }
        Ok(version)
    }
}

/// Checks the driver before a load on a CUDA device; other backends and
/// builds without CUDA have nothing to check.
fn check_driver_for(gpu: &anet_lm::LmBackendDevice) -> Result<(), MemoryError> {
    if gpu.backend != CUDA_BACKEND {
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    {
        check_cuda_driver(cuda_driver::version()?, MINIMUM_CUDA_DRIVER_VERSION)
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(())
    }
}

/// Where a load on a card puts a model that fits there whole.
pub fn whole_card() -> Result<WeightsPlace, MemoryError> {
    let gpu = select_best_gpu().ok_or(MemoryError::NoGpuDevice)?;
    Ok(WeightsPlace::Gpu {
        device_index: gpu.index,
        host_expert_layers: 0,
    })
}

/// What the figures of a load on a GPU depend on besides its free memory.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GpuTraits {
    /// As the runtime names it.
    pub backend: String,
    pub shares_host_memory: bool,
    /// All its memory, used or not; 0 where it was not stated.
    #[serde(default)]
    pub total_bytes: u64,
}

/// The traits of the GPU loads go to, and none on a machine without one. It
/// is looked for once: the devices of a process do not change.
pub fn gpu_traits() -> Option<&'static GpuTraits> {
    static TRAITS: std::sync::LazyLock<Option<GpuTraits>> = std::sync::LazyLock::new(|| {
        std::sync::LazyLock::force(&crate::llm::LM_BACKEND);
        select_best_gpu().map(|gpu| GpuTraits {
            shares_host_memory: shares_host_memory(&gpu),
            total_bytes: gpu.memory_total as u64,
            backend: gpu.backend,
        })
    });
    TRAITS.as_ref()
}

/// The GPU a load goes to, after its driver is checked, with what the
/// placement needs to know about it.
pub(crate) fn gpu_card() -> Result<GpuCard, MemoryError> {
    let gpu = between_measurements(select_best_gpu).ok_or(MemoryError::NoGpuDevice)?;
    check_driver_for(&gpu)?;
    Ok(GpuCard {
        device_index: gpu.index,
        facts: placement::CardFacts {
            free_bytes: device_free(&gpu),
            shares_host_memory: shares_host_memory(&gpu),
        },
        backend: gpu.backend,
    })
}

pub(crate) struct GpuCard {
    pub device_index: usize,
    pub facts: placement::CardFacts,
    /// As the runtime names it.
    pub backend: String,
}

/// The discrete NVIDIA card a CUDA build would load language models on,
/// by its description, once its driver is checked; builds without CUDA
/// and machines without such a card have none (specs/0140, TBR-3). An
/// integrated GPU is never chosen here: it shares the host's memory and
/// the CPU path is the measured default for it.
pub fn usable_cuda_card() -> Result<Option<String>, MemoryError> {
    #[cfg(feature = "cuda")]
    {
        std::sync::LazyLock::force(&crate::llm::LM_BACKEND);
        let Some(gpu) = select_best_gpu() else {
            return Ok(None);
        };
        let discrete = matches!(gpu.device_type, anet_lm::LmBackendDeviceType::Gpu);
        if gpu.backend != CUDA_BACKEND || !discrete {
            return Ok(None);
        }
        check_driver_for(&gpu)?;
        Ok(Some(gpu.description))
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(None)
    }
}

/// What the device a model is placed on has free.
pub(crate) fn free_on(placement: Placement) -> Result<u64, MemoryError> {
    match placement {
        Placement::Cpu => find_cpu_device()
            .map(|d| device_free(&d))
            .ok_or(MemoryError::NoCpuDevice),
        Placement::Gpu { device_index } => between_measurements(|| find_device(device_index))
            .map(|d| device_free(&d))
            .ok_or(MemoryError::GpuDeviceMissing(device_index)),
    }
}

/// Refuses a context for which the runtime allocated more than was measured
/// and so reserved for it (specs/0191, MSR-6). Letting go of the context
/// gives back what it took.
pub(crate) fn check_as_measured(
    context: &mut anet_lm::context::LmContext<'_>,
    layout: &ContextLayout,
    measured: &ContextMemory,
) -> Result<(), InitWorkerError> {
    let (found, _) = account_of(context, layout);
    let found = ContextMemory::from(&found);
    let buffers = |memory: &ContextMemory| memory.total().saturating_sub(memory.beside_buffers);
    if buffers(&found) > buffers(measured) {
        return Err(InitWorkerError::NotAsMeasured {
            measured_bytes: buffers(measured),
            found_bytes: buffers(&found),
        });
    }
    Ok(())
}

/// Refuses a context of `n_ctx` tokens whose cache is larger than what the
/// model's device has free.
pub(crate) fn check_cache_fits(
    memory: &ContextMemory,
    n_ctx: u32,
    placement: Placement,
) -> Result<(), MemoryError> {
    let available = free_on(placement)?;
    let cache = memory.cache();
    if cache > available {
        let max_n_ctx = (available * n_ctx as u64 / cache) as u32;
        return Err(MemoryError::InsufficientMemory {
            required_bytes: cache,
            available_bytes: available,
            suggestion: format!("reduce n_ctx to {max_n_ctx}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::gpu_preference;
    use anet_lm::{LmBackendDevice, LmBackendDeviceType};

    fn device(
        index: usize,
        backend: &str,
        kind: LmBackendDeviceType,
        free: usize,
    ) -> LmBackendDevice {
        LmBackendDevice {
            index,
            name: format!("{backend}{index}"),
            description: "test device".to_string(),
            backend: backend.to_string(),
            memory_total: 16 << 30,
            memory_free: free,
            device_type: kind,
        }
    }

    fn preferred(devices: &[LmBackendDevice]) -> usize {
        devices
            .iter()
            .max_by_key(|d| gpu_preference(d))
            .map(|d| d.index)
            .expect("at least one device")
    }

    #[test]
    fn the_cuda_device_wins_over_the_same_gpu_through_vulkan() {
        let devices = [
            device(0, "Vulkan", LmBackendDeviceType::Gpu, 12 << 30),
            device(1, "CUDA", LmBackendDeviceType::Gpu, 11 << 30),
        ];
        assert_eq!(preferred(&devices), 1);
    }

    #[test]
    fn a_gpu_sharing_the_host_memory_reserves_the_device_copy_too() {
        assert_eq!(super::gpu_model_reservation(500 << 20, true), 1000 << 20);
        assert_eq!(super::gpu_model_reservation(u64::MAX, true), u64::MAX);
    }

    #[test]
    fn a_cuda_driver_older_than_the_build_is_refused_naming_both_versions() {
        assert!(super::check_cuda_driver(13020, 13000).is_ok());
        assert!(super::check_cuda_driver(13000, 13000).is_ok());
        let refused = super::check_cuda_driver(12080, 13000).unwrap_err();
        let text = refused.to_string();
        assert!(text.contains("12.8") && text.contains("13.0"), "{text}");
        assert!(super::check_cuda_driver(12060, 12060).is_ok());
        assert!(super::check_cuda_driver(12020, 12060).is_err());
    }

    #[test]
    fn a_discrete_gpu_reserves_the_entry_size() {
        assert_eq!(super::gpu_model_reservation(500 << 20, false), 500 << 20);
    }

    #[test]
    fn an_integrated_gpu_shares_the_host_memory_and_a_discrete_one_does_not() {
        let integrated = device(0, "CUDA", LmBackendDeviceType::IntegratedGpu, 8 << 30);
        let discrete = device(1, "CUDA", LmBackendDeviceType::Gpu, 8 << 30);
        assert!(super::shares_host_memory(&integrated));
        assert!(!super::shares_host_memory(&discrete));
    }

    #[test]
    fn a_discrete_gpu_wins_over_an_integrated_cuda_device() {
        let devices = [
            device(0, "CUDA", LmBackendDeviceType::IntegratedGpu, 15 << 30),
            device(1, "Vulkan", LmBackendDeviceType::Gpu, 4 << 30),
        ];
        assert_eq!(preferred(&devices), 1);
    }

    #[test]
    fn among_cuda_devices_the_most_free_memory_wins() {
        let devices = [
            device(0, "CUDA", LmBackendDeviceType::Gpu, 6 << 30),
            device(1, "CUDA", LmBackendDeviceType::Gpu, 10 << 30),
        ];
        assert_eq!(preferred(&devices), 1);
    }
}

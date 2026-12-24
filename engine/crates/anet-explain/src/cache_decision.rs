//! Decides once for a load how its cache is kept (specs/0173, KVC-8 and
//! KVC-9). On the CPU every process decides from the same figures; on a GPU
//! the process that plans the load does, from what the card has free.

use std::num::NonZeroU32;

use anet_trust::CachePrecisionSetting;

use crate::errors::{LoadModelError, MemoryError};
use crate::llm::{self, ComputeDevice, FlashAttention, ModelFiles};
use crate::memory::precision::{
    choose_among, need_for_full_precision, MeasuredKind, CPU_BACKEND, MEASURED_KINDS,
};
use crate::memory::{
    self, CacheChoice, CachePrecision, ContextUse, CpuLoad, LoadReservation, PrecisionReason,
    ServingContext,
};

/// What decides the precision besides the model and the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheRequest {
    pub setting: CachePrecisionSetting,
    pub context_tokens: u32,
    pub sequences: NonZeroU32,
    pub draft_tokens: u32,
    /// The memory for stored prefixes where the site set it, and nothing
    /// where it did not: that store takes what the load leaves.
    pub site_prefix_store_bytes: u64,
    /// The engine's whole budget, whatever other models hold of it.
    pub budget_bytes: u64,
}

impl CacheRequest {
    pub fn serving_context(&self, precision: CachePrecision) -> ServingContext {
        ServingContext {
            tokens: self.context_tokens,
            context_use: ContextUse::Chat {
                sequences: self.sequences,
                precision,
            },
        }
    }

    pub fn peak(&self, reservation: LoadReservation) -> u64 {
        reservation
            .with_drafts(self.draft_tokens)
            .peak(self.site_prefix_store_bytes)
    }

    fn fits_the_budget(&self, reservation: LoadReservation) -> bool {
        self.peak(reservation) <= self.budget_bytes
    }
}

/// The memory a load of a chat model takes at each precision it may have,
/// which its listing and a refusal state (KVC-11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheNeeds {
    pub full_bytes: u64,
    /// None for a model that keeps full precision whatever the setting says.
    pub eight_bit_bytes: Option<u64>,
}

impl CacheNeeds {
    pub fn at(&self, precision: CachePrecision) -> Option<u64> {
        match precision {
            CachePrecision::Full => Some(self.full_bytes),
            CachePrecision::EightBit => self.eight_bit_bytes,
        }
    }

    pub fn least(&self) -> u64 {
        self.eight_bit_bytes
            .map_or(self.full_bytes, |bytes| bytes.min(self.full_bytes))
    }
}

pub fn needs_on_cpu(load: &CpuLoad, request: &CacheRequest) -> Result<CacheNeeds, MemoryError> {
    let peak = |precision| -> Result<u64, MemoryError> {
        Ok(request.peak(load.reservation(request.serving_context(precision))?))
    };
    Ok(CacheNeeds {
        full_bytes: peak(CachePrecision::Full)?,
        eight_bit_bytes: match need_for_full_on_cpu(load) {
            Some(_) => None,
            None => Some(peak(CachePrecision::EightBit)?),
        },
    })
}

/// Whether a load the card refused in full precision would pass every
/// check with eight-bit cells.
pub fn fits_in_eight_bits(
    files: &dyn ModelFiles,
    device: ComputeDevice,
    request: &CacheRequest,
) -> Result<bool, LoadModelError> {
    let asked_for = CacheRequest {
        setting: CachePrecisionSetting::EightBit,
        ..*request
    };
    if decide_cache(files, device, &asked_for)?.precision == CachePrecision::Full {
        return Ok(false);
    }
    match device {
        ComputeDevice::Cpu { repack } => {
            let load = llm::plan_cpu_load(files, repack)?;
            let reservation =
                load.reservation(request.serving_context(CachePrecision::EightBit))?;
            Ok(request.fits_the_budget(reservation))
        }
        ComputeDevice::Gpu { .. } => {
            llm::fits_on_gpu_from_files(files, request, CachePrecision::EightBit)
        }
    }
}

/// What keeps a chat model in full precision on the CPU, if anything does.
pub fn need_for_full_on_cpu(load: &CpuLoad) -> Option<PrecisionReason> {
    need_for_full_precision(&load.shape, load.has_drafter, Some(CPU_BACKEND))
}

pub fn decide_on_cpu(load: &CpuLoad, request: &CacheRequest) -> Result<CacheChoice, MemoryError> {
    decide_on_cpu_among(MEASURED_KINDS, load, request)
}

fn decide_on_cpu_among(
    measured: &[MeasuredKind],
    load: &CpuLoad,
    request: &CacheRequest,
) -> Result<CacheChoice, MemoryError> {
    choose_among(
        measured,
        request.setting,
        load.kind(),
        need_for_full_on_cpu(load),
        |precision| {
            let reservation = load.reservation(request.serving_context(precision))?;
            Ok(request.fits_the_budget(reservation))
        },
    )
}

/// The decision for verified files on `device`, before any weight is read.
pub fn decide_cache(
    files: &dyn ModelFiles,
    device: ComputeDevice,
    request: &CacheRequest,
) -> Result<CacheChoice, LoadModelError> {
    match device {
        ComputeDevice::Cpu { repack } => {
            let load = llm::plan_cpu_load(files, repack)?;
            Ok(decide_on_cpu(&load, request)?)
        }
        ComputeDevice::Gpu { .. } => llm::decide_cache_on_gpu(files, request),
    }
}

/// Refuses a load whose weights and cache together are more than the card
/// has free, before a weight is read (KVC-8).
pub fn check_card(
    files: &dyn ModelFiles,
    request: &CacheRequest,
    precision: CachePrecision,
) -> Result<(), LoadModelError> {
    let serving = request.serving_context(precision);
    match card_shortfall(&llm::plan_on_card(files, serving)?, serving)? {
        Some(shortfall) => Err(shortfall.into()),
        None => Ok(()),
    }
}

fn card_shortfall(
    plan: &llm::GpuPlan,
    serving: ServingContext,
) -> Result<Option<MemoryError>, MemoryError> {
    let context =
        memory::plan_serving_context(&plan.shape, serving, FlashAttention::ChosenByRuntime)?;
    let needed = plan
        .card_weight_bytes
        .saturating_add(context.memory.cache());
    Ok(
        (needed > plan.card_free_bytes).then_some(MemoryError::InsufficientGpuMemory {
            required_gb: needed as f64 / 1e9,
            available_gb: plan.card_free_bytes as f64 / 1e9,
        }),
    )
}

/// Whether a load that would be planned as `planned` passes the checks of
/// the card and the budget.
pub(crate) fn fits_on_gpu(
    planned: Result<llm::GpuPlan, LoadModelError>,
    request: &CacheRequest,
    precision: CachePrecision,
) -> Result<bool, LoadModelError> {
    let plan = match planned {
        Ok(plan) => plan,
        Err(LoadModelError::Memory(
            MemoryError::InsufficientGpuMemory { .. }
            | MemoryError::CardTooSmallForNonExperts { .. },
        )) => return Ok(false),
        Err(error) => return Err(error),
    };
    let serving = request.serving_context(precision);
    if card_shortfall(&plan, serving)?.is_some() {
        return Ok(false);
    }
    let reservation = LoadReservation::of(
        &plan.shape,
        plan.model_bytes,
        plan.kept_model_bytes,
        serving,
        FlashAttention::ChosenByRuntime,
    )?;
    Ok(request.fits_the_budget(reservation))
}

#[cfg(test)]
#[path = "cache_decision_tests.rs"]
mod tests;

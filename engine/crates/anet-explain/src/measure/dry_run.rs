//! The runtime's own account of what a model and its contexts take: it sets
//! them up as for a load, plans every graph, and allocates none of the
//! buffers (specs/0191, MSR-1 to MSR-4).

use std::ptr::NonNull;

use anet_lm::context::LmContext;
use anet_lm::model::params::LmModelParams;
use anet_lm::model::{LmModel, ModelHeader};
use anet_lm_sys as runtime;

use super::{
    CellStorage, ContextPair, ContextSettings, MeasureError, MeasuredContext, MeasuredModel,
    MeasuredPair, Measurement, Purpose, Question, WeightsMemory, WeightsPlace, Which,
};
use crate::context_facts::{CellFacts, ContextFacts};
use crate::llm::LM_BACKEND;
use crate::memory::placement::host_expert_pattern;
use crate::memory::ALL_LAYERS_ON_GPU;

/// The buffer type of weights the processor's kernels have rearranged.
const REPACKED_BUFFER: &str = "CPU_REPACK";

/// Measures in this process. A header the runtime does not survive ends it,
/// so a service asks a process of its own (MSR-8).
pub fn measure(question: &Question) -> Result<Measurement, MeasureError> {
    if question.contexts.is_empty() {
        return Err(MeasureError::NoContext);
    }
    let (model, beside_model) = growth(|| without_weights(&question.model, Which::Model))?;
    let (drafter, beside_drafter) = match &question.drafter {
        Some(drafter) => {
            let (drafter, beside) = growth(|| without_weights(drafter, Which::Drafter))?;
            (Some(drafter), beside)
        }
        None => (None, 0),
    };
    let pairs = question
        .contexts
        .iter()
        .map(|pair| measure_pair(&model, drafter.as_ref(), pair))
        .collect::<Result<Vec<_>, _>>()?;
    let largest = |of: fn(&PairInUse) -> u64| pairs.iter().map(of).max().unwrap_or(0);
    let weights = WeightsMemory {
        beside_buffers: beside_model.saturating_add(largest(|pair| pair.beside_target)),
        ..pairs[0].weights
    };
    let drafter_weights = pairs
        .iter()
        .find_map(|pair| pair.drafter_weights)
        .map(|weights| WeightsMemory {
            beside_buffers: beside_drafter.saturating_add(largest(|pair| pair.beside_drafter)),
            ..weights
        });
    Ok(Measurement {
        weights,
        drafter_weights,
        contexts: pairs.iter().map(|pair| pair.measured).collect(),
    })
}

/// What `make` returns, and by how much it added to what the process
/// has allocated.
fn growth<T>(make: impl FnOnce() -> Result<T, MeasureError>) -> Result<(T, u64), MeasureError> {
    let before = heap_bytes()?;
    let made = make()?;
    Ok((made, heap_bytes()?.saturating_sub(before)))
}

fn heap_bytes() -> Result<u64, MeasureError> {
    anet_host::heap_in_use_bytes().map_err(|error| MeasureError::Process(error.to_string()))
}

fn refused(which: Which) -> impl Fn(String) -> MeasureError {
    move |reason| MeasureError::Refused { which, reason }
}

fn without_weights(model: &MeasuredModel, which: Which) -> Result<LmModel, MeasureError> {
    let refused = refused(which);
    let headers: Vec<ModelHeader<'_>> = model
        .parts
        .iter()
        .map(|part| ModelHeader {
            bytes: &part.bytes,
            file_bytes: part.file_bytes,
        })
        .collect();
    let parameters = LmModelParams::default().with_no_alloc(true);
    let loaded = match model.place {
        WeightsPlace::Cpu { repack } => {
            let parameters = parameters
                .with_devices(&[])
                .map_err(|error| refused(error.to_string()))?
                .with_n_gpu_layers(0)
                .with_use_extra_bufts(repack);
            LmModel::load_from_headers(&LM_BACKEND, &headers, &parameters)
        }
        WeightsPlace::Gpu {
            device_index,
            host_expert_layers,
        } => {
            // Borrowed by the parameters until the call returns.
            let pattern = (host_expert_layers > 0).then(|| host_expert_pattern(host_expert_layers));
            let mut parameters = std::pin::pin!(parameters
                .with_devices(&[device_index])
                .map_err(|error| refused(error.to_string()))?
                .with_n_gpu_layers(ALL_LAYERS_ON_GPU));
            if let Some(pattern) = &pattern {
                parameters.as_mut().add_cpu_buft_override(pattern);
            }
            LmModel::load_from_headers(&LM_BACKEND, &headers, &parameters)
        }
    };
    loaded.map_err(|error| refused(error.to_string()))
}

/// One pair as it stood while both contexts were open.
struct PairInUse {
    measured: MeasuredPair,
    weights: WeightsMemory,
    drafter_weights: Option<WeightsMemory>,
    beside_target: u64,
    beside_drafter: u64,
}

fn measure_pair(
    model: &LmModel,
    drafter: Option<&LmModel>,
    pair: &ContextPair,
) -> Result<PairInUse, MeasureError> {
    let (mut target, beside_target) = growth(|| {
        model
            .new_context(&LM_BACKEND, pair.target.parameters())
            .map_err(|error| refused(Which::Context)(error.to_string()))
    })?;
    let Some(drafter_settings) = &pair.drafter else {
        let (context, weights) = account_of(&mut target, &pair.target);
        return Ok(PairInUse {
            measured: MeasuredPair {
                target: context,
                drafter: None,
            },
            weights,
            drafter_weights: None,
            beside_target,
            beside_drafter: 0,
        });
    };
    let drafter = drafter.ok_or(MeasureError::NoDrafter)?;
    let (mut beside, beside_drafter) =
        growth(|| ContextBeside::new(drafter, &target, &pair.target, drafter_settings))?;
    let (drafter_context, drafter_weights) = account_of(&mut beside.context, drafter_settings);
    let (context, weights) = account_of(&mut target, &pair.target);
    Ok(PairInUse {
        measured: MeasuredPair {
            target: context,
            drafter: Some(drafter_context),
        },
        weights,
        drafter_weights: Some(drafter_weights),
        beside_target,
        beside_drafter,
    })
}

/// A drafter's context beside its target's, and for a block drafter what
/// makes the target hand its layers over.
struct ContextBeside<'model> {
    driver: Option<NonNull<runtime::lm_ext_block_drafter>>,
    context: LmContext<'model>,
}

impl<'model> ContextBeside<'model> {
    fn new(
        drafter: &'model LmModel,
        target: &LmContext<'_>,
        target_settings: &ContextSettings,
        settings: &ContextSettings,
    ) -> Result<Self, MeasureError> {
        let refused = refused(Which::DrafterContext);
        let Purpose::BlockDrafts {
            block_size,
            anchor_first,
        } = settings.purpose
        else {
            let context = drafter
                .new_context(&LM_BACKEND, settings.parameters())
                .map_err(|error| refused(error.to_string()))?;
            return Ok(Self {
                driver: None,
                context,
            });
        };
        let block_size = i32::try_from(block_size)
            .map_err(|_| refused("its block size is out of range".to_string()))?;
        // SAFETY: the caller drops this value before the target's context.
        let parameters = unsafe { settings.parameters().with_ctx_other(target.as_ptr()) };
        let context = drafter
            .new_context(&LM_BACKEND, parameters)
            .map_err(|error| refused(error.to_string()))?;
        // SAFETY: both contexts are alive, and `drop` frees the driver
        // before either.
        let driver = unsafe {
            runtime::lm_ext_block_drafter_init(
                target.as_ptr(),
                context.as_ptr(),
                target_settings.sequences.get(),
                block_size,
                anchor_first,
            )
        };
        let driver = NonNull::new(driver)
            .ok_or_else(|| refused("the runtime could not start the block drafter".to_string()))?;
        Ok(Self {
            driver: Some(driver),
            context,
        })
    }
}

impl Drop for ContextBeside<'_> {
    fn drop(&mut self) {
        if let Some(driver) = self.driver {
            // SAFETY: it was made by the runtime and is freed once, here.
            unsafe { runtime::lm_ext_block_drafter_free(driver.as_ptr()) };
        }
    }
}

fn account_of(
    context: &mut LmContext<'_>,
    settings: &ContextSettings,
) -> (MeasuredContext, WeightsMemory) {
    // First, because it plans the graphs again where a drafter changed what
    // the context hands over.
    let output = context.output_bytes(i32::try_from(settings.output_rows).unwrap_or(i32::MAX));
    let facts = ContextFacts::of(context);
    let mut measured = MeasuredContext {
        cache: Default::default(),
        state: Default::default(),
        compute: Default::default(),
        output,
        work: context.work_bytes(),
        window_tokens: facts.window_tokens,
        cells: storage_of(facts.cells),
        flash_attention: facts.flash_attention,
    };
    let mut weights = WeightsMemory::default();
    for part in context.memory_parts() {
        measured.cache.add(part.in_host_memory, part.cache_bytes);
        measured.state.add(part.in_host_memory, part.state_bytes);
        measured
            .compute
            .add(part.in_host_memory, part.compute_bytes);
        weights.sides.add(part.in_host_memory, part.model_bytes);
        if part.buffer_type == REPACKED_BUFFER {
            weights.repacked = part.model_bytes;
        }
    }
    (measured, weights)
}

fn storage_of(cells: CellFacts) -> CellStorage {
    match cells {
        CellFacts::None => CellStorage::None,
        CellFacts::Undescribed => CellStorage::Undescribed,
        CellFacts::Alike { values: None, .. } => CellStorage::KeysOnly,
        CellFacts::Alike { rotated, .. } => CellStorage::KeysAndValues { rotated },
    }
}

#[cfg(test)]
#[path = "dry_run_tests.rs"]
mod tests;

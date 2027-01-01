//! The runtime's own account of what a model and its contexts take: it sets
//! them up as for a load, plans every graph, and allocates none of the
//! buffers (specs/0191, MSR-1 to MSR-4).

use std::ptr::NonNull;

use anet_lm::context::params::LmContextParams;
use anet_lm::context::LmContext;
use anet_lm::model::params::LmModelParams;
use anet_lm::model::{LmModel, ModelHeader};
use anet_lm_sys as runtime;

use super::{
    CellStorage, ContextPair, MeasureError, MeasuredContext, MeasuredModel, MeasuredPair,
    Measurement, Question, WeightsMemory, WeightsPlace, Which,
};
use crate::context_facts::{CellFacts, ContextFacts};
use crate::llm::LM_BACKEND;
use crate::memory::placement::host_expert_pattern;
use crate::memory::{ContextLayout, Purpose, ALL_LAYERS_ON_GPU};

/// Where the runtime refused without a word.
const NOT_SET_UP: &str = "it could not be set up from its header";

/// The runtime leads its reason for refusing a model with this.
const LOAD_ERROR_LEAD: &str = "error loading model: ";

/// Runs `set_up`, and says in the runtime's own words why it failed where
/// it did: the first error it logged, which the later ones only repeat.
fn with_the_runtimes_reason<T, E>(set_up: impl FnOnce() -> Result<T, E>) -> Result<T, String> {
    let (made, errors) = anet_lm::errors_logged_while(set_up);
    made.map_err(|_| match errors.first() {
        Some(first) => first
            .strip_prefix(LOAD_ERROR_LEAD)
            .unwrap_or(first)
            .to_string(),
        None => NOT_SET_UP.to_string(),
    })
}

/// The buffer type of weights the processor's kernels have rearranged.
const REPACKED_BUFFER: &str = "CPU_REPACK";

/// Measures in this process. A header the runtime does not survive ends it,
/// so a service asks a process of its own (MSR-8).
pub fn measure(question: &Question) -> Result<Measurement, MeasureError> {
    if question.contexts.is_empty() {
        return Err(MeasureError::NoContext);
    }
    let model = without_weights(&question.model, Which::Model)?;
    check_answers_word_by_word(&model)?;
    let drafter = question
        .drafter
        .as_ref()
        .map(|drafter| without_weights(drafter, Which::Drafter))
        .transpose()?;
    let pairs = question
        .contexts
        .iter()
        .map(|pair| {
            Computing {
                threads: i32::try_from(question.threads).unwrap_or(i32::MAX),
                on_gpu: matches!(question.model.place, WeightsPlace::Gpu { .. }),
            }
            .measure_pair(&model, drafter.as_ref(), pair)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Measurement {
        weights: pairs[0].weights,
        drafter_weights: pairs.iter().find_map(|pair| pair.drafter_weights),
        contexts: pairs.iter().map(|pair| pair.measured).collect(),
    })
}

fn refused(which: Which) -> impl Fn(String) -> MeasureError {
    move |reason| MeasureError::Refused { which, reason }
}

fn without_weights(model: &MeasuredModel, which: Which) -> Result<LmModel, MeasureError> {
    let refused = refused(which);
    let headers: Vec<ModelHeader<'_>> = model
        .files
        .iter()
        .map(|file| ModelHeader {
            bytes: file.bytes(),
            file_bytes: file.file_bytes(),
        })
        .collect();
    let parameters = LmModelParams::default().with_no_alloc(true);
    match model.place {
        WeightsPlace::Cpu { repack } => {
            let parameters = parameters
                .with_devices(&[])
                .map_err(|error| refused(error.to_string()))?
                .with_n_gpu_layers(0)
                .with_use_extra_bufts(repack);
            with_the_runtimes_reason(|| {
                LmModel::load_from_headers(&LM_BACKEND, &headers, &parameters)
            })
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
            with_the_runtimes_reason(|| {
                LmModel::load_from_headers(&LM_BACKEND, &headers, &parameters)
            })
        }
    }
    .map_err(refused)
}

/// Refuses a model the runtime sets up and the engine cannot answer with:
/// it hands a model a text and takes one token after another from it, which
/// for these ends the process or gives words that only look like an answer
/// (found with the small models of specs/0192, FAM-7).
fn check_answers_word_by_word(model: &LmModel) -> Result<(), MeasureError> {
    let runtime_model = model.as_ptr();
    // SAFETY: the model is alive, and the calls only read it.
    let (encodes, decodes, is_diffusion) = unsafe {
        (
            runtime::lm_model_has_encoder(runtime_model),
            runtime::lm_model_has_decoder(runtime_model),
            runtime::lm_model_is_diffusion(runtime_model),
        )
    };
    let reason = if encodes && decodes {
        "it reads a text with an encoder of its own before it writes, which anet does not do"
    } else if is_diffusion {
        "it writes its whole answer at once by diffusion, which anet does not do"
    } else {
        return Ok(());
    };
    Err(refused(Which::Model)(reason.to_string()))
}

/// One pair as it stood while both contexts were open.
struct PairInUse {
    measured: MeasuredPair,
    weights: WeightsMemory,
    drafter_weights: Option<WeightsMemory>,
}

/// What a context's parameters need besides its layout.
#[derive(Clone, Copy)]
struct Computing {
    threads: i32,
    on_gpu: bool,
}

impl Computing {
    fn parameters(self, layout: &ContextLayout) -> LmContextParams {
        layout.parameters(self.threads, self.on_gpu)
    }

    fn measure_pair(
        self,
        model: &LmModel,
        drafter: Option<&LmModel>,
        pair: &ContextPair,
    ) -> Result<PairInUse, MeasureError> {
        let mut target = with_the_runtimes_reason(|| {
            model.new_context(&LM_BACKEND, self.parameters(&pair.target))
        })
        .map_err(refused(Which::Context))?;
        let beside = match &pair.drafter {
            None => None,
            Some(layout) => {
                let drafter = drafter.ok_or(MeasureError::NoDrafter)?;
                let mut beside = ContextBeside::new(self, drafter, &target, &pair.target, layout)?;
                let account = account_of(&mut beside.context, layout);
                Some((beside, account))
            }
        };
        // After the drafter's, which may change what the target hands over.
        let (context, weights) = account_of(&mut target, &pair.target);
        let of_drafter = beside.as_ref().map(|(_, account)| *account);
        Ok(PairInUse {
            measured: MeasuredPair {
                target: context,
                drafter: of_drafter.map(|(context, _)| context),
            },
            weights,
            drafter_weights: of_drafter.map(|(_, weights)| weights),
        })
    }
}

/// A drafter's context beside its target's, and for a block drafter what
/// makes the target hand its layers over.
struct ContextBeside<'model> {
    driver: Option<NonNull<runtime::lm_ext_block_drafter>>,
    context: LmContext<'model>,
}

impl<'model> ContextBeside<'model> {
    fn new(
        computing: Computing,
        drafter: &'model LmModel,
        target: &LmContext<'_>,
        target_settings: &ContextLayout,
        settings: &ContextLayout,
    ) -> Result<Self, MeasureError> {
        let refused = refused(Which::DrafterContext);
        let Purpose::BlockDrafts {
            block_size,
            anchor_first,
        } = settings.purpose
        else {
            let context = with_the_runtimes_reason(|| {
                drafter.new_context(&LM_BACKEND, computing.parameters(settings))
            })
            .map_err(refused)?;
            return Ok(Self {
                driver: None,
                context,
            });
        };
        let block_size = i32::try_from(block_size)
            .map_err(|_| refused("its block size is out of range".to_string()))?;
        // SAFETY: the caller drops this value before the target's context.
        let parameters = unsafe {
            computing
                .parameters(settings)
                .with_ctx_other(target.as_ptr())
        };
        let context = with_the_runtimes_reason(|| drafter.new_context(&LM_BACKEND, parameters))
            .map_err(&refused)?;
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

pub(crate) fn account_of(
    context: &mut LmContext<'_>,
    layout: &ContextLayout,
) -> (MeasuredContext, WeightsMemory) {
    // First, because it plans the graphs again where a drafter changed what
    // the context hands over.
    let output = context.output_bytes(i32::try_from(layout.output_rows).unwrap_or(i32::MAX));
    let facts = ContextFacts::of(context);
    let mut measured = MeasuredContext {
        cache: Default::default(),
        state: Default::default(),
        compute: Default::default(),
        output,
        work: context.work_bytes(),
        beside_buffers: context.host_bytes(),
        window_tokens: facts.window_tokens,
        cells: storage_of(facts.cells),
        flash_attention: facts.flash_attention,
        cuts_tokens: facts.cuts_tokens,
        kept_states: facts.kept_states,
    };
    let mut weights = WeightsMemory {
        beside_buffers: context.model.host_bytes(),
        ..WeightsMemory::default()
    };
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

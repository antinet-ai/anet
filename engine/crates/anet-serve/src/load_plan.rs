//! What a load of a chat model holds of the engine's memory, planned from
//! its verified files before a weight is read, for the engine in this
//! process and for the one in a worker (specs/0162, MST-2; specs/0173,
//! KVC-9).

use crate::engine::ModelInfo;
use crate::errors::ServeError;
use crate::fit::LoadSettings;
use crate::worker::protocol::{WireEngineSettings, prefix_store_megabytes_for};
use anet_explain::EngineBudget;
use anet_explain::cache_decision::{CacheRequest, check_card, decide_cache, fits_in_eight_bits};
use anet_explain::errors::{LoadModelError, MemoryError};
use anet_explain::llm::{ComputeDevice, ContextUse, LoadReservation, ModelFiles, load_reservation};
use anet_trust::ServeSettings;

pub(crate) struct ChatLoadPlan {
    pub device: ComputeDevice,
    pub engine: WireEngineSettings,
    pub reservation: LoadReservation,
}

impl ChatLoadPlan {
    /// The most the load holds at once, with a prefix store of which
    /// `held_store_bytes` are reserved already.
    pub fn peak(&self, held_store_bytes: u64) -> u64 {
        self.reservation.peak(
            self.engine
                .prefix_store_bytes()
                .saturating_sub(held_store_bytes),
        )
    }
}

/// Plans the load of `files`, whose cache is kept at the precision decided
/// here and nowhere else. The store of finished prompts takes what the
/// model leaves where the site set no size for it.
pub(crate) fn plan_chat_load(
    files: &dyn ModelFiles,
    info: &ModelInfo,
    settings: &ServeSettings,
    budget: &EngineBudget,
) -> Result<ChatLoadPlan, ServeError> {
    let budget_bytes = budget.memory_bytes();
    let request = LoadSettings::of(settings, Default::default()).cache_request(budget_bytes);
    let device = crate::engine::compute_device(settings, false)?;
    let choice = decide_cache(files, device, &request)?;
    let serving = request.serving_context(choice.precision);
    let device = match device {
        ComputeDevice::Cpu { repack } => ComputeDevice::Cpu { repack },
        ComputeDevice::Gpu { .. } => ComputeDevice::Gpu { serving },
    };
    let fits_the_card = match device {
        ComputeDevice::Cpu { .. } => Ok(()),
        ComputeDevice::Gpu { .. } => check_card(files, &request, choice.precision),
    };
    let reservation = fits_the_card
        .and_then(|()| load_reservation(files, device, serving.tokens, serving.context_use))
        .map_err(|refusal| card_refusal(refusal, files, info, device, &request))?
        .with_drafts(request.draft_tokens);
    let prefix_store_megabytes = prefix_store_megabytes_for(
        settings.prefix_store_megabytes,
        reservation.state_bytes,
        budget_bytes,
        reservation.kept(),
    );
    Ok(ChatLoadPlan {
        device,
        engine: WireEngineSettings::of(settings, prefix_store_megabytes, choice)
            .for_completion_only(
                info.text_completion
                    .is_some_and(|facts| facts.is_completion_only),
            ),
        reservation,
    })
}

/// The context of an embedding model or a reranker, which keeps full
/// precision and no prefixes.
pub(crate) fn plan_pooled_load(
    files: &dyn ModelFiles,
    settings: &ServeSettings,
) -> Result<(ComputeDevice, LoadReservation), ServeError> {
    let device = crate::engine::compute_device(settings, true)?;
    let reservation = load_reservation(
        files,
        device,
        settings.context_tokens,
        ContextUse::Embedding,
    )?;
    Ok((device, reservation))
}

/// KVC-11: a card's refusal, with what eight-bit cells would have changed.
fn card_refusal(
    refusal: LoadModelError,
    files: &dyn ModelFiles,
    info: &ModelInfo,
    device: ComputeDevice,
    request: &CacheRequest,
) -> ServeError {
    let is_for_memory = matches!(
        refusal,
        LoadModelError::Memory(
            MemoryError::InsufficientGpuMemory { .. }
                | MemoryError::CardTooSmallForNonExperts { .. }
        )
    );
    let Some(cache) = info.cache.as_ref().filter(|_| is_for_memory) else {
        return refusal.into();
    };
    match fits_in_eight_bits(files, device, request) {
        Ok(fits) => ServeError::MemoryRefusal {
            needs: cache.needs_sentence(fits && !cache.asks_for_eight_bits()),
            refusal: Box::new(refusal.into()),
        },
        Err(error) => error.into(),
    }
}

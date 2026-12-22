//! What a language model needs of the engine's memory on this site, judged
//! from its header in one place for the listing, the load, the check of a
//! pulled model and `anet pull` itself (specs/0160, POL-6; specs/0161,
//! PFR-3).

use anet_explain::errors::MemoryError;
use anet_explain::llm::FlashAttention;
use anet_explain::memory::{ContextUse, LoadEstimate, RepackCpu, ServingContext, with_margin};
use anet_gguf::GgufHeader;
use anet_trust::{ServeDevice, ServeSettings};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;

/// The site's settings a model's memory follows from, as the status answer
/// states them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadSettings {
    pub context_tokens: u32,
    pub sequences_per_model: u32,
    pub device: ServeDevice,
    pub repack: bool,
    /// What the service's build and machine make of the weights, so a
    /// caller judges for the service's machine and starts no runtime.
    pub cpu: RepackCpu,
}

impl LoadSettings {
    pub fn of(settings: &ServeSettings) -> Self {
        Self {
            context_tokens: settings.context_tokens,
            sequences_per_model: settings.sequences_per_model,
            device: settings.device,
            repack: settings.repack,
            cpu: RepackCpu::of_build(),
        }
    }

    /// The context a model is served with. An embedding model's or a
    /// reranker's has a count of sequences of its own.
    pub fn serving_context(&self, pooled: bool) -> ServingContext {
        ServingContext {
            tokens: self.context_tokens,
            context_use: if pooled {
                ContextUse::Embedding
            } else {
                ContextUse::Chat {
                    sequences: NonZeroU32::new(self.sequences_per_model).unwrap_or(NonZeroU32::MIN),
                }
            },
        }
    }

    pub fn estimate(&self, header: &GgufHeader, pooled: bool) -> Result<LoadEstimate, MemoryError> {
        let on_cpu = matches!(self.device, ServeDevice::Cpu);
        LoadEstimate::for_header(
            header,
            &self.cpu,
            on_cpu && self.repack,
            self.serving_context(pooled),
            if on_cpu {
                FlashAttention::On
            } else {
                FlashAttention::ChosenByRuntime
            },
        )
    }

    /// Refuses a model that needs more than `budget_bytes`, naming both
    /// figures. `further_bytes` are the files of a split model whose headers
    /// are not in `header` yet; their weights are held at least once, and
    /// the output's own weight may be among them, so no copy of a tied
    /// output is counted (specs/0163, WHO-4).
    pub fn check_fit(
        &self,
        header: &GgufHeader,
        further_bytes: u64,
        pooled: bool,
        budget_bytes: u64,
    ) -> Result<(), String> {
        let estimate = self
            .estimate(header, pooled)
            .map_err(|error| format!("the model's memory cannot be estimated: {error}"))?;
        let uncertain_copy = if further_bytes > 0 {
            with_margin(estimate.model.tied_output_copy)
        } else {
            0
        };
        let needed = estimate
            .kept_reservation()
            .saturating_sub(uncertain_copy)
            .saturating_add(further_bytes);
        if needed <= budget_bytes {
            return Ok(());
        }
        Err(format!(
            "the model needs {} MiB at a {}-token context, and the engine's memory budget is {} MiB",
            needed >> 20,
            self.context_tokens,
            budget_bytes >> 20
        ))
    }
}

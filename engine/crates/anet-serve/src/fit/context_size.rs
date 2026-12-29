//! The context a model gets where the site left it open (specs/0182): as
//! long as the model was trained for and the machine has room for.

use super::{Companions, LoadSettings};
use anet_explain::errors::MemoryError;
use anet_explain::memory::precision::CachePrecision;
use anet_explain::memory::{HeaderFacts, LoadReservation};
use anet_gguf::GgufHeader;
use anet_trust::{CachePrecisionSetting, ServeDevice, ServeSettings};

/// A processor reads some tens of tokens a second on a small machine, so a
/// longer context would hold memory nobody waits long enough to use.
const CONTEXTS: [u32; 7] = [8192, 12_288, 16_384, 24_576, 32_768, 49_152, 65_536];
const CONTEXTS_ON_A_CARD_ALONE: [u32; 2] = [98_304, 131_072];
/// Up to this length a chat model may take the whole budget: with less it
/// cannot do the work at all.
const SHORT_CONTEXT: u32 = CONTEXTS[0];

/// What a model is used for beside others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServedAs {
    Chat,
    /// Serves beside a chat model, as the pooled ones do.
    CompletionOnly,
    /// An embedding or a reranking model.
    Pooled,
}

/// The memory a context may be chosen for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextRoom {
    /// The engine's whole budget, of which some is left for other models.
    Budget(u64),
    /// What is free beside models that cannot go.
    Free(u64),
}

impl ContextRoom {
    /// The most a chat model may need for itself, and together with a store
    /// that holds one whole conversation.
    fn shares(self) -> (u64, u64) {
        match self {
            Self::Budget(bytes) => (bytes, three_quarters(bytes)),
            Self::Free(bytes) => (bytes, bytes),
        }
    }
}

fn three_quarters(bytes: u64) -> u64 {
    bytes / 4 * 3
}

/// The contexts to try, longest first.
fn contexts(trained_for: u32, on_a_card: bool) -> Vec<u32> {
    let mut contexts = CONTEXTS.to_vec();
    if on_a_card {
        contexts.extend(CONTEXTS_ON_A_CARD_ALONE);
    }
    let longest = contexts.last().copied().unwrap_or(SHORT_CONTEXT);
    if trained_for > ServeSettings::DEFAULT_CONTEXT_TOKENS && trained_for < longest {
        contexts.push(trained_for);
    }
    contexts.retain(|context| *context <= trained_for);
    contexts.sort_unstable_by(|a, b| b.cmp(a));
    contexts.dedup();
    contexts
}

impl LoadSettings {
    fn at(&self, context_tokens: u32) -> Self {
        Self {
            context_tokens,
            context_follows_the_machine: false,
            ..self.clone()
        }
    }

    /// These settings with the context the model with `header` is loaded
    /// with, which is the one here unless the site left it open (RFW-1,
    /// RFW-5).
    pub fn sized_for(
        &self,
        header: &GgufHeader,
        companions: Companions,
        served_as: ServedAs,
        budget_bytes: u64,
    ) -> Result<Self, MemoryError> {
        if !self.context_follows_the_machine {
            return Ok(self.clone());
        }
        let shape = HeaderFacts::of(header)?;
        let context = match served_as {
            ServedAs::Chat => {
                let room = ContextRoom::Budget(budget_bytes);
                self.chat_context(header, &shape, companions, room)?
            }
            ServedAs::CompletionOnly | ServedAs::Pooled => {
                self.context_beside_a_chat_model(header, &shape, served_as, budget_bytes)?
            }
        };
        Ok(self.at(context))
    }

    /// The longest context of a chat model that `room` holds.
    pub fn chat_context_in(
        &self,
        header: &GgufHeader,
        companions: Companions,
        room: ContextRoom,
    ) -> Result<u32, MemoryError> {
        let shape = HeaderFacts::of(header)?;
        self.chat_context(header, &shape, companions, room)
    }

    /// The conversation store, in megabytes, of a chat model loaded with
    /// `context_tokens` beside models that leave `free_bytes`: a whole
    /// conversation where that fits.
    pub fn store_megabytes_within(
        &self,
        header: &GgufHeader,
        companions: Companions,
        context_tokens: u32,
        free_bytes: u64,
    ) -> Result<u32, MemoryError> {
        let load = self.at(context_tokens).chat_reservation(
            header,
            companions,
            self.chosen_precision(header)?,
        )?;
        let bytes = load.state_bytes.min(free_bytes.saturating_sub(load.kept()));
        Ok(u32::try_from(bytes >> 20).unwrap_or(u32::MAX))
    }

    /// Eight bits only where the site asked for them, so that an automatic
    /// setting never trades precision for length.
    fn chosen_precision(&self, header: &GgufHeader) -> Result<CachePrecision, MemoryError> {
        let is_eight_bit = self.cache_precision == CachePrecisionSetting::EightBit
            && self.may_be_eight_bit(self.cache_precision, header)?;
        Ok(if is_eight_bit {
            CachePrecision::EightBit
        } else {
            CachePrecision::Full
        })
    }

    /// The context a chat model always has, however little room there is.
    pub fn least_chat_context(header: &GgufHeader) -> Result<u32, MemoryError> {
        Ok(least_context(&HeaderFacts::of(header)?))
    }

    fn chat_context(
        &self,
        header: &GgufHeader,
        shape: &HeaderFacts,
        companions: Companions,
        room: ContextRoom,
    ) -> Result<u32, MemoryError> {
        let least = least_context(shape);
        let sees_its_device = match self.device {
            ServeDevice::Cpu => true,
            ServeDevice::Gpu => self.gpu.is_some(),
            ServeDevice::Npu => false,
        };
        if !sees_its_device {
            return Ok(least);
        }
        let precision = self.chosen_precision(header)?;
        // Measured together, so that the whole search is one question.
        let contexts = contexts(shape.context_length, !self.is_on_cpu());
        // The least one too, which a load beside others may come down to
        // when there is no room left to measure it.
        let servings: Vec<_> = contexts
            .iter()
            .chain(std::iter::once(&least))
            .map(|context| {
                self.at(*context)
                    .cache_request(0)
                    .serving_context(precision)
            })
            .collect();
        let loads = self.reservations(header, companions, &servings)?;
        let longest = contexts
            .iter()
            .zip(&loads)
            .find(|(context, load)| self.holds(load, **context, room));
        Ok(longest.map_or(least, |(context, _)| *context))
    }

    fn holds(&self, load: &LoadReservation, context: u32, room: ContextRoom) -> bool {
        if !self.card_holds(load.total()) {
            return false;
        }
        let alone = load.peak(self.site_prefix_store_bytes);
        let with_its_store = self.peak_with_its_store(load);
        let (most_alone, most_with_its_store) = room.shares();
        with_its_store <= most_with_its_store || (context <= SHORT_CONTEXT && alone <= most_alone)
    }

    /// With a store that holds one whole conversation, or the one the site
    /// asked for: without it every turn reads the conversation again.
    fn peak_with_its_store(&self, load: &LoadReservation) -> u64 {
        let store_bytes = if self.prefix_store_follows_the_model {
            load.state_bytes
        } else {
            self.site_prefix_store_bytes
        };
        load.peak(store_bytes)
    }

    /// Whether the weights and the context take at most three quarters of
    /// the card. The check before a load sees neither the buffers a context
    /// computes in nor what else will need the card.
    fn card_holds(&self, bytes: u64) -> bool {
        match &self.gpu {
            Some(gpu) if !gpu.shares_host_memory => bytes <= three_quarters(gpu.total_bytes),
            _ => true,
        }
    }

    fn context_beside_a_chat_model(
        &self,
        header: &GgufHeader,
        shape: &HeaderFacts,
        served_as: ServedAs,
        budget_bytes: u64,
    ) -> Result<u32, MemoryError> {
        const PART_OF_THE_BUDGET: u64 = 8;
        let unchanged = self.context_tokens;
        if self.device == ServeDevice::Npu || shape.context_length < SHORT_CONTEXT {
            return Ok(unchanged);
        }
        let longer = self.at(SHORT_CONTEXT);
        let needed = if served_as == ServedAs::Pooled {
            longer.pooled_reservation(header)?.kept()
        } else {
            let companions = Companions::default();
            let load = longer.chat_reservation(header, companions, CachePrecision::Full)?;
            self.peak_with_its_store(&load)
        };
        let fits = needed <= budget_bytes / PART_OF_THE_BUDGET && self.card_holds(needed);
        Ok(if fits { SHORT_CONTEXT } else { unchanged })
    }
}

fn least_context(shape: &HeaderFacts) -> u32 {
    ServeSettings::DEFAULT_CONTEXT_TOKENS.min(shape.context_length)
}

#[cfg(test)]
#[path = "context_size_tests.rs"]
mod tests;

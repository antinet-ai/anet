//! How the runtime made a context, read back from it (specs/0173, KVC-2
//! and KVC-10): what its parameters asked for can differ, since the runtime
//! decides some of it by what the device's backend supports.

use anet_lm::context::params::KvCacheType;
use anet_lm::context::LmContext;
use serde::{Deserialize, Serialize};

use crate::memory::{self, CacheChoice, CachePrecision, PrecisionReason};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextFacts {
    pub flash_attention: bool,
    pub cells: CellFacts,
    /// The window of the layers that keep only its cells, and 0 where no
    /// layer does.
    pub window_tokens: u32,
    /// Whether any of the last tokens a sequence read can be cut out of the
    /// context's memory again, as the runtime says of the kind of memory it
    /// made (specs/0192, FAM-9).
    pub cuts_tokens: bool,
    /// How tokens are taken back where they cannot be cut out.
    pub kept_states: KeptStates,
    /// Every cache of the context, recurrent states included.
    pub cache_bytes: u64,
    /// The compute buffers of every device.
    pub compute_bytes: u64,
}

/// How a context takes tokens back out of a state that every token read so
/// far went into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeptStates {
    /// It keeps no earlier state, so nothing read is taken back.
    None,
    /// A copy of the state after each of the last tokens.
    Copies,
    /// One state and what the last tokens put into it, from which the
    /// tokens that stay are read again.
    ReadAgain,
}

/// The cache the engine expects of a context, by its own reading of the
/// model's header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedCache {
    pub window_tokens: u32,
    /// Every cache, recurrent states and their snapshots included.
    pub bytes: u64,
}

/// How the attention cells of a context are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellFacts {
    /// The model has no attention cells.
    None,
    /// Every cell of the context is stored this way.
    Alike {
        keys: KvCacheType,
        /// Not stored by latent attention.
        values: Option<KvCacheType>,
        /// Both are rotated before they are stored.
        rotated: bool,
    },
    /// The caches differ, or are of a kind the runtime does not describe.
    Undescribed,
}

impl ContextFacts {
    /// Whether the runtime stored the cells as they were planned (KVC-10).
    /// Full precision may leave out the values or hold caches the runtime
    /// does not describe; cells of fewer bits are planned only for a model
    /// whose every cell is stored alike, and only rotated.
    pub(crate) fn cells_are(&self, planned: KvCacheType) -> bool {
        match self.cells {
            CellFacts::None | CellFacts::Undescribed => planned == KvCacheType::F16,
            CellFacts::Alike { keys, values, .. } if planned == KvCacheType::F16 => {
                keys == planned && values.is_none_or(|values| values == planned)
            }
            CellFacts::Alike {
                keys,
                values,
                rotated,
            } => self.flash_attention && rotated && keys == planned && values == Some(planned),
        }
    }

    /// Whether the cache is the one the engine reckons with. A larger one
    /// was not reserved, and with another window the engine would continue a
    /// sequence whose cells are gone.
    pub(crate) fn cache_is(&self, planned: PlannedCache) -> bool {
        self.window_tokens == planned.window_tokens
            && self.cache_bytes <= memory::with_margin(planned.bytes)
    }

    pub(crate) fn of(context: &LmContext<'_>) -> Self {
        // SAFETY: the context is alive, and the call only reads it.
        let facts = unsafe { anet_lm_sys::lm_ext_context_get_facts(context.as_ptr()) };
        let cells = if !facts.is_inspected || !facts.cells_alike {
            CellFacts::Undescribed
        } else if facts.n_attn_caches == 0 {
            CellFacts::None
        } else {
            let stores_values = facts.type_v != anet_lm_sys::ANET_TYPE_COUNT;
            CellFacts::Alike {
                keys: KvCacheType::from(facts.type_k),
                values: stores_values.then(|| KvCacheType::from(facts.type_v)),
                rotated: facts.rotates_k && facts.rotates_v,
            }
        };
        Self {
            flash_attention: facts.flash_attn,
            cells,
            window_tokens: facts.n_swa,
            cuts_tokens: facts.can_cut,
            kept_states: match (facts.n_rs_seq, facts.rs_replay) {
                (0, _) => KeptStates::None,
                (_, false) => KeptStates::Copies,
                (_, true) => KeptStates::ReadAgain,
            },
            cache_bytes: facts.cache_bytes,
            compute_bytes: facts.compute_bytes,
        }
    }
}

/// What a load reports about a chat model's cache (KVC-11), read back from
/// the runtime once its cells were found as planned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheReport {
    pub precision: CachePrecision,
    pub reason: PrecisionReason,
    pub rotated: bool,
    pub flash_attention: bool,
    pub bytes: u64,
}

impl CacheReport {
    pub fn of(choice: CacheChoice, facts: &ContextFacts) -> Self {
        Self {
            precision: choice.precision,
            reason: choice.reason,
            rotated: matches!(facts.cells, CellFacts::Alike { rotated: true, .. }),
            flash_attention: facts.flash_attention,
            bytes: facts.cache_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// KVC-10: a context whose cells are not what was planned is told apart,
    /// also where only the rotation or the flash attention is missing.
    #[test]
    fn cells_that_differ_from_the_plan_are_found() {
        let facts = |flash_attention, cells| ContextFacts {
            flash_attention,
            cells,
            window_tokens: 0,
            cuts_tokens: true,
            kept_states: KeptStates::None,
            cache_bytes: 0,
            compute_bytes: 0,
        };
        let alike = |keys, values, rotated| CellFacts::Alike {
            keys,
            values,
            rotated,
        };
        let (full, eight_bit) = (KvCacheType::F16, KvCacheType::Q8_0);
        for (found, is_full, is_eight_bit) in [
            (
                facts(true, alike(eight_bit, Some(eight_bit), true)),
                false,
                true,
            ),
            (
                facts(true, alike(eight_bit, Some(eight_bit), false)),
                false,
                false,
            ),
            (
                facts(false, alike(eight_bit, Some(eight_bit), true)),
                false,
                false,
            ),
            (
                facts(true, alike(eight_bit, Some(full), true)),
                false,
                false,
            ),
            (facts(true, alike(eight_bit, None, true)), false, false),
            (facts(true, alike(full, Some(full), false)), true, false),
            (facts(false, alike(full, None, false)), true, false),
            (facts(true, CellFacts::None), true, false),
            (facts(true, CellFacts::Undescribed), true, false),
        ] {
            assert_eq!(found.cells_are(full), is_full, "{found:?}");
            assert_eq!(found.cells_are(eight_bit), is_eight_bit, "{found:?}");
        }
    }

    #[test]
    fn a_larger_cache_or_another_window_is_not_the_planned_cache() {
        let found = |window_tokens, cache_bytes| ContextFacts {
            flash_attention: true,
            cells: CellFacts::Undescribed,
            window_tokens,
            cuts_tokens: true,
            kept_states: KeptStates::None,
            cache_bytes,
            compute_bytes: 0,
        };
        let planned = |window_tokens| PlannedCache {
            window_tokens,
            bytes: 1_000,
        };
        assert!(found(128, 1_000).cache_is(planned(128)));
        assert!(found(0, 900).cache_is(planned(0)));
        assert!(!found(128, 1_000).cache_is(planned(0)));
        assert!(!found(0, 1_000).cache_is(planned(128)));
        assert!(!found(64, 1_000).cache_is(planned(128)));
        assert!(!found(0, 2_000).cache_is(planned(0)));
    }
}

//! How the runtime made a context, read back from it (specs/0173, KVC-2
//! and KVC-10): what its parameters asked for can differ, since the runtime
//! decides some of it by what the device's backend supports.

use anet_lm::context::params::KvCacheType;
use anet_lm::context::LmContext;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextFacts {
    pub flash_attention: bool,
    pub cells: CellFacts,
    /// Every cache of the context, recurrent states included.
    pub cache_bytes: u64,
    /// The compute buffers of every device.
    pub compute_bytes: u64,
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
            cache_bytes: facts.cache_bytes,
            compute_bytes: facts.compute_bytes,
        }
    }
}

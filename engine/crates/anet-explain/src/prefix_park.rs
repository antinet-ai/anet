//! Where a chat model's stored prefixes wait while the model is unloaded,
//! so its next load with the same settings starts with them instead of
//! reading every conversation again (specs/0143, PRK-1 to PRK-6). They stay
//! in host memory under the reservation they had while the model was
//! loaded; nothing is written to disk.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::engine_loop::EngineSettings;
use crate::prefix_store::PrefixStore;

/// What a parked store may be handed back to: the same model file, by the
/// caller's name for it (its digest), under the same engine settings, so
/// every state fits the context it is restored into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkTag {
    pub model: String,
    pub settings: EngineSettings,
}

struct Parked {
    tag: ParkTag,
    store: PrefixStore,
    parked_at: Instant,
}

/// One parked store at most: the store of the model unloaded last.
#[derive(Default)]
pub struct PrefixPark {
    slot: Mutex<Option<Parked>>,
}

impl PrefixPark {
    pub fn new() -> Self {
        Self::default()
    }

    fn slot(&self) -> MutexGuard<'_, Option<Parked>> {
        self.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keeps `store` for `tag`, dropping (and so wiping) a store parked
    /// before it.
    pub(crate) fn park(&self, tag: ParkTag, store: PrefixStore) {
        *self.slot() = Some(Parked {
            tag,
            store,
            parked_at: Instant::now(),
        });
    }

    /// The parked store when it was parked for `tag`, taken out.
    pub(crate) fn take(&self, tag: &ParkTag) -> Option<PrefixStore> {
        let mut slot = self.slot();
        if slot.as_ref().is_some_and(|parked| parked.tag == *tag) {
            return slot.take().map(|parked| parked.store);
        }
        None
    }

    /// Drops the parked store unless it was parked for `tag`, so its memory
    /// is free before another model or another configuration loads (PRK-3).
    pub fn release_unless(&self, tag: &ParkTag) {
        let mut slot = self.slot();
        if slot.as_ref().is_some_and(|parked| parked.tag != *tag) {
            *slot = None;
        }
    }

    /// Drops the parked store.
    pub fn release(&self) {
        *self.slot() = None;
    }

    /// Drops the parked prefixes of `owner`, as a loaded model's are
    /// dropped when its principal goes (PRK-4).
    pub fn forget_owner(&self, owner: &str) {
        if let Some(parked) = self.slot().as_mut() {
            parked.store.forget_owner(owner);
        }
    }

    /// Drops the parked store once it has waited `longest_wait` (PRK-5),
    /// and says whether it did.
    pub fn expire(&self, longest_wait: Duration) -> bool {
        let mut slot = self.slot();
        let expired = slot
            .as_ref()
            .is_some_and(|parked| parked.parked_at.elapsed() >= longest_wait);
        if expired {
            *slot = None;
        }
        expired
    }

    /// What the parked store holds of the engine's budget, which the load
    /// that takes it does not reserve again.
    pub fn reserved_bytes(&self) -> u64 {
        self.slot()
            .as_ref()
            .map_or(0, |parked| parked.store.reserved_bytes())
    }

    /// The prefixes parked now and the host memory their states hold.
    pub fn parked(&self) -> (usize, u64) {
        self.slot().as_ref().map_or((0, 0), |parked| {
            (parked.store.entry_count(), parked.store.held_bytes())
        })
    }
}

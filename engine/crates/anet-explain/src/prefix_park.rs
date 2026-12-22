//! Where a chat model's stored prefixes wait while the model is unloaded,
//! so its next load with the same settings starts with them instead of
//! reading every conversation again (specs/0143, PRK-1 to PRK-6). They stay
//! in host memory under the reservation they had while the model was
//! loaded; nothing is written to disk.

use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::engine_loop::{Command, EngineSettings};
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

#[derive(Default)]
struct ParkState {
    parked: Option<Parked>,
    /// The queues of the engines that run. The service cannot ask all of
    /// them to forget a principal: one is unloaded and still held by a
    /// request, another has taken the parked store and does not serve yet.
    running_engines: Vec<(u64, Sender<Command>)>,
    engines_entered: u64,
}

/// One parked store at most: the store of the model unloaded last.
#[derive(Default)]
pub struct PrefixPark {
    state: Mutex<ParkState>,
}

/// A running engine's place at the park, where it hears which principals
/// went and leaves its store when it ends. Dropping it gives the place up.
pub(crate) struct ParkPlace {
    park: Arc<PrefixPark>,
    /// `None` where the site parks nothing.
    tag: Option<ParkTag>,
    engine: u64,
}

impl ParkPlace {
    /// Takes a place for the engine that reads `commands`, and the store
    /// parked for `tag` where there is one. Both under one lock, so a
    /// principal that goes is dropped from the store before it is taken or
    /// by the engine that took it.
    pub(crate) fn take(
        park: Arc<PrefixPark>,
        tag: Option<ParkTag>,
        commands: Sender<Command>,
    ) -> (Self, Option<PrefixStore>) {
        let mut state = park.state();
        let engine = state.engines_entered;
        state.engines_entered += 1;
        state.running_engines.push((engine, commands));
        let parked = state
            .parked
            .take_if(|parked| tag.as_ref() == Some(&parked.tag))
            .map(|parked| parked.store);
        drop(state);
        (Self { park, tag, engine }, parked)
    }

    /// Parks `store`, dropping (and so wiping) a store parked before it, or
    /// drops `store` itself where the site parks nothing. The engine reads
    /// its queue no further, so a principal it was asked to forget since
    /// then is dropped from the store here.
    pub(crate) fn park(self, mut store: PrefixStore, unread_commands: &Receiver<Command>) {
        let Some(tag) = self.tag.clone() else {
            return;
        };
        let mut state = self.park.state();
        for command in unread_commands.try_iter() {
            if let Command::ForgetOwner(owner) = command {
                store.forget_owner(&owner);
            }
        }
        store.prepare_to_park();
        state
            .running_engines
            .retain(|(engine, _)| *engine != self.engine);
        state.parked = Some(Parked {
            tag,
            store,
            parked_at: Instant::now(),
        });
    }
}

impl Drop for ParkPlace {
    fn drop(&mut self) {
        self.park
            .state()
            .running_engines
            .retain(|(engine, _)| *engine != self.engine);
    }
}

impl PrefixPark {
    pub fn new() -> Self {
        Self::default()
    }

    fn state(&self) -> MutexGuard<'_, ParkState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Drops the parked store unless it was parked for `tag`, so its memory
    /// is free before another model or another configuration loads (PRK-3).
    pub fn release_unless(&self, tag: &ParkTag) {
        self.state().parked.take_if(|parked| parked.tag != *tag);
    }

    /// Drops the parked store, and says whether that freed memory. A store
    /// whose every principal went holds no prefix and keeps its
    /// reservation.
    pub fn release(&self) -> bool {
        self.state()
            .parked
            .take()
            .is_some_and(|parked| parked.store.reserved_bytes() > 0)
    }

    /// Drops the parked prefixes of `owner`, as a loaded model's are
    /// dropped when its principal goes (PRK-4), and has every running
    /// engine drop them too (specs/0063, PCH-8).
    pub fn forget_owner(&self, owner: &str) {
        let mut state = self.state();
        for (_, commands) in &state.running_engines {
            // An engine whose thread has ended keeps nothing.
            let _ = commands.send(Command::ForgetOwner(owner.to_string()));
        }
        if let Some(parked) = state.parked.as_mut() {
            parked.store.forget_owner(owner);
            parked.store.prepare_to_park();
        }
    }

    /// Drops the parked store once it has waited `longest_wait` (PRK-5),
    /// and says whether it did.
    pub fn expire(&self, longest_wait: Duration) -> bool {
        self.state()
            .parked
            .take_if(|parked| parked.parked_at.elapsed() >= longest_wait)
            .is_some()
    }

    /// What the parked store holds of the engine's budget, which the load
    /// that takes it does not reserve again.
    pub fn reserved_bytes(&self) -> u64 {
        self.state()
            .parked
            .as_ref()
            .map_or(0, |parked| parked.store.reserved_bytes())
    }

    /// The prefixes parked now and the host memory their states hold.
    pub fn parked(&self) -> (usize, u64) {
        self.state().parked.as_ref().map_or((0, 0), |parked| {
            (parked.store.entry_count(), parked.store.held_bytes())
        })
    }
}

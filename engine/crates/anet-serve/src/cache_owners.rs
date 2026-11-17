//! The principals whose prompts a loaded language model may hold as cached
//! prefixes (specs/0063, PCH-8). The service asks, on its keep-alive tick,
//! which of them are disabled or removed, and has the models drop theirs.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

#[derive(Default)]
pub(crate) struct CacheOwners {
    completions_in_flight: Mutex<HashMap<String, usize>>,
}

/// One completion of an owner that has not ended. An answer is cached when
/// it ends, so its owner stays listed until then.
pub(crate) struct OwnerCompletion {
    owners: Arc<CacheOwners>,
    owner: String,
}

impl CacheOwners {
    fn lock(&self) -> MutexGuard<'_, HashMap<String, usize>> {
        self.completions_in_flight
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn begin_completion(self: &Arc<Self>, owner: &str) -> OwnerCompletion {
        *self.lock().entry(owner.to_string()).or_insert(0) += 1;
        OwnerCompletion {
            owners: Arc::clone(self),
            owner: owner.to_string(),
        }
    }

    pub(crate) fn owners_that(&self, is_gone: &dyn Fn(&str) -> bool) -> Vec<String> {
        self.lock()
            .keys()
            .filter(|owner| is_gone(owner))
            .cloned()
            .collect()
    }

    /// Called after the models were told to drop `owner`'s prefixes. The
    /// owner stays listed while a completion of theirs is still running,
    /// because that completion's answer is cached after this drop.
    pub(crate) fn dropped_prefixes_of(&self, owner: &str) {
        let mut completions_in_flight = self.lock();
        if completions_in_flight.get(owner) == Some(&0) {
            completions_in_flight.remove(owner);
        }
    }
}

impl Drop for OwnerCompletion {
    fn drop(&mut self) {
        if let Some(count) = self.owners.lock().get_mut(&self.owner) {
            *count = count.saturating_sub(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_owner_stays_listed_until_its_last_completion_ends() {
        let owners = Arc::new(CacheOwners::default());
        let first = owners.begin_completion("vendor-app");
        let second = owners.begin_completion("vendor-app");
        drop(first);

        owners.dropped_prefixes_of("vendor-app");
        assert_eq!(owners.owners_that(&|_| true), vec!["vendor-app"]);

        drop(second);
        assert_eq!(owners.owners_that(&|_| true), vec!["vendor-app"]);
        owners.dropped_prefixes_of("vendor-app");
        assert!(owners.owners_that(&|_| true).is_empty());
    }

    #[test]
    fn only_the_owners_that_are_gone_are_named() {
        let owners = Arc::new(CacheOwners::default());
        drop(owners.begin_completion("kept"));
        drop(owners.begin_completion("gone"));
        assert_eq!(owners.owners_that(&|owner| owner == "gone"), vec!["gone"]);
    }
}

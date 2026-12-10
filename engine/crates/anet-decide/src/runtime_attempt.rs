//! The process's one decision-runtime attempt as a state (DEC-2, specs/0144 LCF-27): not
//! attempted, loading, failed or loaded. A load in progress is told apart from a failed one, so a
//! caller that arrives during a load learns to wait instead of being told the process can never
//! hold a runtime.

use crate::errors::LoadRuntimeError;
use anet_trust::Sha256Digest;
use std::sync::{Arc, Mutex, PoisonError};

/// Where the process's runtime attempt stands.
#[derive(Debug)]
pub enum RuntimeAttempt<T> {
    NotAttempted,
    /// A load of this bundle has opened, or is opening, the runtime's libraries.
    Loading {
        digest: Sha256Digest,
    },
    /// A load of this bundle reached the libraries and failed; the process keeps what it bound.
    Failed {
        digest: Sha256Digest,
    },
    Loaded {
        digest: Sha256Digest,
        runtime: Arc<T>,
    },
}

impl<T> Clone for RuntimeAttempt<T> {
    fn clone(&self) -> Self {
        match self {
            Self::NotAttempted => Self::NotAttempted,
            Self::Loading { digest } => Self::Loading { digest: *digest },
            Self::Failed { digest } => Self::Failed { digest: *digest },
            Self::Loaded { digest, runtime } => Self::Loaded {
                digest: *digest,
                runtime: Arc::clone(runtime),
            },
        }
    }
}

/// The record of the one attempt; the process holds one in a static.
pub(crate) struct AttemptRecord<T> {
    state: Mutex<RuntimeAttempt<T>>,
}

impl<T> AttemptRecord<T> {
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(RuntimeAttempt::NotAttempted),
        }
    }

    pub(crate) fn state(&self) -> RuntimeAttempt<T> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Marks a load of `digest` as begun, or refuses it with the state that stands in its way.
    pub(crate) fn begin(
        &self,
        digest: Sha256Digest,
    ) -> Result<LoadingAttempt<'_, T>, LoadRuntimeError> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match &*state {
            RuntimeAttempt::NotAttempted => {}
            RuntimeAttempt::Loading { digest } => {
                return Err(LoadRuntimeError::LoadInProgress { digest: *digest });
            }
            RuntimeAttempt::Failed { digest } => {
                return Err(LoadRuntimeError::EarlierAttemptFailed { digest: *digest });
            }
            RuntimeAttempt::Loaded { digest, .. } => {
                return Err(LoadRuntimeError::AlreadyLoaded { digest: *digest });
            }
        }
        *state = RuntimeAttempt::Loading { digest };
        Ok(LoadingAttempt {
            record: self,
            digest,
            loaded: false,
        })
    }

    fn set(&self, next: RuntimeAttempt<T>) {
        *self.state.lock().unwrap_or_else(PoisonError::into_inner) = next;
    }
}

/// A load in progress. Dropped without `finish`, whether by an error or a panic, it leaves the
/// attempt failed.
pub(crate) struct LoadingAttempt<'record, T> {
    record: &'record AttemptRecord<T>,
    digest: Sha256Digest,
    loaded: bool,
}

impl<T> LoadingAttempt<'_, T> {
    pub(crate) fn finish(mut self, runtime: Arc<T>) {
        self.loaded = true;
        self.record.set(RuntimeAttempt::Loaded {
            digest: self.digest,
            runtime,
        });
    }
}

impl<T> Drop for LoadingAttempt<'_, T> {
    fn drop(&mut self) {
        if !self.loaded {
            self.record.set(RuntimeAttempt::Failed {
                digest: self.digest,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AttemptRecord, RuntimeAttempt};
    use crate::errors::LoadRuntimeError;
    use anet_trust::Sha256Digest;
    use std::sync::Arc;

    fn digest(name: &str) -> Sha256Digest {
        Sha256Digest::of_bytes(name.as_bytes())
    }

    /// specs/0144, LCF-27: a second load while the first runs is told the load is in progress,
    /// and only a load that ended without its runtime makes the attempt failed.
    #[test]
    fn a_load_in_progress_is_told_apart_from_a_failed_one() {
        let record = AttemptRecord::<u32>::new();
        let first = digest("first");
        let loading = record.begin(first).unwrap();
        assert!(matches!(record.state(), RuntimeAttempt::Loading { digest } if digest == first));
        assert!(matches!(
            record.begin(digest("second")),
            Err(LoadRuntimeError::LoadInProgress { digest }) if digest == first
        ));
        drop(loading);
        assert!(matches!(record.state(), RuntimeAttempt::Failed { digest } if digest == first));
        assert!(matches!(
            record.begin(digest("second")),
            Err(LoadRuntimeError::EarlierAttemptFailed { digest }) if digest == first
        ));
    }

    #[test]
    fn a_finished_load_is_loaded_and_refuses_another() {
        let record = AttemptRecord::<u32>::new();
        let first = digest("first");
        record.begin(first).unwrap().finish(Arc::new(7));
        let RuntimeAttempt::Loaded {
            digest: loaded,
            runtime,
        } = record.state()
        else {
            panic!("the finished load is not loaded");
        };
        assert_eq!((loaded, *runtime), (first, 7));
        assert!(matches!(
            record.begin(first),
            Err(LoadRuntimeError::AlreadyLoaded { digest }) if digest == first
        ));
    }
}

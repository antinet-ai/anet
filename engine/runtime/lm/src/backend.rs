//! Representation of an initialized runtime backend

use crate::LmError;
use anet_lm_sys::anet_log_level;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::SeqCst;

/// Representation of an initialized runtime backend
/// This is required as a parameter for most llama functions as the backend must be initialized
/// before any llama functions are called. This type is proof of initialization.
#[derive(Eq, PartialEq, Debug)]
pub struct LmBackend {}

static LM_BACKEND_INITIALIZED: AtomicBool = AtomicBool::new(false);

impl LmBackend {
    /// Mark the runtime backend as initialized
    fn mark_init() -> crate::Result<()> {
        match LM_BACKEND_INITIALIZED.compare_exchange(false, true, SeqCst, SeqCst) {
            Ok(_) => Ok(()),
            Err(_) => Err(LmError::BackendAlreadyInitialized),
        }
    }

    /// Initialize the runtime backend (without numa).
    ///
    /// # Examples
    ///
    /// ```
    ///# use anet_lm::backend::LmBackend;
    ///# use anet_lm::LmError;
    ///# use std::error::Error;
    ///
    ///# fn main() -> Result<(), Box<dyn Error>> {
    ///
    ///
    /// let backend = LmBackend::init()?;
    /// // the runtime backend can only be initialized once
    /// assert_eq!(Err(LmError::BackendAlreadyInitialized), LmBackend::init());
    ///
    ///# Ok(())
    ///# }
    /// ```
    #[tracing::instrument(skip_all)]
    pub fn init() -> crate::Result<LmBackend> {
        Self::mark_init()?;
        unsafe { anet_lm_sys::lm_backend_init() }
        Ok(LmBackend {})
    }

    /// Initialize the runtime backend (with numa).
    /// ```
    ///# use anet_lm::backend::LmBackend;
    ///# use std::error::Error;
    ///# use anet_lm::backend::NumaStrategy;
    ///
    ///# fn main() -> Result<(), Box<dyn Error>> {
    ///
    /// let lm_backend = LmBackend::init_numa(NumaStrategy::MIRROR)?;
    ///
    ///# Ok(())
    ///# }
    /// ```
    #[tracing::instrument(skip_all)]
    pub fn init_numa(strategy: NumaStrategy) -> crate::Result<LmBackend> {
        Self::mark_init()?;
        unsafe {
            anet_lm_sys::lm_numa_init(anet_lm_sys::anet_numa_strategy::from(strategy));
        }
        Ok(LmBackend {})
    }

    /// Was the code built for a GPU backend & is a supported one available.
    pub fn supports_gpu_offload(&self) -> bool {
        unsafe { anet_lm_sys::lm_supports_gpu_offload() }
    }

    /// Does this platform support loading the model via mmap.
    pub fn supports_mmap(&self) -> bool {
        unsafe { anet_lm_sys::lm_supports_mmap() }
    }

    /// Does this platform support locking the model in RAM.
    pub fn supports_mlock(&self) -> bool {
        unsafe { anet_lm_sys::lm_supports_mlock() }
    }

    /// Change the output of the runtime's logging to be voided instead of pushed to `stderr`.
    pub fn void_logs(&mut self) {
        unsafe extern "C" fn void_log(
            _level: anet_log_level,
            _text: *const ::std::os::raw::c_char,
            _user_data: *mut ::std::os::raw::c_void,
        ) {
        }

        unsafe {
            anet_lm_sys::lm_log_set(Some(void_log), std::ptr::null_mut());
        }
    }
}

/// A rusty wrapper around `numa_strategy`.
#[derive(Debug, Eq, PartialEq, Copy, Clone)]
pub enum NumaStrategy {
    /// The numa strategy is disabled.
    DISABLED,
    /// help wanted: what does this do?
    DISTRIBUTE,
    /// help wanted: what does this do?
    ISOLATE,
    /// help wanted: what does this do?
    NUMACTL,
    /// help wanted: what does this do?
    MIRROR,
    /// help wanted: what does this do?
    COUNT,
}

/// An invalid numa strategy was provided.
#[derive(Debug, Eq, PartialEq, Copy, Clone)]
pub struct InvalidNumaStrategy(
    /// The invalid numa strategy that was provided.
    pub anet_lm_sys::anet_numa_strategy,
);

impl TryFrom<anet_lm_sys::anet_numa_strategy> for NumaStrategy {
    type Error = InvalidNumaStrategy;

    fn try_from(value: anet_lm_sys::anet_numa_strategy) -> Result<Self, Self::Error> {
        match value {
            anet_lm_sys::ANET_NUMA_STRATEGY_DISABLED => Ok(Self::DISABLED),
            anet_lm_sys::ANET_NUMA_STRATEGY_DISTRIBUTE => Ok(Self::DISTRIBUTE),
            anet_lm_sys::ANET_NUMA_STRATEGY_ISOLATE => Ok(Self::ISOLATE),
            anet_lm_sys::ANET_NUMA_STRATEGY_NUMACTL => Ok(Self::NUMACTL),
            anet_lm_sys::ANET_NUMA_STRATEGY_MIRROR => Ok(Self::MIRROR),
            anet_lm_sys::ANET_NUMA_STRATEGY_COUNT => Ok(Self::COUNT),
            value => Err(InvalidNumaStrategy(value)),
        }
    }
}

impl From<NumaStrategy> for anet_lm_sys::anet_numa_strategy {
    fn from(value: NumaStrategy) -> Self {
        match value {
            NumaStrategy::DISABLED => anet_lm_sys::ANET_NUMA_STRATEGY_DISABLED,
            NumaStrategy::DISTRIBUTE => anet_lm_sys::ANET_NUMA_STRATEGY_DISTRIBUTE,
            NumaStrategy::ISOLATE => anet_lm_sys::ANET_NUMA_STRATEGY_ISOLATE,
            NumaStrategy::NUMACTL => anet_lm_sys::ANET_NUMA_STRATEGY_NUMACTL,
            NumaStrategy::MIRROR => anet_lm_sys::ANET_NUMA_STRATEGY_MIRROR,
            NumaStrategy::COUNT => anet_lm_sys::ANET_NUMA_STRATEGY_COUNT,
        }
    }
}

/// Drops the runtime backend.
/// ```
///
///# use anet_lm::backend::LmBackend;
///# use std::error::Error;
///
///# fn main() -> Result<(), Box<dyn Error>> {
/// let backend = LmBackend::init()?;
/// drop(backend);
/// // can be initialized again after being dropped
/// let backend = LmBackend::init()?;
///# Ok(())
///# }
///
/// ```
impl Drop for LmBackend {
    fn drop(&mut self) {
        match LM_BACKEND_INITIALIZED.compare_exchange(true, false, SeqCst, SeqCst) {
            Ok(_) => {}
            Err(_) => {
                unreachable!("This should not be reachable as the only ways to obtain a runtime backend involve marking the backend as initialized.")
            }
        }
        unsafe { anet_lm_sys::lm_backend_free() }
    }
}

/// Compile-time path to the built ANET backend modules directory.
/// Populated by build.rs from `DEP_LM_BACKENDS_DIR` (emitted by anet-lm-sys).
/// None on static builds or when the feature is disabled.
#[cfg(feature = "dynamic-backends")]
pub const BACKENDS_DIR: Option<&str> = option_env!("ANET_BACKENDS_DIR");

/// Load ANET backend modules from the given directory.
///
/// Call this before [`LmBackend::init`] to enable runtime hardware selection
/// (Vulkan, CPU-AVX512, CPU-AVX2, etc.) when built with the `dynamic-backends` feature.
#[cfg(feature = "dynamic-backends")]
pub fn load_backends_from_path(path: &std::path::Path) {
    let s = std::ffi::CString::new(path.to_str().expect("path must be valid UTF-8"))
        .expect("path must not contain null bytes");
    unsafe { anet_lm_sys::anet_backend_load_all_from_path(s.as_ptr()) }
}

/// Load ANET backend modules from the compile-time default directory ([`BACKENDS_DIR`]).
///
/// This is a no-op when `BACKENDS_DIR` is `None` (static builds or development builds
/// that have not set `ANET_BACKENDS_DIR`).
#[cfg(feature = "dynamic-backends")]
pub fn load_backends() {
    if let Some(dir) = BACKENDS_DIR {
        load_backends_from_path(std::path::Path::new(dir));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numa_from_and_to() {
        let numas = [
            NumaStrategy::DISABLED,
            NumaStrategy::DISTRIBUTE,
            NumaStrategy::ISOLATE,
            NumaStrategy::NUMACTL,
            NumaStrategy::MIRROR,
            NumaStrategy::COUNT,
        ];

        for numa in &numas {
            let from = anet_lm_sys::anet_numa_strategy::from(*numa);
            let to = NumaStrategy::try_from(from).expect("Failed to convert from and to");
            assert_eq!(*numa, to);
        }
    }

    #[test]
    fn check_invalid_numa() {
        let invalid = 800;
        let invalid = NumaStrategy::try_from(invalid);
        assert_eq!(invalid, Err(InvalidNumaStrategy(invalid.unwrap_err().0)));
    }
}

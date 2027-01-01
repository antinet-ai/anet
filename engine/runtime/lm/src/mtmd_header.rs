//! A projector set up from the start of its file beside its model, to tell
//! whether it opens and what it takes. No weight is read, and no buffer of
//! the weights or of the computation is allocated.

use std::ffi::CStr;

use crate::model::{LmModel, ModelHeader};
use crate::mtmd::{MtmdContext, MtmdContextParams};

/// The longest reason the runtime gives is kept whole up to this length.
const MOST_REASON_BYTES: usize = 1024;

/// What a projector takes once it is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectorMemory {
    /// The buffer of its weights.
    pub weights_bytes: u64,
    /// The compute buffers of the largest graph its warm-up plans.
    pub compute_bytes: u64,
    /// Its output buffer, 0 on the processor.
    pub output_bytes: u64,
}

/// The runtime could not set the projector up. It holds the runtime's own
/// words.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct ProjectorRefused(pub String);

/// Sets a projector up from `header` beside `text_model`, which may itself
/// be one set up from its headers. The runtime checks the settings, the
/// tensors and the graphs as it does when it opens the file. Without a
/// model it checks the projector by itself, and not whether its width, its
/// position code and the tokens it looks up are the model's.
///
/// # Errors
///
/// The runtime's reason when it refuses the projector. A header that ends
/// the runtime by an assertion ends the process instead.
pub fn set_up_from_header(
    header: ModelHeader<'_>,
    text_model: Option<&LmModel>,
    params: &MtmdContextParams,
) -> Result<ProjectorMemory, ProjectorRefused> {
    let mut sizes = no_sizes();
    let mut reason = [0u8; MOST_REASON_BYTES];
    // SAFETY: the header is a live slice of the length beside it, the model
    // is alive or none, `params` keeps its marker alive until the call returns, and
    // the runtime writes at most `reason.len()` bytes, the end included.
    let set_up = unsafe {
        anet_lm_sys::mtmd_set_up_from_header(
            header.bytes.as_ptr().cast(),
            header.bytes.len(),
            header.file_bytes,
            text_model.map_or(std::ptr::null(), |model| model.model.as_ptr().cast_const()),
            anet_lm_sys::mtmd_context_params::from(params),
            &mut sizes,
            reason.as_mut_ptr().cast(),
            reason.len(),
        )
    };
    if !set_up {
        let words = CStr::from_bytes_until_nul(&reason)
            .map(|reason| reason.to_string_lossy().trim().to_string())
            .unwrap_or_default();
        return Err(ProjectorRefused(words));
    }
    Ok(ProjectorMemory::of(sizes))
}

fn no_sizes() -> anet_lm_sys::mtmd_memory_sizes {
    anet_lm_sys::mtmd_memory_sizes {
        weights_size: 0,
        compute_size: 0,
        output_size: 0,
    }
}

impl ProjectorMemory {
    fn of(sizes: anet_lm_sys::mtmd_memory_sizes) -> Self {
        Self {
            weights_bytes: sizes.weights_size as u64,
            compute_bytes: sizes.compute_size as u64,
            output_bytes: sizes.output_size as u64,
        }
    }
}

impl MtmdContext {
    /// What this loaded projector holds.
    #[must_use]
    pub fn memory(&self) -> ProjectorMemory {
        let mut sizes = no_sizes();
        // SAFETY: the context is alive, and the call only reads it.
        unsafe { anet_lm_sys::mtmd_get_memory_sizes(self.context.as_ptr(), &mut sizes) };
        ProjectorMemory::of(sizes)
    }
}

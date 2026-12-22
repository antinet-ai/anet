//! Inference engines that run inside anet-typed's per-model runner processes.
//!
//! An engine turns a (state, questions) request into raw option logits. Calibration and answer
//! rendering happen in `anet-typed-decision`, so engines stay small and interchangeable.

#[cfg(all(feature = "downloaded-runtime", feature = "runtime-from-bundle"))]
compile_error!(
    "the downloaded-runtime and runtime-from-bundle builds exclude each other; build the service's runner with --no-default-features --features runtime-from-bundle"
);

pub mod arbiter;
pub mod channel;
pub mod clef;
pub mod clm;
pub mod d1_omni;
pub mod decider;
pub mod decider_vision;
pub mod decima;
pub mod decision;
pub mod engine;
pub mod gliclass;
pub mod gliclass_kv;
pub mod graph;
pub mod jeeves;
pub mod kev;
pub mod llama;
#[cfg(feature = "mlx")]
pub mod mlx;
pub mod net;
pub mod nimble;
pub mod nli;
pub mod onnx;
pub mod pplx;
pub mod qwen3guard;
pub mod server;
pub mod strands;
pub mod vision;
pub mod von;

pub use engine::Engine;
pub use graph::{FileBytes, GraphInMemory, GraphSource};
pub use onnx::{Device, Encoding, ModelFiles, OnnxModel};

/// Process-wide settings the engines rely on, set before the process starts any thread. With the
/// `mlx` feature: `MLX_ENABLE_TF32=0`, which MLX reads once (see `anet_typed_mlx::disable_tf32`);
/// runner processes inherit it. With glibc: a freed block of 128 KiB or more goes back to the
/// system at once. glibc otherwise raises that size with every large block freed, and keeps
/// hundreds of megabytes that ONNX Runtime has finished with (specs/0169, TPM-2).
///
/// # Safety
///
/// Changes the process environment: call it first thing in `main`, while only one thread runs.
pub unsafe fn prepare_process() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        const RETURNED_AT_ONCE_BYTES: libc::c_int = 128 << 10;
        // SAFETY: sets one number of the C library's allocator, before any other thread runs.
        let set = unsafe { libc::mallopt(libc::M_MMAP_THRESHOLD, RETURNED_AT_ONCE_BYTES) };
        assert_eq!(
            set, 1,
            "glibc refused the size of the blocks it returns at once"
        );
    }
    #[cfg(feature = "mlx")]
    // SAFETY: the caller guarantees the process is single-threaded.
    unsafe {
        anet_typed_mlx::disable_tf32()
    };
}

/// Raw network output for one question.
#[derive(Debug, Clone)]
pub struct QuestionOutput {
    /// One logit per option, in option order.
    pub logits: Vec<f32>,
    /// Act/escalate logits, when the model has an act head.
    pub act_logits: Option<Vec<f32>>,
}

/// Raw network output for one request.
#[derive(Debug, Clone)]
pub struct Output {
    pub questions: Vec<QuestionOutput>,
    /// Encoder tokens processed, summed over questions (TypeSafe's `usage.input_tokens`).
    pub input_tokens: usize,
    /// Tokens in the serialized state, before truncation.
    pub state_tokens: usize,
    /// The state was cut to fit at least one question's sequence.
    pub state_truncated: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Decision(#[from] anet_typed_decision::Error),
    #[error("onnx runtime: {0}")]
    Ort(#[from] ort::Error),
    #[error("model files: {0}")]
    Model(String),
    #[error(transparent)]
    Image(#[from] vision::ImageError),
}

// Session builder errors carry the builder for recovery; we only need the message.
impl From<ort::Error<ort::session::builder::SessionBuilder>> for Error {
    fn from(e: ort::Error<ort::session::builder::SessionBuilder>) -> Self {
        Error::Ort(e.into())
    }
}

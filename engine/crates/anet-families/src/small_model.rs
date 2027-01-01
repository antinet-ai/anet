//! The writer of small models: the settings of each architecture are those
//! of the runtime's own test, the tensors those the runtime names for them,
//! and the vocabulary, the chat template and the context length those of
//! every other small model of the engine's tests.

use anet_test_support::small_words::{
    BEGINNING_TOKEN, CHAT_TEMPLATE, CONTEXT_LENGTH, END_TOKEN, small_vocabulary,
};
use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::sync::{Mutex, PoisonError};

/// The spread of the weights, as the runtime's test draws them.
const WEIGHT_SPREAD: f32 = 0.1;
const STATUS_OK: i32 = 0;

static WRITER: Mutex<()> = Mutex::new(());

#[repr(C)]
struct Words {
    tokens: *const *const c_char,
    token_types: *const i32,
    n_tokens: usize,
    bos_token: u32,
    eos_token: u32,
    chat_template: *const c_char,
    context_length: u32,
}

unsafe extern "C" {
    fn anet_small_model_architectures(out_names: *mut *const c_char, capacity: usize) -> usize;
    fn anet_small_model_experts_of(architecture: *const c_char) -> i32;
    fn anet_small_model_write(
        architecture: *const c_char,
        with_experts: bool,
        all_experts: bool,
        seed: u64,
        spread: f32,
        words: *const Words,
        path: *const c_char,
        out_error: *mut *mut c_char,
    ) -> i32;
}

/// Whether a small model of an architecture has layers with experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Experts {
    Never,
    /// It can be written with them and without.
    Either,
    Always,
}

/// One small model to write.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SmallModel {
    pub architecture: String,
    pub with_experts: bool,
    /// Every expert is used for every token, so that rounding cannot change
    /// which ones are (FAM-8).
    pub all_experts: bool,
    pub seed: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    #[error("{0:?} cannot be handed to the runtime as a text")]
    NotAText(String),
    #[error("the runtime wrote no small {architecture} model: {reason}")]
    Refused {
        architecture: String,
        reason: String,
    },
    #[error("the runtime could not put the weights of {0} into four bits")]
    NotQuantized(String),
}

/// The architectures a small model can be written for, by the names model
/// files carry.
pub fn architectures() -> Vec<String> {
    // SAFETY: with no room given, the call only counts.
    let count = unsafe { anet_small_model_architectures(std::ptr::null_mut(), 0) };
    let mut names = vec![std::ptr::null(); count];
    // SAFETY: the room is for `count` names, and no more are written.
    let written = unsafe { anet_small_model_architectures(names.as_mut_ptr(), names.len()) };
    names
        .iter()
        .take(written)
        // SAFETY: each name is a text of the runtime's that lives as long
        // as the program.
        .map(|name| {
            unsafe { CStr::from_ptr(*name) }
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

pub fn experts_of(architecture: &str) -> Result<Experts, WriteError> {
    let name = text(architecture)?;
    // SAFETY: the name ends with a zero byte and is only read.
    Ok(
        match unsafe { anet_small_model_experts_of(name.as_ptr()) } {
            2 => Experts::Always,
            1 => Experts::Either,
            _ => Experts::Never,
        },
    )
}

/// Architectures that no small model is checked for, each with the reason.
pub const LEFT_OUT: &[(&str, &str)] = &[
    (
        "qwen3tts",
        "it writes sound codes, whose vocabulary is fixed and not the tests'",
    ),
    ("t5", ENCODES_FIRST),
    ("cohere_asr_v2", ENCODES_FIRST),
    ("dream", BY_DIFFUSION),
    ("llada", BY_DIFFUSION),
    ("llada-moe", BY_DIFFUSION),
    ("rnd1", BY_DIFFUSION),
];
const ENCODES_FIRST: &str = "anet refuses it: it reads with an encoder before it writes";
const BY_DIFFUSION: &str = "anet refuses it: it writes its answer at once by diffusion";

/// The runtime takes no more than one expert for each token of these, so
/// they are not written with every expert used.
const ONE_EXPERT_ONLY: &[&str] = &["zaya1"];
const SEED: u64 = 192;

/// The small models an architecture is checked with: one without experts
/// where it can be written so, and one with them where it has any.
pub fn small_models_of(architecture: &str) -> Result<Vec<SmallModel>, WriteError> {
    let with_experts: &[bool] = match experts_of(architecture)? {
        Experts::Never => &[false],
        Experts::Either => &[false, true],
        Experts::Always => &[true],
    };
    Ok(with_experts
        .iter()
        .map(|with_experts| SmallModel {
            architecture: architecture.to_string(),
            with_experts: *with_experts,
            all_experts: !ONE_EXPERT_ONLY.contains(&architecture),
            seed: SEED,
        })
        .collect())
}

/// Writes the model in `file` with its weights in four bits to `quantized`.
pub fn quantize(file: &Path, quantized: &Path) -> Result<(), WriteError> {
    let source = text(&file.to_string_lossy())?;
    let target = text(&quantized.to_string_lossy())?;
    // SAFETY: the parameters are plain values, and the texts end with a
    // zero byte and live until the call returns.
    let status = unsafe {
        let mut parameters = anet_lm_sys::lm_model_quantize_default_params();
        parameters.ftype = anet_lm_sys::LM_FTYPE_MOSTLY_Q4_K_M;
        anet_lm_sys::lm_model_quantize(source.as_ptr(), target.as_ptr(), &parameters)
    };
    if status == 0 {
        return Ok(());
    }
    Err(WriteError::NotQuantized(file.display().to_string()))
}

fn text(value: &str) -> Result<CString, WriteError> {
    CString::new(value).map_err(|_| WriteError::NotAText(value.to_string()))
}

/// Writes `model` to `path`.
pub fn write(model: &SmallModel, path: &Path) -> Result<(), WriteError> {
    let vocabulary = small_vocabulary(&[]);
    let tokens = vocabulary
        .tokens
        .iter()
        .map(|token| text(token))
        .collect::<Result<Vec<_>, _>>()?;
    let token_pointers: Vec<*const c_char> = tokens.iter().map(|token| token.as_ptr()).collect();
    let chat_template = text(CHAT_TEMPLATE)?;
    let words = Words {
        tokens: token_pointers.as_ptr(),
        token_types: vocabulary.token_types.as_ptr(),
        n_tokens: token_pointers.len(),
        bos_token: BEGINNING_TOKEN,
        eos_token: END_TOKEN,
        chat_template: chat_template.as_ptr(),
        context_length: CONTEXT_LENGTH,
    };
    let architecture = text(&model.architecture)?;
    let path_text = text(&path.to_string_lossy())?;
    let mut error: *mut c_char = std::ptr::null_mut();
    // The writer cuts every model's weights from one pool of its own.
    let _one_at_a_time = WRITER.lock().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: every pointer is to a value that lives until the call
    // returns, and the texts end with a zero byte.
    let status = unsafe {
        anet_small_model_write(
            architecture.as_ptr(),
            model.with_experts,
            model.all_experts,
            model.seed,
            WEIGHT_SPREAD,
            &words,
            path_text.as_ptr(),
            &mut error,
        )
    };
    if status == STATUS_OK {
        return Ok(());
    }
    let reason = if error.is_null() {
        format!("status {status}")
    } else {
        // SAFETY: the writer hands over a text it allocated, freed once
        // below by the runtime that allocated it.
        let reason = unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned();
        // SAFETY: as above.
        unsafe { anet_lm_sys::lm_ext_string_free(error) };
        reason
    };
    Err(WriteError::Refused {
        architecture: model.architecture.clone(),
        reason,
    })
}

//! The Rust side of `bridge/bridge.h`: the runtime's devices, a model built from memory, and one
//! chat answer at a time with its pieces handed to a closure.

use std::ffi::{CStr, CString, c_char, c_int, c_void};

const MESSAGE_BYTES: usize = 2048;
const OK: c_int = 0;
const REFUSED: c_int = 1;
const END_MAX_TOKENS: c_int = 1;
const END_ABORTED: c_int = 2;

#[repr(C)]
struct Model {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bytes {
    bytes: *const c_void,
    size: usize,
}

impl Bytes {
    pub fn of(bytes: &[u8]) -> Self {
        Self {
            bytes: bytes.as_ptr().cast(),
            size: bytes.len(),
        }
    }
}

#[repr(C)]
pub struct Settings {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub has_seed: c_int,
    pub seed: u32,
}

type PieceFn = unsafe extern "C" fn(*mut c_void, *const c_char, usize) -> c_int;
type PromptedFn = unsafe extern "C" fn(*mut c_void, u32);

unsafe extern "C" {
    fn anet_lm_devices(devices_json: *mut *mut c_char, message: *mut c_char, size: usize) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn anet_lm_open(
        model_xml: Bytes,
        weights: Bytes,
        tokenizer_xml: Bytes,
        tokenizer_weights: Bytes,
        detokenizer_xml: Bytes,
        detokenizer_weights: Bytes,
        device: *const c_char,
        threads: u32,
        model: *mut *mut Model,
        message: *mut c_char,
        size: usize,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn anet_lm_generate(
        model: *mut Model,
        messages_json: *const c_char,
        extra_context_json: *const c_char,
        settings: *const Settings,
        stop_tokens: *const i64,
        stop_token_count: usize,
        on_prompted: PromptedFn,
        on_piece: PieceFn,
        context: *mut c_void,
        generated_tokens: *mut u32,
        end: *mut c_int,
        message: *mut c_char,
        size: usize,
    ) -> c_int;
    fn anet_lm_close(model: *mut Model);
    fn anet_lm_free(text: *mut c_char);
}

#[derive(Debug, thiserror::Error)]
pub enum BridgeError {
    /// The request or the model is at fault.
    #[error("{0}")]
    Refused(String),
    #[error("{0}")]
    Failed(String),
}

fn error_of(code: c_int, message: &[u8]) -> BridgeError {
    let text = CStr::from_bytes_until_nul(message)
        .map(|text| text.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "the runtime gave no message".to_string());
    if code == REFUSED {
        BridgeError::Refused(text)
    } else {
        BridgeError::Failed(text)
    }
}

fn c_string(text: &str, what: &str) -> Result<CString, BridgeError> {
    CString::new(text).map_err(|_| BridgeError::Refused(format!("{what} holds a NUL character")))
}

/// The devices the runtime lists, such as `CPU` and `GPU`.
pub fn devices() -> Result<Vec<String>, BridgeError> {
    let mut message = [0u8; MESSAGE_BYTES];
    let mut json: *mut c_char = std::ptr::null_mut();
    // SAFETY: the out-pointer and message buffer are valid for the call.
    let code = unsafe { anet_lm_devices(&mut json, message.as_mut_ptr().cast(), MESSAGE_BYTES) };
    if code != OK {
        return Err(error_of(code, &message));
    }
    // SAFETY: on success the bridge returns a NUL-terminated string it allocated.
    let text = unsafe { CStr::from_ptr(json) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: the string came from the bridge's allocator and is freed once.
    unsafe { anet_lm_free(json) };
    serde_json::from_str(&text)
        .map_err(|error| BridgeError::Failed(format!("the device list does not parse: {error}")))
}

/// A language model built from the sealed copies' memory; the memory must outlive it.
pub struct LanguageModel {
    model: *mut Model,
}

/// The six parts the runtime builds a model from.
pub struct ModelBytes<'a> {
    pub model_xml: &'a [u8],
    pub weights: &'a [u8],
    pub tokenizer_xml: &'a [u8],
    pub tokenizer_weights: &'a [u8],
    pub detokenizer_xml: &'a [u8],
    pub detokenizer_weights: &'a [u8],
}

/// How an answer ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerEnd {
    Finished,
    MaxTokens,
    Aborted,
}

struct AnswerContext<'a> {
    on_prompted: &'a mut dyn FnMut(u32),
    on_piece: &'a mut dyn FnMut(&str) -> bool,
}

unsafe extern "C" fn prompted(context: *mut c_void, prompt_tokens: u32) {
    // SAFETY: `context` is the AnswerContext `generate` passes, alive for the call.
    let context = unsafe { &mut *context.cast::<AnswerContext<'_>>() };
    (context.on_prompted)(prompt_tokens);
}

unsafe extern "C" fn piece(context: *mut c_void, text: *const c_char, length: usize) -> c_int {
    // SAFETY: `context` is the AnswerContext `generate` passes; `text` is `length` bytes the
    // runtime holds for the call.
    let context = unsafe { &mut *context.cast::<AnswerContext<'_>>() };
    let bytes = unsafe { std::slice::from_raw_parts(text.cast::<u8>(), length) };
    let text = String::from_utf8_lossy(bytes);
    c_int::from(!(context.on_piece)(&text))
}

impl LanguageModel {
    pub fn open(bytes: &ModelBytes<'_>, device: &str, threads: u32) -> Result<Self, BridgeError> {
        let device = c_string(device, "the device name")?;
        let mut message = [0u8; MESSAGE_BYTES];
        let mut model: *mut Model = std::ptr::null_mut();
        // SAFETY: every slice outlives the call, and the model keeps no pointer into the XML; the
        // weights stay mapped while the model lives (the caller's duty).
        let code = unsafe {
            anet_lm_open(
                Bytes::of(bytes.model_xml),
                Bytes::of(bytes.weights),
                Bytes::of(bytes.tokenizer_xml),
                Bytes::of(bytes.tokenizer_weights),
                Bytes::of(bytes.detokenizer_xml),
                Bytes::of(bytes.detokenizer_weights),
                device.as_ptr(),
                threads,
                &mut model,
                message.as_mut_ptr().cast(),
                MESSAGE_BYTES,
            )
        };
        if code != OK {
            return Err(error_of(code, &message));
        }
        Ok(Self { model })
    }

    /// One answer to `messages_json`; `on_prompted` gets the prompt's token count once, then
    /// `on_piece` each piece of text, returning false to stop. Returns the tokens generated and
    /// how the answer ended.
    pub fn generate(
        &mut self,
        messages_json: &str,
        extra_context_json: &str,
        settings: &Settings,
        stop_tokens: &[i64],
        on_prompted: &mut dyn FnMut(u32),
        on_piece: &mut dyn FnMut(&str) -> bool,
    ) -> Result<(u32, AnswerEnd), BridgeError> {
        let messages = c_string(messages_json, "the messages")?;
        let extra_context = c_string(extra_context_json, "the template settings")?;
        let mut context = AnswerContext {
            on_prompted,
            on_piece,
        };
        let mut message = [0u8; MESSAGE_BYTES];
        let mut generated: u32 = 0;
        let mut end: c_int = 0;
        // SAFETY: every pointer is valid for the call, and the callbacks run on this thread while
        // `context` lives.
        let code = unsafe {
            anet_lm_generate(
                self.model,
                messages.as_ptr(),
                extra_context.as_ptr(),
                settings,
                stop_tokens.as_ptr(),
                stop_tokens.len(),
                prompted,
                piece,
                (&mut context as *mut AnswerContext<'_>).cast(),
                &mut generated,
                &mut end,
                message.as_mut_ptr().cast(),
                MESSAGE_BYTES,
            )
        };
        if code != OK {
            return Err(error_of(code, &message));
        }
        let end = match end {
            END_MAX_TOKENS => AnswerEnd::MaxTokens,
            END_ABORTED => AnswerEnd::Aborted,
            _ => AnswerEnd::Finished,
        };
        Ok((generated, end))
    }
}

impl Drop for LanguageModel {
    fn drop(&mut self) {
        // SAFETY: the model came from anet_lm_open and is closed once, here.
        unsafe { anet_lm_close(self.model) };
    }
}

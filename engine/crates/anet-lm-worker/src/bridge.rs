//! The Rust side of `bridge/bridge.h`: the runtime's devices, a model built from memory, one chat
//! answer at a time with its pieces handed to a closure, and a prompt's count.

use crate::backend::{AnswerEnd, RuntimeError};
use std::ffi::{CStr, CString, c_char, c_int, c_void};

const MESSAGE_BYTES: usize = 2048;
const OK: c_int = 0;
const REFUSED: c_int = 1;
const END_FINISHED: c_int = 0;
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
    fn anet_lm_npu_driver_version(version: *mut u32, message: *mut c_char, size: usize) -> c_int;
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
        prompt_token_limit: u32,
        npu_blob_path: *const c_char,
        npu_weights_path: *const c_char,
        model: *mut *mut Model,
        message: *mut c_char,
        size: usize,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn anet_lm_generate(
        model: *mut Model,
        messages_json: *const c_char,
        extra_context_json: *const c_char,
        tools_json: *const c_char,
        json_schema: *const c_char,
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
    fn anet_lm_count(
        model: *mut Model,
        messages_json: *const c_char,
        extra_context_json: *const c_char,
        tools_json: *const c_char,
        prompt_tokens: *mut u32,
        message: *mut c_char,
        size: usize,
    ) -> c_int;
    fn anet_lm_close(model: *mut Model);
    fn anet_lm_free(text: *mut c_char);
}

fn error_of(code: c_int, message: &[u8]) -> RuntimeError {
    let text = CStr::from_bytes_until_nul(message)
        .map(|text| text.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "the runtime gave no message".to_string());
    if code == REFUSED {
        RuntimeError::Refused(text)
    } else {
        RuntimeError::Failed(text)
    }
}

fn c_string(text: &str, what: &str) -> Result<CString, RuntimeError> {
    CString::new(text).map_err(|_| RuntimeError::Refused(format!("{what} holds a NUL character")))
}

/// The pointer of an optional C string, null when absent.
fn optional_pointer(text: &Option<CString>) -> *const c_char {
    text.as_ref().map_or(std::ptr::null(), |text| text.as_ptr())
}

/// The devices the runtime lists, such as `CPU` and `GPU`.
pub fn devices() -> Result<Vec<String>, RuntimeError> {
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
        .map_err(|error| RuntimeError::Failed(format!("the device list does not parse: {error}")))
}

/// The version of this machine's NPU driver, as the runtime reads it.
pub fn npu_driver_version() -> Result<u32, RuntimeError> {
    let mut message = [0u8; MESSAGE_BYTES];
    let mut version: u32 = 0;
    // SAFETY: the out-pointer and message buffer are valid for the call.
    let code = unsafe {
        anet_lm_npu_driver_version(&mut version, message.as_mut_ptr().cast(), MESSAGE_BYTES)
    };
    if code != OK {
        return Err(error_of(code, &message));
    }
    Ok(version)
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

/// One answer's input: the messages and tools as JSON arrays, the template's settings as a JSON
/// object, the schema the answer is held to, the sampling and the tokens that end it.
pub struct AnswerInput<'a> {
    pub messages_json: &'a str,
    pub extra_context_json: &'a str,
    pub tools_json: &'a str,
    pub json_schema: Option<&'a str>,
    pub settings: &'a Settings,
    pub stop_tokens: &'a [i64],
}

/// Where the NPU's compiled blob and the model's weights are read from: the sealed copies'
/// `/proc/self/fd` names (specs/0108 INP-8).
pub struct NpuImport {
    pub blob_path: String,
    pub weights_path: String,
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
    pub fn open(
        bytes: &ModelBytes<'_>,
        device: &str,
        threads: u32,
        prompt_token_limit: u32,
        npu: Option<&NpuImport>,
    ) -> Result<Self, RuntimeError> {
        let device = c_string(device, "the device name")?;
        let blob_path = npu
            .map(|npu| c_string(&npu.blob_path, "the blob path"))
            .transpose()?;
        let weights_path = npu
            .map(|npu| c_string(&npu.weights_path, "the weights path"))
            .transpose()?;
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
                prompt_token_limit,
                optional_pointer(&blob_path),
                optional_pointer(&weights_path),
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

    /// One answer; `on_prompted` gets the prompt's token count once, then `on_piece` each piece
    /// of text, returning false to stop. Returns the tokens generated and how the answer ended.
    pub fn generate(
        &mut self,
        input: &AnswerInput<'_>,
        on_prompted: &mut dyn FnMut(u32),
        on_piece: &mut dyn FnMut(&str) -> bool,
    ) -> Result<(u32, AnswerEnd), RuntimeError> {
        let messages = c_string(input.messages_json, "the messages")?;
        let extra_context = c_string(input.extra_context_json, "the template settings")?;
        let tools = c_string(input.tools_json, "the tools")?;
        let json_schema = input
            .json_schema
            .map(|schema| c_string(schema, "the JSON schema"))
            .transpose()?;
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
                tools.as_ptr(),
                optional_pointer(&json_schema),
                input.settings,
                input.stop_tokens.as_ptr(),
                input.stop_tokens.len(),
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
            END_FINISHED => AnswerEnd::Finished,
            END_MAX_TOKENS => AnswerEnd::MaxTokens,
            END_ABORTED => AnswerEnd::Aborted,
            other => {
                return Err(RuntimeError::Failed(format!(
                    "the runtime returned an unknown answer end code {other}"
                )));
            }
        };
        Ok((generated, end))
    }

    /// The token count of the prompt the chat template renders for `messages_json` and
    /// `tools_json`, without generating.
    pub fn count(
        &mut self,
        messages_json: &str,
        extra_context_json: &str,
        tools_json: &str,
    ) -> Result<u32, RuntimeError> {
        let messages = c_string(messages_json, "the messages")?;
        let extra_context = c_string(extra_context_json, "the template settings")?;
        let tools = c_string(tools_json, "the tools")?;
        let mut message = [0u8; MESSAGE_BYTES];
        let mut prompt_tokens: u32 = 0;
        // SAFETY: every pointer is valid for the call.
        let code = unsafe {
            anet_lm_count(
                self.model,
                messages.as_ptr(),
                extra_context.as_ptr(),
                tools.as_ptr(),
                &mut prompt_tokens,
                message.as_mut_ptr().cast(),
                MESSAGE_BYTES,
            )
        };
        if code != OK {
            return Err(error_of(code, &message));
        }
        Ok(prompt_tokens)
    }
}

impl Drop for LanguageModel {
    fn drop(&mut self) {
        // SAFETY: the model came from anet_lm_open and is closed once, here.
        unsafe { anet_lm_close(self.model) };
    }
}

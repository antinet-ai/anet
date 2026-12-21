//! The Rust side of `bridge/npu_lm_bridge.h`: the NPU's presence, a model loaded from a folder of
//! links, and one chat answer at a time with its pieces handed to a closure.

use crate::backend::{AnswerEnd, RuntimeError};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;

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
    fn anet_npu_lm_devices(
        devices_json: *mut *mut c_char,
        message: *mut c_char,
        size: usize,
    ) -> c_int;
    fn anet_npu_lm_open(
        model_folder: *const c_char,
        xclbin_root: *const c_char,
        catalog_entry_json: *const c_char,
        context_tokens: u32,
        model: *mut *mut Model,
        message: *mut c_char,
        size: usize,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn anet_npu_lm_generate(
        model: *mut Model,
        messages_json: *const c_char,
        tools_json: *const c_char,
        template_settings_json: *const c_char,
        settings: *const Settings,
        on_prompted: PromptedFn,
        on_piece: PieceFn,
        context: *mut c_void,
        generated_tokens: *mut u32,
        end: *mut c_int,
        message: *mut c_char,
        size: usize,
    ) -> c_int;
    fn anet_npu_lm_close(model: *mut Model);
    fn anet_npu_lm_free(text: *mut c_char);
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

/// `["NPU"]` when the NPU opens.
pub fn devices() -> Result<Vec<String>, RuntimeError> {
    let mut message = [0u8; MESSAGE_BYTES];
    let mut json: *mut c_char = std::ptr::null_mut();
    // SAFETY: the out-pointer and message buffer are valid for the call.
    let code =
        unsafe { anet_npu_lm_devices(&mut json, message.as_mut_ptr().cast(), MESSAGE_BYTES) };
    if code != OK {
        return Err(error_of(code, &message));
    }
    // SAFETY: on success the bridge returns a NUL-terminated string it allocated.
    let text = unsafe { CStr::from_ptr(json) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: the string came from the bridge's allocator and is freed once.
    unsafe { anet_npu_lm_free(json) };
    serde_json::from_str(&text)
        .map_err(|error| RuntimeError::Failed(format!("the device list does not parse: {error}")))
}

/// A model the runtime loaded; its files were read before `open` returned.
pub struct NpuLanguageModel {
    model: *mut Model,
}

/// One answer's input: the messages and tools as JSON arrays and the template's settings as a
/// JSON object.
pub struct AnswerInput<'a> {
    pub messages_json: &'a str,
    pub tools_json: &'a str,
    pub template_settings_json: &'a str,
    pub settings: &'a Settings,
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

impl NpuLanguageModel {
    /// The model in `model_folder`, of the family its catalog entry names, at the site's context.
    pub fn open(
        model_folder: &Path,
        xclbin_root: &Path,
        catalog_entry_json: &str,
        context_tokens: u32,
    ) -> Result<Self, RuntimeError> {
        let folder = c_string(
            model_folder.to_str().ok_or_else(|| {
                RuntimeError::Failed(format!("{} is not UTF-8", model_folder.display()))
            })?,
            "the model folder",
        )?;
        let xclbins = c_string(
            xclbin_root.to_str().ok_or_else(|| {
                RuntimeError::Failed(format!("{} is not UTF-8", xclbin_root.display()))
            })?,
            "the xclbin root",
        )?;
        let catalog_entry = c_string(catalog_entry_json, "the catalog entry")?;
        let mut message = [0u8; MESSAGE_BYTES];
        let mut model: *mut Model = std::ptr::null_mut();
        // SAFETY: every pointer is valid for the call.
        let code = unsafe {
            anet_npu_lm_open(
                folder.as_ptr(),
                xclbins.as_ptr(),
                catalog_entry.as_ptr(),
                context_tokens,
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

    /// One answer from an empty context; `on_prompted` gets the prompt's token count once, then
    /// `on_piece` each piece of text, returning false to stop.
    pub fn generate(
        &mut self,
        input: &AnswerInput<'_>,
        on_prompted: &mut dyn FnMut(u32),
        on_piece: &mut dyn FnMut(&str) -> bool,
    ) -> Result<(u32, AnswerEnd), RuntimeError> {
        let messages = c_string(input.messages_json, "the messages")?;
        let tools = c_string(input.tools_json, "the tools")?;
        let template_settings = c_string(input.template_settings_json, "the template settings")?;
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
            anet_npu_lm_generate(
                self.model,
                messages.as_ptr(),
                tools.as_ptr(),
                template_settings.as_ptr(),
                input.settings,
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
}

impl Drop for NpuLanguageModel {
    fn drop(&mut self) {
        // SAFETY: the model came from anet_npu_lm_open and is closed once, here.
        unsafe { anet_npu_lm_close(self.model) };
    }
}

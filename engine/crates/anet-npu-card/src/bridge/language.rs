//! Language models on the card through the chat library (specs/0092, specs/0094, specs/0095).

use super::{BridgeError, MESSAGE_BYTES, OK, error_from, take_json};
use anet_worker_protocol::{GeneratedCall, GenerationEnd, GenerationSettings};
use serde::Deserialize;
use std::ffi::{CString, c_char, c_int, c_void};

const END_MAX_TOKENS: c_int = 1;
const END_FINISHED: c_int = 2;

#[repr(C)]
struct RawLanguageModel {
    _private: [u8; 0],
}

#[repr(C)]
pub(super) struct RawGenerationSettings {
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    has_top_p: c_int,
    top_k: u32,
    has_top_k: c_int,
    seed: u32,
    has_seed: c_int,
}

pub(super) type PieceCallback = unsafe extern "C" fn(*mut c_void, *const c_char, usize) -> c_int;
pub(super) type PromptedCallback = unsafe extern "C" fn(*mut c_void, u32, u32) -> c_int;

pub(super) fn raw_settings(settings: &GenerationSettings) -> RawGenerationSettings {
    RawGenerationSettings {
        max_tokens: settings.max_tokens,
        temperature: settings.temperature,
        top_p: settings.top_p.unwrap_or(0.0),
        has_top_p: c_int::from(settings.top_p.is_some()),
        top_k: settings.top_k.unwrap_or(0),
        has_top_k: c_int::from(settings.top_k.is_some()),
        seed: settings.seed.unwrap_or(0),
        has_seed: c_int::from(settings.seed.is_some()),
    }
}

pub(super) fn end_of(end: c_int) -> GenerationEnd {
    match end {
        END_MAX_TOKENS => GenerationEnd::MaxTokens,
        END_FINISHED => GenerationEnd::Finished,
        _ => GenerationEnd::Aborted,
    }
}

unsafe extern "C" {
    fn anet_card_lm_describe(
        bytes: *const c_void,
        size: usize,
        description_json: *mut *mut c_char,
        message: *mut c_char,
        message_size: usize,
    ) -> c_int;
    fn anet_card_lm_open(
        bytes: *const c_void,
        size: usize,
        model: *mut *mut RawLanguageModel,
        message: *mut c_char,
        message_size: usize,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn anet_card_lm_generate(
        model: *mut RawLanguageModel,
        messages: *const *const c_char,
        message_count: usize,
        tools: *const *const c_char,
        tool_count: usize,
        template_settings_json: *const c_char,
        fresh: c_int,
        settings: *const RawGenerationSettings,
        on_piece: PieceCallback,
        on_prompted: PromptedCallback,
        context: *mut c_void,
        end: *mut c_int,
        pieces: *mut u32,
        tool_calls_json: *mut *mut c_char,
        message: *mut c_char,
        message_size: usize,
    ) -> c_int;
    fn anet_card_lm_close(model: *mut RawLanguageModel);
}

/// A compiled language model as the bridge reads it without a card.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LanguageDescription {
    /// Whether the model's configuration names an image pad token (specs/0096 CVL-2).
    pub vision: bool,
    /// Whether it names mel bins and task tokens: a speech-to-text model (specs/0097 CST-2).
    pub speech: bool,
    pub resources: Vec<String>,
    pub chunks: u64,
    pub bytes: u64,
}

pub fn describe(bytes: &[u8]) -> Result<LanguageDescription, BridgeError> {
    let mut message = [0 as c_char; MESSAGE_BYTES];
    let mut description: *mut c_char = std::ptr::null_mut();
    // SAFETY: the bytes outlive the call; the out-pointers are valid for it.
    let code = unsafe {
        anet_card_lm_describe(
            bytes.as_ptr().cast(),
            bytes.len(),
            &mut description,
            message.as_mut_ptr(),
            MESSAGE_BYTES,
        )
    };
    if code != OK {
        return Err(error_from(code, &message));
    }
    take_json(description)
}

/// What one answer reports as it runs: the prompt's counts once, then each piece's bytes; false
/// from either stops the answer.
pub trait AnswerSink {
    fn prompted(&mut self, prompt_tokens: u32, cached_tokens: u32) -> bool;
    fn piece(&mut self, bytes: &[u8]) -> bool;
}

/// What one answer reads: the chat messages and the tools as JSON for the model's template,
/// and the template settings as a JSON object.
pub struct AnswerPrompt<'a> {
    pub messages: &'a [String],
    pub tools: &'a [String],
    pub template_settings_json: &'a str,
}

/// A language model loaded on the card.
pub struct LanguageModel {
    raw: *mut RawLanguageModel,
}

pub(super) unsafe extern "C" fn forward_piece(
    context: *mut c_void,
    text: *const c_char,
    length: usize,
) -> c_int {
    // SAFETY: `context` is the `&mut &mut dyn AnswerSink` `generate` passed, alive for the
    // whole call, and `text` holds `length` bytes for the duration of this callback.
    let sink = unsafe { &mut *context.cast::<&mut dyn AnswerSink>() };
    let bytes = unsafe { std::slice::from_raw_parts(text.cast::<u8>(), length) };
    if sink.piece(bytes) { 0 } else { 1 }
}

pub(super) unsafe extern "C" fn forward_prompted(
    context: *mut c_void,
    prompt_tokens: u32,
    cached_tokens: u32,
) -> c_int {
    // SAFETY: as for `forward_piece`.
    let sink = unsafe { &mut *context.cast::<&mut dyn AnswerSink>() };
    if sink.prompted(prompt_tokens, cached_tokens) {
        0
    } else {
        1
    }
}

impl LanguageModel {
    /// Loads the model on the card from `bytes`, which must stay mapped while the model lives.
    pub fn open(bytes: &[u8]) -> Result<Self, BridgeError> {
        let mut message = [0 as c_char; MESSAGE_BYTES];
        let mut raw: *mut RawLanguageModel = std::ptr::null_mut();
        // SAFETY: the bytes outlive the model (the worker keeps the mapping with it), and the
        // out-pointers are valid for the call.
        let code = unsafe {
            anet_card_lm_open(
                bytes.as_ptr().cast(),
                bytes.len(),
                &mut raw,
                message.as_mut_ptr(),
                MESSAGE_BYTES,
            )
        };
        if code != OK {
            return Err(error_from(code, &message));
        }
        Ok(Self { raw })
    }

    /// One answer and the tool calls parsed from it; `fresh` clears the card's context and
    /// sets the template settings first.
    pub fn generate(
        &mut self,
        prompt: &AnswerPrompt<'_>,
        fresh: bool,
        settings: &GenerationSettings,
        sink: &mut dyn AnswerSink,
    ) -> Result<(GenerationEnd, u32, Vec<GeneratedCall>), BridgeError> {
        let to_c = |text: &str| {
            CString::new(text).map_err(|_| {
                BridgeError::Failed("a chat message or tool holds a NUL byte".to_string())
            })
        };
        let owned = prompt
            .messages
            .iter()
            .map(|message| to_c(message))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers: Vec<*const c_char> = owned.iter().map(|text| text.as_ptr()).collect();
        let owned_tools = prompt
            .tools
            .iter()
            .map(|tool| to_c(tool))
            .collect::<Result<Vec<_>, _>>()?;
        let tool_pointers: Vec<*const c_char> =
            owned_tools.iter().map(|text| text.as_ptr()).collect();
        let template_settings_json = prompt.template_settings_json;
        let template = to_c(template_settings_json)?;
        let raw_settings = raw_settings(settings);
        let mut end: c_int = 0;
        let mut pieces: u32 = 0;
        let mut tool_calls: *mut c_char = std::ptr::null_mut();
        let mut message = [0 as c_char; MESSAGE_BYTES];
        let mut sink = sink;
        let context: *mut &mut dyn AnswerSink = &mut sink;
        // SAFETY: every pointer outlives the call; `context` points at `sink`, which the
        // callbacks borrow only while the call runs.
        let code = unsafe {
            anet_card_lm_generate(
                self.raw,
                pointers.as_ptr(),
                pointers.len(),
                tool_pointers.as_ptr(),
                tool_pointers.len(),
                template.as_ptr(),
                c_int::from(fresh),
                &raw_settings,
                forward_piece,
                forward_prompted,
                context.cast(),
                &mut end,
                &mut pieces,
                &mut tool_calls,
                message.as_mut_ptr(),
                MESSAGE_BYTES,
            )
        };
        if code != OK {
            return Err(error_from(code, &message));
        }
        Ok((end_of(end), pieces, take_json(tool_calls)?))
    }
}

impl Drop for LanguageModel {
    fn drop(&mut self) {
        // SAFETY: the pointer came from anet_card_lm_open and is closed once, here.
        unsafe { anet_card_lm_close(self.raw) };
    }
}

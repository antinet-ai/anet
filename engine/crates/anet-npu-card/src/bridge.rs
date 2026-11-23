//! The C interface of `bridge/bridge.cc` (specs/0088, Design), wrapped so the worker never handles
//! a raw pointer: one call to list the cards, one to read a compiled model, and a model on the card
//! that runs frames and closes itself when dropped.

use crate::protocol::{RefusalCode, StreamDescription};
use serde::Deserialize;
use std::ffi::{CStr, CString, c_char, c_int, c_void};

const MESSAGE_BYTES: usize = 1024;

const OK: c_int = 0;
const NOT_A_COMPILED_MODEL: c_int = 1;
const NO_CARD: c_int = 2;
const WRONG_ARCHITECTURE: c_int = 3;
const INVALID_INPUT: c_int = 5;

#[repr(C)]
struct RawModel {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn anet_card_scan(cards_json: *mut *mut c_char, message: *mut c_char, size: usize) -> c_int;
    fn anet_card_describe(
        bytes: *const c_void,
        size: usize,
        description_json: *mut *mut c_char,
        message: *mut c_char,
        message_size: usize,
    ) -> c_int;
    fn anet_card_open(
        bytes: *const c_void,
        size: usize,
        model: *mut *mut RawModel,
        card_json: *mut *mut c_char,
        message: *mut c_char,
        message_size: usize,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn anet_card_run(
        model: *mut RawModel,
        input_names: *const *const c_char,
        inputs: *const *const f32,
        input_bytes: *const usize,
        input_count: usize,
        output_names: *const *const c_char,
        outputs: *const *mut f32,
        output_bytes: *const usize,
        output_count: usize,
        message: *mut c_char,
        message_size: usize,
    ) -> c_int;
    fn anet_card_close(model: *mut RawModel);
    fn anet_card_free_string(string: *mut c_char);
}

/// What the bridge refused or failed with: a refusal the request or the machine is at fault for,
/// or a failure of the runtime.
#[derive(Debug)]
pub enum BridgeError {
    Refused { code: RefusalCode, message: String },
    Failed(String),
}

/// A compiled model as the bridge reads it without a card.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Description {
    pub compiled_for: Vec<String>,
    pub inputs: Vec<StreamDescription>,
    pub outputs: Vec<StreamDescription>,
}

fn error_from(code: c_int, message: &[c_char; MESSAGE_BYTES]) -> BridgeError {
    // SAFETY: the bridge writes a NUL-terminated message with snprintf, which always terminates
    // within the size it is given; the buffer starts zeroed for codes that write nothing.
    let text = unsafe { CStr::from_ptr(message.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let refusal = match code {
        NOT_A_COMPILED_MODEL => Some(RefusalCode::NotACompiledModel),
        NO_CARD => Some(RefusalCode::NoCard),
        WRONG_ARCHITECTURE => Some(RefusalCode::WrongArchitecture),
        INVALID_INPUT => Some(RefusalCode::InvalidInput),
        _ => None,
    };
    match refusal {
        Some(code) => BridgeError::Refused {
            code,
            message: text,
        },
        None => BridgeError::Failed(text),
    }
}

/// Takes a string the bridge allocated, parses it as JSON and frees it.
fn take_json<T: for<'de> Deserialize<'de>>(string: *mut c_char) -> Result<T, BridgeError> {
    if string.is_null() {
        return Err(BridgeError::Failed(
            "the bridge returned no description".to_string(),
        ));
    }
    // SAFETY: the bridge returned a NUL-terminated string it allocated; it is read once here and
    // freed by the bridge's own free function.
    let bytes = unsafe { CStr::from_ptr(string) }.to_bytes().to_vec();
    unsafe { anet_card_free_string(string) };
    serde_json::from_slice(&bytes).map_err(|error| {
        BridgeError::Failed(format!("the bridge's description does not parse: {error}"))
    })
}

/// The architecture of each card present.
pub fn scan() -> Result<Vec<String>, BridgeError> {
    let mut message = [0 as c_char; MESSAGE_BYTES];
    let mut cards: *mut c_char = std::ptr::null_mut();
    // SAFETY: both out-pointers are valid for the call; the bridge writes at most MESSAGE_BYTES.
    let code = unsafe { anet_card_scan(&mut cards, message.as_mut_ptr(), MESSAGE_BYTES) };
    if code != OK {
        return Err(error_from(code, &message));
    }
    take_json(cards)
}

pub fn describe(bytes: &[u8]) -> Result<Description, BridgeError> {
    let mut message = [0 as c_char; MESSAGE_BYTES];
    let mut description: *mut c_char = std::ptr::null_mut();
    // SAFETY: the bytes outlive the call, and the runtime copies what it keeps.
    let code = unsafe {
        anet_card_describe(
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

/// A compiled model configured on a card.
pub struct CardModel {
    raw: *mut RawModel,
}

impl CardModel {
    /// Configures the model on the first card; answers the model and that card's architecture.
    pub fn open(bytes: &[u8]) -> Result<(Self, String), BridgeError> {
        let mut message = [0 as c_char; MESSAGE_BYTES];
        let mut raw: *mut RawModel = std::ptr::null_mut();
        let mut card: *mut c_char = std::ptr::null_mut();
        // SAFETY: the bytes outlive the call, the runtime copies them, and the out-pointers are
        // valid for the call.
        let code = unsafe {
            anet_card_open(
                bytes.as_ptr().cast(),
                bytes.len(),
                &mut raw,
                &mut card,
                message.as_mut_ptr(),
                MESSAGE_BYTES,
            )
        };
        if code != OK {
            return Err(error_from(code, &message));
        }
        let model = Self { raw };
        let card: String = take_json(card)?;
        Ok((model, card))
    }

    /// One frame. Each input and output is a stream name and its float32 values; the bridge checks
    /// every size against the configured model before the runtime touches a buffer.
    pub fn run(
        &mut self,
        inputs: &[(&str, &[f32])],
        outputs: &mut [(&str, Vec<f32>)],
    ) -> Result<(), BridgeError> {
        let to_c = |name: &str| {
            CString::new(name)
                .map_err(|_| BridgeError::Failed(format!("stream name {name:?} holds a NUL byte")))
        };
        let input_names = inputs
            .iter()
            .map(|(name, _)| to_c(name))
            .collect::<Result<Vec<_>, _>>()?;
        let output_names = outputs
            .iter()
            .map(|(name, _)| to_c(name))
            .collect::<Result<Vec<_>, _>>()?;
        let input_name_pointers: Vec<*const c_char> =
            input_names.iter().map(|name| name.as_ptr()).collect();
        let output_name_pointers: Vec<*const c_char> =
            output_names.iter().map(|name| name.as_ptr()).collect();
        let input_pointers: Vec<*const f32> =
            inputs.iter().map(|(_, values)| values.as_ptr()).collect();
        let input_bytes: Vec<usize> = inputs
            .iter()
            .map(|(_, values)| std::mem::size_of_val(*values))
            .collect();
        let output_bytes: Vec<usize> = outputs
            .iter()
            .map(|(_, values)| std::mem::size_of_val(values.as_slice()))
            .collect();
        let output_pointers: Vec<*mut f32> = outputs
            .iter_mut()
            .map(|(_, values)| values.as_mut_ptr())
            .collect();
        let mut message = [0 as c_char; MESSAGE_BYTES];
        // SAFETY: every array has the count passed with it and outlives the call; each buffer's
        // size is passed beside it, and the bridge refuses any that is not one whole frame.
        let code = unsafe {
            anet_card_run(
                self.raw,
                input_name_pointers.as_ptr(),
                input_pointers.as_ptr(),
                input_bytes.as_ptr(),
                inputs.len(),
                output_name_pointers.as_ptr(),
                output_pointers.as_ptr(),
                output_bytes.as_ptr(),
                outputs.len(),
                message.as_mut_ptr(),
                MESSAGE_BYTES,
            )
        };
        if code != OK {
            return Err(error_from(code, &message));
        }
        Ok(())
    }
}

impl Drop for CardModel {
    fn drop(&mut self) {
        // SAFETY: the pointer came from anet_card_open and is closed once, here.
        unsafe { anet_card_close(self.raw) };
    }
}

/// Language models on the card (specs/0092, specs/0094), on runtime line 5 only.
#[cfg(card_language_models)]
mod language {
    use super::{BridgeError, MESSAGE_BYTES, OK, error_from, take_json};
    use crate::protocol::{GeneratedCall, GenerationEnd, GenerationSettings};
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

    pub(super) type PieceCallback =
        unsafe extern "C" fn(*mut c_void, *const c_char, usize) -> c_int;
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
}

#[cfg(card_language_models)]
pub use language::{AnswerPrompt, AnswerSink, LanguageModel, describe as describe_language};
#[cfg(card_language_models)]
pub use vision::VisionModel;

#[cfg(card_language_models)]
mod vision {
    use super::language::{AnswerSink, forward_piece, forward_prompted, raw_settings};
    use super::{BridgeError, MESSAGE_BYTES, OK, error_from};
    use crate::protocol::{Frame, GenerationEnd, GenerationSettings};
    use std::ffi::{CString, c_char, c_int, c_void};

    #[repr(C)]
    struct RawVisionModel {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct RawFrame {
        width: u32,
        height: u32,
    }

    unsafe extern "C" {
        fn anet_card_vlm_open(
            bytes: *const c_void,
            size: usize,
            model: *mut *mut RawVisionModel,
            frame: *mut RawFrame,
            message: *mut c_char,
            message_size: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        fn anet_card_vlm_generate(
            model: *mut RawVisionModel,
            messages: *const *const c_char,
            message_count: usize,
            frames: *const *const c_void,
            frame_count: usize,
            settings: *const super::language::RawGenerationSettings,
            on_piece: super::language::PieceCallback,
            on_prompted: super::language::PromptedCallback,
            context: *mut c_void,
            end: *mut c_int,
            pieces: *mut u32,
            message: *mut c_char,
            message_size: usize,
        ) -> c_int;
        fn anet_card_vlm_close(model: *mut RawVisionModel);
    }

    /// A vision-language model loaded on the card (specs/0096).
    pub struct VisionModel {
        raw: *mut RawVisionModel,
        frame: Frame,
    }

    impl VisionModel {
        /// Loads the model on the card from `bytes`, which must stay mapped while the model lives.
        pub fn open(bytes: &[u8]) -> Result<Self, BridgeError> {
            let mut message = [0 as c_char; MESSAGE_BYTES];
            let mut raw: *mut RawVisionModel = std::ptr::null_mut();
            let mut frame = RawFrame {
                width: 0,
                height: 0,
            };
            // SAFETY: the bytes outlive the model (the worker keeps the mapping with it), and the
            // out-pointers are valid for the call.
            let code = unsafe {
                anet_card_vlm_open(
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    &mut raw,
                    &mut frame,
                    message.as_mut_ptr(),
                    MESSAGE_BYTES,
                )
            };
            if code != OK {
                return Err(error_from(code, &message));
            }
            Ok(Self {
                raw,
                frame: Frame {
                    width: frame.width,
                    height: frame.height,
                },
            })
        }

        pub fn frame(&self) -> Frame {
            self.frame
        }

        /// One answer on a cleared context; each frame must hold `frame().bytes()` bytes.
        pub fn generate(
            &mut self,
            messages: &[String],
            frames: &[Vec<u8>],
            settings: &GenerationSettings,
            sink: &mut dyn AnswerSink,
        ) -> Result<(GenerationEnd, u32), BridgeError> {
            let expected = self.frame.bytes();
            if let Some(frame) = frames.iter().find(|frame| frame.len() as u64 != expected) {
                return Err(BridgeError::Refused {
                    code: crate::protocol::RefusalCode::InvalidInput,
                    message: format!(
                        "a frame of {} bytes was sent; the model takes {}x{} RGB frames of {expected}",
                        frame.len(),
                        self.frame.width,
                        self.frame.height
                    ),
                });
            }
            let owned = messages
                .iter()
                .map(|message| {
                    CString::new(message.as_str()).map_err(|_| {
                        BridgeError::Failed("a chat message holds a NUL byte".to_string())
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let pointers: Vec<*const c_char> = owned.iter().map(|text| text.as_ptr()).collect();
            let frame_pointers: Vec<*const c_void> =
                frames.iter().map(|frame| frame.as_ptr().cast()).collect();
            let settings = raw_settings(settings);
            let mut end: c_int = 0;
            let mut pieces: u32 = 0;
            let mut message = [0 as c_char; MESSAGE_BYTES];
            let mut sink = sink;
            let context: *mut &mut dyn AnswerSink = &mut sink;
            // SAFETY: every pointer outlives the call, each frame holds the frame's bytes (checked
            // above), and `context` points at `sink`, which the callbacks borrow only during it.
            let code = unsafe {
                anet_card_vlm_generate(
                    self.raw,
                    pointers.as_ptr(),
                    pointers.len(),
                    frame_pointers.as_ptr(),
                    frame_pointers.len(),
                    &settings,
                    forward_piece,
                    forward_prompted,
                    context.cast(),
                    &mut end,
                    &mut pieces,
                    message.as_mut_ptr(),
                    MESSAGE_BYTES,
                )
            };
            if code != OK {
                return Err(error_from(code, &message));
            }
            Ok((super::language::end_of(end), pieces))
        }
    }

    impl Drop for VisionModel {
        fn drop(&mut self) {
            // SAFETY: the pointer came from anet_card_vlm_open and is closed once, here.
            unsafe { anet_card_vlm_close(self.raw) };
        }
    }
}

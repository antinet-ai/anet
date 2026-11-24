//! The C interface of `bridge/bridge.cc` (specs/0088, Design), wrapped so the worker never handles
//! a raw pointer: one call to list the cards, one to read a compiled model, and a model on the card
//! that runs frames and closes itself when dropped.

use anet_worker_protocol::{RefusalCode, StreamDescription};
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
mod language;

#[cfg(card_language_models)]
pub use language::{AnswerPrompt, AnswerSink, LanguageModel, describe as describe_language};
#[cfg(card_language_models)]
pub use speech::SpeechModel;
#[cfg(card_language_models)]
pub use vision::VisionModel;

#[cfg(card_language_models)]
mod speech;

#[cfg(card_language_models)]
mod vision;

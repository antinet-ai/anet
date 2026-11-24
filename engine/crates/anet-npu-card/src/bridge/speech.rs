//! Speech-to-text models on the card (specs/0097).

use super::{BridgeError, MESSAGE_BYTES, OK, error_from, take_json};
use anet_worker_protocol::{SpeechSegment, SpeechTask};
use std::ffi::{CString, c_char, c_int, c_void};

#[repr(C)]
struct RawSpeechModel {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn anet_card_stt_open(
        bytes: *const c_void,
        size: usize,
        model: *mut *mut RawSpeechModel,
        message: *mut c_char,
        message_size: usize,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn anet_card_stt_transcribe(
        model: *mut RawSpeechModel,
        samples: *const f32,
        sample_count: usize,
        translate: c_int,
        language: *const c_char,
        segments_json: *mut *mut c_char,
        message: *mut c_char,
        message_size: usize,
    ) -> c_int;
    fn anet_card_stt_close(model: *mut RawSpeechModel);
}

/// A speech-to-text model loaded on the card (specs/0097).
pub struct SpeechModel {
    raw: *mut RawSpeechModel,
}

impl SpeechModel {
    /// Loads the model on the card from `bytes`, which must stay mapped while the model lives.
    pub fn open(bytes: &[u8]) -> Result<Self, BridgeError> {
        let mut message = [0 as c_char; MESSAGE_BYTES];
        let mut raw: *mut RawSpeechModel = std::ptr::null_mut();
        // SAFETY: the bytes outlive the model (the worker keeps the mapping with it), and the
        // out-pointers are valid for the call.
        let code = unsafe {
            anet_card_stt_open(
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

    /// The segments of one clip of 16 kHz mono samples.
    pub fn transcribe(
        &mut self,
        samples: &[f32],
        task: SpeechTask,
        language: Option<&str>,
    ) -> Result<Vec<SpeechSegment>, BridgeError> {
        let language = language
            .map(|code| {
                CString::new(code)
                    .map_err(|_| BridgeError::Failed("a language holds a NUL byte".to_string()))
            })
            .transpose()?;
        let mut segments: *mut c_char = std::ptr::null_mut();
        let mut message = [0 as c_char; MESSAGE_BYTES];
        // SAFETY: the samples and the language outlive the call; the out-pointers are valid.
        let code = unsafe {
            anet_card_stt_transcribe(
                self.raw,
                samples.as_ptr(),
                samples.len(),
                c_int::from(task == SpeechTask::Translate),
                language
                    .as_ref()
                    .map_or(std::ptr::null(), |code| code.as_ptr()),
                &mut segments,
                message.as_mut_ptr(),
                MESSAGE_BYTES,
            )
        };
        if code != OK {
            return Err(error_from(code, &message));
        }
        take_json(segments)
    }
}

impl Drop for SpeechModel {
    fn drop(&mut self) {
        // SAFETY: the pointer came from anet_card_stt_open and is closed once, here.
        unsafe { anet_card_stt_close(self.raw) };
    }
}

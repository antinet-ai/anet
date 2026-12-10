//! Vision-language models on the card (specs/0096).

use super::language::{AnswerSink, forward_piece, forward_prompted, raw_settings};
use super::{BridgeError, MESSAGE_BYTES, OK, error_from};
use anet_worker_protocol::{Frame, GenerationEnd, GenerationSettings};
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
                code: anet_worker_protocol::RefusalCode::InvalidInput,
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
                CString::new(message.as_str())
                    .map_err(|_| BridgeError::Failed("a chat message holds a NUL byte".to_string()))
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
        Ok((super::language::end_of(end)?.reported(), pieces))
    }
}

impl Drop for VisionModel {
    fn drop(&mut self) {
        // SAFETY: the pointer came from anet_card_vlm_open and is closed once, here.
        unsafe { anet_card_vlm_close(self.raw) };
    }
}

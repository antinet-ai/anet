//! The format in which a model calls tools, read from its chat template: rendering a conversation
//! with tools, and reading the calls back from an answer (specs/0170).
//!
//! Conversations, rendered results and answers cross this boundary as JSON text. The errors name
//! the step that failed and never quote what was being read.

use std::ffi::{c_char, CStr, CString, NulError};
use std::ptr::NonNull;

use crate::model::LmModel;
use crate::sampling::LmSampler;
use crate::status_is_ok;
use crate::token::data_array::LmTokenDataArray;
use crate::token::LmToken;

/// A step of the chat library that failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ToolFormatError {
    /// The chat template could not be read.
    #[error("the chat template cannot be read")]
    Template,
    /// The conversation could not be rendered, or no grammar could be built for its tools.
    #[error("the conversation and its tools cannot be rendered in the model's tool format")]
    Render,
    /// The answer does not follow the model's tool format.
    #[error("the answer does not follow the model's tool format")]
    Answer,
    /// The grammar of the calls could not be applied to the candidates.
    #[error("the grammar of the tool calls cannot go on")]
    Grammar,
    /// A text for the library contains a NUL byte.
    #[error("a text for the chat library contains a NUL byte")]
    NulByte,
    /// The library returned text that is not UTF-8.
    #[error("the chat library returned text that is not UTF-8")]
    NotUtf8,
}

impl From<NulError> for ToolFormatError {
    fn from(_: NulError) -> Self {
        Self::NulByte
    }
}

/// A chat template, read for its model's tool format.
#[derive(Debug)]
pub struct ToolFormat {
    raw: NonNull<anet_lm_sys::lm_ext_chat_format>,
}

// SAFETY: the library reads the format and never changes it after it is built, and nothing in it
// belongs to the thread that built it.
unsafe impl Send for ToolFormat {}

impl ToolFormat {
    /// Reads `template`, with the texts of the model's first and last token. With the model, its
    /// control tokens mark a call, and text that only spells one does not; without it, as where
    /// only a file's header is read, the text decides.
    ///
    /// # Errors
    ///
    /// Returns an error when the library cannot read the template.
    pub fn new(
        template: &str,
        bos_token: &str,
        eos_token: &str,
        model: Option<&LmModel>,
    ) -> Result<Self, ToolFormatError> {
        let template = CString::new(template)?;
        let bos_token = CString::new(bos_token)?;
        let eos_token = CString::new(eos_token)?;
        let mut raw = std::ptr::null_mut();
        let status = unsafe {
            anet_lm_sys::lm_ext_chat_format_init(
                model.map_or(std::ptr::null(), LmModel::vocab_ptr),
                template.as_ptr(),
                bos_token.as_ptr(),
                eos_token.as_ptr(),
                &mut raw,
            )
        };
        if !status_is_ok(status) {
            return Err(ToolFormatError::Template);
        }
        NonNull::new(raw)
            .map(|raw| Self { raw })
            .ok_or(ToolFormatError::Template)
    }

    /// The efforts the template tells apart and those it refuses, as JSON with
    /// `levels` and `refused`.
    ///
    /// # Errors
    ///
    /// Returns an error when the library cannot try the template.
    pub fn efforts(&self) -> Result<String, ToolFormatError> {
        let mut efforts = std::ptr::null_mut();
        let status =
            unsafe { anet_lm_sys::lm_ext_chat_format_efforts(self.raw.as_ptr(), &mut efforts) };
        library_text(status, efforts, ToolFormatError::Template)
    }

    /// Renders the conversation of `request_json`.
    ///
    /// # Errors
    ///
    /// Returns an error when the template refuses the conversation or no grammar can be built for
    /// its tools.
    pub fn render(&self, request_json: &str) -> Result<RenderedTools, ToolFormatError> {
        let request_json = CString::new(request_json)?;
        let mut rendered = std::ptr::null_mut();
        let mut reader = std::ptr::null_mut();
        let status = unsafe {
            anet_lm_sys::lm_ext_chat_format_render(
                self.raw.as_ptr(),
                request_json.as_ptr(),
                &mut rendered,
                &mut reader,
            )
        };
        let reader = NonNull::new(reader).map(|raw| ToolAnswerReader { raw });
        let json = library_text(status, rendered, ToolFormatError::Render)?;
        let reader = reader.ok_or(ToolFormatError::Render)?;
        Ok(RenderedTools { json, reader })
    }
}

impl Drop for ToolFormat {
    fn drop(&mut self) {
        unsafe { anet_lm_sys::lm_ext_chat_format_free(self.raw.as_ptr()) }
    }
}

/// A conversation with its tools, rendered in the model's tool format.
#[derive(Debug)]
pub struct RenderedTools {
    /// The prompt, and the grammar of the calls with its triggers, as JSON.
    pub json: String,
    /// What reads the answers to this conversation.
    pub reader: ToolAnswerReader,
}

/// Reads the answers to one rendered conversation.
#[derive(Debug)]
pub struct ToolAnswerReader {
    raw: NonNull<anet_lm_sys::lm_ext_chat_reader>,
}

// SAFETY: as for `ToolFormat`.
unsafe impl Send for ToolAnswerReader {}

impl ToolAnswerReader {
    /// Reads the whole answer, or the answer so far when `is_partial`, and returns its content,
    /// reasoning and calls as JSON. The token `tokens[i]` ends at byte `token_ends[i]` of it.
    ///
    /// # Errors
    ///
    /// Returns an error when the answer does not follow the format, or nests too deeply.
    pub fn read(
        &self,
        answer: &str,
        tokens: &[LmToken],
        token_ends: &[usize],
        is_partial: bool,
    ) -> Result<String, ToolFormatError> {
        assert_eq!(tokens.len(), token_ends.len(), "every token has an end");
        let mut message = std::ptr::null_mut();
        let status = unsafe {
            anet_lm_sys::lm_ext_chat_reader_read(
                self.raw.as_ptr(),
                answer.as_ptr().cast(),
                answer.len(),
                tokens.as_ptr().cast::<anet_lm_sys::lm_token>(),
                token_ends.as_ptr(),
                tokens.len(),
                is_partial,
                &mut message,
            )
        };
        library_text(status, message, ToolFormatError::Answer)
    }
}

impl Drop for ToolAnswerReader {
    fn drop(&mut self) {
        unsafe { anet_lm_sys::lm_ext_chat_reader_free(self.raw.as_ptr()) }
    }
}

impl LmSampler {
    /// Applies a grammar to `candidates`. A grammar's checks throw, which [`Self::apply`] would
    /// carry into Rust.
    ///
    /// # Errors
    ///
    /// Returns an error when the grammar has no way to continue.
    pub fn try_apply(&self, candidates: &mut LmTokenDataArray) -> Result<(), ToolFormatError> {
        let status = unsafe {
            candidates.modify_as_c_lm_token_data_array(|candidates| {
                anet_lm_sys::lm_ext_sampler_apply(self.sampler, candidates)
            })
        };
        if status_is_ok(status) {
            Ok(())
        } else {
            Err(ToolFormatError::Grammar)
        }
    }
}

/// Takes a text the library allocated, or `failure` when the call did not succeed.
fn library_text(
    status: anet_lm_sys::lm_ext_status,
    text: *mut c_char,
    failure: ToolFormatError,
) -> Result<String, ToolFormatError> {
    if !status_is_ok(status) || text.is_null() {
        return Err(failure);
    }
    let owned = unsafe { CStr::from_ptr(text) }
        .to_str()
        .map(str::to_string)
        .map_err(|_| ToolFormatError::NotUtf8);
    unsafe { anet_lm_sys::lm_ext_string_free(text) };
    owned
}

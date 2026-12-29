//! A safe wrapper around `lm_model`.
use std::ffi::{c_char, CStr, CString};
use std::num::NonZeroU16;
use std::os::raw::c_int;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::slice;
use std::str::Utf8Error;

use crate::backend::LmBackend;
use crate::context::params::LmContextParams;
use crate::context::LmContext;
use crate::model::params::LmModelParams;
use crate::sampling::LmSampler;
use crate::token::LmToken;
use crate::token_type::{LmTokenAttr, LmTokenAttrs};
use crate::{
    ApplyChatTemplateError, ChatTemplateError, LmContextLoadError, LmLoraAdapterInitError,
    LmModelLoadError, MetaValError, NewLmChatMessageError, StringToTokenError, TokenToStringError,
};

pub mod params;

/// The start of a model file, up to its weights at least.
#[derive(Clone, Copy, Debug)]
pub struct ModelHeader<'a> {
    pub bytes: &'a [u8],
    /// The size of the whole file.
    pub file_bytes: u64,
}

/// A safe wrapper around `lm_model`.
#[derive(Debug)]
#[repr(transparent)]
#[allow(clippy::module_name_repetitions)]
pub struct LmModel {
    pub(crate) model: NonNull<anet_lm_sys::lm_model>,
}

/// A safe wrapper around `lm_lora_adapter`.
#[derive(Debug)]
#[allow(clippy::module_name_repetitions)]
pub struct LmLoraAdapter<'a> {
    pub(crate) lora_adapter: NonNull<anet_lm_sys::lm_adapter_lora>,
    _model: std::marker::PhantomData<&'a LmModel>,
}

// No `Drop`: `LmContext` holds raw pointers into `ctx->loras` without borrowing `LmLoraAdapter`, and `~lm_model()` frees all attached adapters once all contexts drop.

/// A performance-friendly wrapper around [`LmModel::chat_template`] which is then
/// fed into [`LmModel::apply_chat_template`] to convert a list of messages into an LLM
/// prompt. Internally the template is stored as a `CString` to avoid round-trip conversions
/// within the FFI.
#[derive(Eq, PartialEq, Clone, PartialOrd, Ord, Hash)]
pub struct LmChatTemplate(CString);

impl LmChatTemplate {
    /// Create a new template from a string. This can either be the name of a runtime chat template
    /// like "chatml" or "llama3" or an actual Jinja template for the runtime to interpret.
    pub fn new(template: &str) -> Result<Self, std::ffi::NulError> {
        Ok(Self(CString::new(template)?))
    }

    /// Accesses the template as a c string reference.
    pub fn as_c_str(&self) -> &CStr {
        &self.0
    }

    /// Attempts to convert the `CString` into a Rust str reference.
    pub fn to_str(&self) -> Result<&str, Utf8Error> {
        self.0.to_str()
    }

    /// Convenience method to create an owned String.
    pub fn to_string(&self) -> Result<String, Utf8Error> {
        self.to_str().map(str::to_string)
    }
}

impl std::fmt::Debug for LmChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// A Safe wrapper around `lm_chat_message`
#[derive(Debug, Eq, PartialEq, Clone)]
pub struct LmChatMessage {
    role: CString,
    content: CString,
}

impl LmChatMessage {
    /// Create a new `LmChatMessage`
    ///
    /// # Errors
    /// If either of ``role`` or ``content`` contain null bytes.
    pub fn new(role: String, content: String) -> Result<Self, NewLmChatMessageError> {
        Ok(Self {
            role: CString::new(role)?,
            content: CString::new(content)?,
        })
    }
}

/// The Rope type that's used within the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeType {
    Norm,
    NeoX,
    MRope,
    Vision,
}

/// How to determine if we should prepend a bos token to tokens
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddBos {
    /// Add the beginning of stream token to the start of the string.
    Always,
    /// Do not add the beginning of stream token to the start of the string.
    Never,
}

/// How to determine if we should tokenize special tokens
#[deprecated(
    since = "0.1.0",
    note = "This enum is a mixture of options for llama cpp providing less flexibility it only used with deprecated methods and will be removed in the future."
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Special {
    /// Allow tokenizing special and/or control tokens which otherwise are not exposed and treated as plaintext. Does not insert a leading space.
    Tokenize,
    /// Treat special and/or control tokens as plaintext.
    Plaintext,
}

unsafe impl Send for LmModel {}

unsafe impl Sync for LmModel {}

impl LmModel {
    pub(crate) fn vocab_ptr(&self) -> *const anet_lm_sys::lm_vocab {
        unsafe { anet_lm_sys::lm_model_get_vocab(self.model.as_ptr()) }
    }

    /// get the number of tokens the model was trained on
    ///
    /// # Panics
    ///
    /// If the number of tokens the model was trained on does not fit into an `u32`. This should be impossible on most
    /// platforms due to the runtime returning a `c_int` (i32 on most platforms) which is almost certainly positive.
    #[must_use]
    pub fn n_ctx_train(&self) -> u32 {
        let n_ctx_train = unsafe { anet_lm_sys::lm_model_n_ctx_train(self.model.as_ptr()) };
        u32::try_from(n_ctx_train).expect("n_ctx_train fits into an u32")
    }

    /// Get all tokens in the model.
    pub fn tokens(
        &self,
        decode_special: bool,
    ) -> impl Iterator<Item = (LmToken, Result<String, TokenToStringError>)> + '_ {
        (0..self.n_vocab()).map(LmToken::new).map(move |lm_token| {
            let mut decoder = encoding_rs::UTF_8.new_decoder();
            (
                lm_token,
                self.token_to_piece(lm_token, &mut decoder, decode_special, None),
            )
        })
    }

    /// Get the beginning of stream token.
    #[must_use]
    pub fn token_bos(&self) -> LmToken {
        let token = unsafe { anet_lm_sys::lm_vocab_bos(self.vocab_ptr()) };
        LmToken(token)
    }

    /// Get the end of stream token.
    #[must_use]
    pub fn token_eos(&self) -> LmToken {
        let token = unsafe { anet_lm_sys::lm_vocab_eos(self.vocab_ptr()) };
        LmToken(token)
    }

    /// Get the newline token.
    #[must_use]
    pub fn token_nl(&self) -> LmToken {
        let token = unsafe { anet_lm_sys::lm_vocab_nl(self.vocab_ptr()) };
        LmToken(token)
    }

    /// Check if a token represents the end of generation (end of turn, end of sequence, etc.)
    #[must_use]
    pub fn is_eog_token(&self, token: LmToken) -> bool {
        unsafe { anet_lm_sys::lm_vocab_is_eog(self.vocab_ptr(), token.0) }
    }

    /// Get the decoder start token.
    #[must_use]
    pub fn decode_start_token(&self) -> LmToken {
        let token = unsafe { anet_lm_sys::lm_model_decoder_start_token(self.model.as_ptr()) };
        LmToken(token)
    }

    /// Get the separator token (SEP).
    #[must_use]
    pub fn token_sep(&self) -> LmToken {
        let token = unsafe { anet_lm_sys::lm_vocab_sep(self.vocab_ptr()) };
        LmToken(token)
    }

    /// Whether the vocabulary puts its start token before a text it
    /// tokenizes with special tokens added.
    #[must_use]
    pub fn adds_bos(&self) -> bool {
        unsafe { anet_lm_sys::lm_vocab_get_add_bos(self.vocab_ptr()) }
    }

    /// Whether the vocabulary puts its end token after a text it tokenizes
    /// with special tokens added.
    #[must_use]
    pub fn adds_eos(&self) -> bool {
        unsafe { anet_lm_sys::lm_vocab_get_add_eos(self.vocab_ptr()) }
    }

    /// Whether the vocabulary puts its separator token between the two
    /// texts of a pair.
    #[must_use]
    pub fn adds_sep(&self) -> bool {
        unsafe { anet_lm_sys::lm_vocab_get_add_sep(self.vocab_ptr()) }
    }

    /// Convert single token to a string.
    ///
    /// # Errors
    ///
    /// See [`TokenToStringError`] for more information.
    #[deprecated(since = "0.1.0", note = "Use `token_to_piece` instead")]
    pub fn token_to_str(
        &self,
        token: LmToken,
        special: Special,
    ) -> Result<String, TokenToStringError> {
        // TODO lsptrip None is acutally not quite the origignal behavior of this function,
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        self.token_to_piece(
            token,
            &mut decoder,
            matches!(special, Special::Tokenize),
            None,
        )
    }

    /// Convert single token to bytes.
    ///
    /// # Errors
    /// See [`TokenToStringError`] for more information.
    ///
    /// # Panics
    /// If a [`TokenToStringError::InsufficientBufferSpace`] error returned by
    /// [`Self::token_to_bytes_with_size`] contains a positive nonzero value. This should never
    /// happen.
    #[deprecated(since = "0.1.0", note = "Use `token_to_piece_bytes` instead")]
    pub fn token_to_bytes(
        &self,
        token: LmToken,
        special: Special,
    ) -> Result<Vec<u8>, TokenToStringError> {
        // TODO lsptrip None is acutally not quite the origignal behavior of this function,
        match self.token_to_piece_bytes(token, 8, matches!(special, Special::Tokenize), None) {
            Err(TokenToStringError::InsufficientBufferSpace(i)) => self.token_to_piece_bytes(
                token,
                (-i).try_into().expect("Error buffer size is positive"),
                matches!(special, Special::Tokenize),
                None,
            ),
            x => x,
        }
    }

    /// Convert a vector of tokens to a single string.
    ///
    /// # Errors
    ///
    /// See [`TokenToStringError`] for more information.
    #[deprecated(
        since = "0.1.0",
        note = "Use `token_to_piece` for each token individually instead"
    )]
    pub fn tokens_to_str(
        &self,
        tokens: &[LmToken],
        special: Special,
    ) -> Result<String, TokenToStringError> {
        let mut builder: Vec<u8> = Vec::with_capacity(tokens.len() * 4);
        for piece in tokens
            .iter()
            .copied()
            .map(|t| self.token_to_piece_bytes(t, 8, matches!(special, Special::Tokenize), None))
        {
            builder.extend_from_slice(&piece?);
        }
        Ok(String::from_utf8(builder)?)
    }

    /// Convert a string to a Vector of tokens.
    ///
    /// # Errors
    ///
    /// - if [`str`] contains a null byte.
    ///
    /// # Panics
    ///
    /// - if there is more than [`usize::MAX`] [`LmToken`]s in [`str`].
    ///
    ///
    /// ```no_run
    /// use anet_lm::model::LmModel;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use std::path::Path;
    /// use anet_lm::model::AddBos;
    /// let backend = anet_lm::backend::LmBackend::init()?;
    /// let model = LmModel::load_from_file(&backend, Path::new("path/to/model"), &Default::default())?;
    /// let tokens = model.str_to_token("Hello, World!", AddBos::Always)?;
    /// # Ok(())
    /// # }
    pub fn str_to_token(
        &self,
        str: &str,
        add_bos: AddBos,
    ) -> Result<Vec<LmToken>, StringToTokenError> {
        let add_bos = match add_bos {
            AddBos::Always => true,
            AddBos::Never => false,
        };
        self.tokenize(str, add_bos, true)
    }

    /// `lm_tokenize` with both of its flags: `add_special` adds the
    /// vocabulary's leading and trailing tokens, and `parse_special` lets
    /// the text spell control tokens; with it off no text can produce one.
    pub fn tokenize(
        &self,
        str: &str,
        add_bos: bool,
        parse_special: bool,
    ) -> Result<Vec<LmToken>, StringToTokenError> {
        let tokens_estimation = std::cmp::max(8, (str.len() / 2) + usize::from(add_bos));
        let mut buffer: Vec<LmToken> = Vec::with_capacity(tokens_estimation);

        let c_string = CString::new(str)?;
        let buffer_capacity =
            c_int::try_from(buffer.capacity()).expect("buffer capacity should fit into a c_int");

        let size = unsafe {
            anet_lm_sys::lm_tokenize(
                self.vocab_ptr(),
                c_string.as_ptr(),
                c_int::try_from(c_string.as_bytes().len())?,
                buffer.as_mut_ptr().cast::<anet_lm_sys::lm_token>(),
                buffer_capacity,
                add_bos,
                parse_special,
            )
        };

        // if we fail the first time we can resize the vector to the correct size and try again. This should never fail.
        // as a result - size is guaranteed to be positive here.
        let size = if size.is_negative() {
            buffer.reserve_exact(usize::try_from(-size).expect("usize's are larger "));
            unsafe {
                anet_lm_sys::lm_tokenize(
                    self.vocab_ptr(),
                    c_string.as_ptr(),
                    c_int::try_from(c_string.as_bytes().len())?,
                    buffer.as_mut_ptr().cast::<anet_lm_sys::lm_token>(),
                    -size,
                    add_bos,
                    parse_special,
                )
            }
        } else {
            size
        };

        let size = usize::try_from(size).expect("size is positive and usize ");

        // Safety: `size` < `capacity` and lm-cpp has initialized elements up to `size`
        unsafe { buffer.set_len(size) }
        Ok(buffer)
    }

    /// The text of a token as the vocabulary holds it, before any decoding,
    /// or `None` where it is not UTF-8 or the token is not in the vocabulary.
    #[must_use]
    pub fn token_text(&self, token: LmToken) -> Option<&str> {
        if !(0..self.n_vocab()).contains(&token.0) {
            return None;
        }
        // SAFETY: the vocabulary owns the string for as long as the model
        // lives, and the token was checked against its size.
        let text = unsafe {
            let text = anet_lm_sys::lm_vocab_get_text(self.vocab_ptr(), token.0);
            std::ffi::CStr::from_ptr(text)
        };
        text.to_str().ok()
    }

    /// Get the type of a token.
    ///
    /// # Panics
    ///
    /// If the token type is not known to this library.
    #[must_use]
    pub fn token_attr(&self, LmToken(id): LmToken) -> LmTokenAttrs {
        let token_type = unsafe { anet_lm_sys::lm_vocab_get_attr(self.vocab_ptr(), id) };
        LmTokenAttrs::try_from(token_type).expect("token type is valid")
    }

    /// Convert a token to a string using the underlying the runtime `lm_token_to_piece` function.
    ///
    /// This is the new default function for token decoding and provides direct access to
    /// the runtime token decoding functionality without any special logic or filtering.
    ///
    /// Decoding raw string requires using an decoder, tokens from language models may not always map
    /// to full characters depending on the encoding so stateful decoding is required, otherwise partial strings may be lost!
    /// Invalid characters are mapped to REPLACEMENT CHARACTER making the method safe to use even if the model inherently produces
    /// garbage.
    ///
    /// # Errors
    ///
    /// - if the token type is unknown
    ///
    /// # Panics
    ///
    /// - if the returned size from lm-cpp does not fit into a [`usize`]. (this should never happen)
    pub fn token_to_piece(
        &self,
        token: LmToken,
        decoder: &mut encoding_rs::Decoder,
        special: bool,
        lstrip: Option<NonZeroU16>,
    ) -> Result<String, TokenToStringError> {
        let bytes = match self.token_to_piece_bytes(token, 8, special, lstrip) {
            // when there is insufficient space `token_to_piece` will return a negative number with the size that would have been returned
            Err(TokenToStringError::InsufficientBufferSpace(i)) => self.token_to_piece_bytes(
                token,
                (-i).try_into().expect("Error buffer size is positive"),
                special,
                lstrip,
            ),
            x => x,
        }?;
        // here the assumption is that each byte from the output may map to at most one output charakter
        let mut output_piece = String::with_capacity(bytes.len());
        // _result only tells if there is nothing more in the input, or if the output was full
        // but further decoding will happen on the next interation anyway
        let (_result, _somesize, _truthy) =
            decoder.decode_to_string(&bytes, &mut output_piece, false);
        Ok(output_piece)
    }

    /// Raw token decoding to bytes, use if you want to handle the decoding model output yourself
    ///
    /// Convert a token to bytes using the underlying the runtime `lm_token_to_piece` function. This is mostly
    /// a thin wrapper around `lm_token_to_piece` function, that handles rust <-> c type conversions while
    /// letting the caller handle errors. For a safer inteface returing rust strings directly use `token_to_piece` instead!
    ///
    /// # Errors
    ///
    /// - if the token type is unknown
    /// - the resultant token is larger than `buffer_size`.
    ///
    /// # Panics
    ///
    /// - if `buffer_size` does not fit into a [`c_int`].
    /// - if the returned size from lm-cpp does not fit into a [`usize`]. (this should never happen)
    pub fn token_to_piece_bytes(
        &self,
        token: LmToken,
        buffer_size: usize,
        special: bool,
        lstrip: Option<NonZeroU16>,
    ) -> Result<Vec<u8>, TokenToStringError> {
        // anet: the buffer is a Vec owned for the whole call. The released
        // code handed a CString to C with `into_raw`, took it back only on
        // success (leaking it on every error, including the short-buffer
        // retry), and rebuilt it with `strlen`, which frees a piece holding
        // a NUL byte with the wrong size (specs/0018 CTL-8).
        let mut bytes = vec![0u8; buffer_size];
        let len = c_int::try_from(bytes.len()).expect("length fits into c_int");
        let lstrip = lstrip.map_or(0, |it| i32::from(it.get()));
        let size = unsafe {
            anet_lm_sys::lm_token_to_piece(
                self.vocab_ptr(),
                token.0,
                bytes.as_mut_ptr().cast::<c_char>(),
                len,
                lstrip,
                special,
            )
        };

        match size {
            0 => Err(TokenToStringError::UnknownTokenType),
            i if i.is_negative() => Err(TokenToStringError::InsufficientBufferSpace(i)),
            size => {
                let len = usize::try_from(size).expect("size is positive and fits into usize");
                bytes.truncate(len);
                Ok(bytes)
            }
        }
    }

    /// Convert a token to a string with a specified buffer size.
    ///
    /// Generally you should use [`LmModel::token_to_str`] as it is able to decode tokens with
    /// any length.
    ///
    /// # Errors
    ///
    /// - if the token type is unknown
    /// - the resultant token is larger than `buffer_size`.
    /// - the string returend by lm-cpp is not valid utf8.
    ///
    /// # Panics
    ///
    /// - if `buffer_size` does not fit into a [`c_int`].
    /// - if the returned size from lm-cpp does not fit into a [`usize`]. (this should never happen)
    #[deprecated(since = "0.1.0", note = "Use `token_to_piece` instead")]
    pub fn token_to_str_with_size(
        &self,
        token: LmToken,
        buffer_size: usize,
        special: Special,
    ) -> Result<String, TokenToStringError> {
        let bytes = self.token_to_piece_bytes(
            token,
            buffer_size,
            matches!(special, Special::Tokenize),
            None,
        )?;
        Ok(String::from_utf8(bytes)?)
    }

    /// Convert a token to bytes with a specified buffer size.
    ///
    /// Generally you should use [`LmModel::token_to_bytes`] as it is able to handle tokens of
    /// any length.
    ///
    /// # Errors
    ///
    /// - if the token type is unknown
    /// - the resultant token is larger than `buffer_size`.
    ///
    /// # Panics
    ///
    /// - if `buffer_size` does not fit into a [`c_int`].
    /// - if the returned size from lm-cpp does not fit into a [`usize`]. (this should never happen)
    #[deprecated(since = "0.1.0", note = "Use `token_to_piece_bytes` instead")]
    pub fn token_to_bytes_with_size(
        &self,
        token: LmToken,
        buffer_size: usize,
        special: Special,
        lstrip: Option<NonZeroU16>,
    ) -> Result<Vec<u8>, TokenToStringError> {
        if token == self.token_nl() {
            return Ok(b"\n".to_vec());
        }

        // unsure what to do with this in the face of the 'special' arg + attr changes
        let attrs = self.token_attr(token);
        if attrs.is_empty()
            || attrs.intersects(LmTokenAttr::Unknown | LmTokenAttr::Byte | LmTokenAttr::Unused)
            || attrs.contains(LmTokenAttr::Control)
                && (token == self.token_bos() || token == self.token_eos())
        {
            return Ok(Vec::new());
        }

        let special = match special {
            Special::Tokenize => true,
            Special::Plaintext => false,
        };

        // anet: the buffer is a Vec owned for the whole call. The released
        // code handed a CString to C with `into_raw`, took it back only on
        // success (leaking it on every error, including the short-buffer
        // retry), and rebuilt it with `strlen`, which frees a piece holding
        // a NUL byte with the wrong size (specs/0018 CTL-8).
        let mut bytes = vec![0u8; buffer_size];
        let len = c_int::try_from(bytes.len()).expect("length fits into c_int");
        let lstrip = lstrip.map_or(0, |it| i32::from(it.get()));
        let size = unsafe {
            anet_lm_sys::lm_token_to_piece(
                self.vocab_ptr(),
                token.0,
                bytes.as_mut_ptr().cast::<c_char>(),
                len,
                lstrip,
                special,
            )
        };

        match size {
            0 => Err(TokenToStringError::UnknownTokenType),
            i if i.is_negative() => Err(TokenToStringError::InsufficientBufferSpace(i)),
            size => {
                let len = usize::try_from(size).expect("size is positive and fits into usize");
                bytes.truncate(len);
                Ok(bytes)
            }
        }
    }
    /// The number of tokens the model was trained on.
    ///
    /// This returns a `c_int` for maximum compatibility. Most of the time it can be cast to an i32
    /// without issue.
    #[must_use]
    pub fn n_vocab(&self) -> i32 {
        unsafe { anet_lm_sys::lm_vocab_n_tokens(self.vocab_ptr()) }
    }

    /// The type of vocab the model was trained on.
    ///
    /// # Panics
    ///
    /// If lm-cpp emits a vocab type that is not known to this library.
    #[must_use]
    pub fn vocab_type(&self) -> VocabType {
        // anet_lm_sys::lm_model_get_vocab
        let vocab_type = unsafe { anet_lm_sys::lm_vocab_type(self.vocab_ptr()) };
        VocabType::try_from(vocab_type).expect("invalid vocab type")
    }

    /// This returns a `c_int` for maximum compatibility. Most of the time it can be cast to an i32
    /// without issue.
    #[must_use]
    pub fn n_embd(&self) -> c_int {
        unsafe { anet_lm_sys::lm_model_n_embd(self.model.as_ptr()) }
    }

    /// The model's *output* embedding width (`n_embd_out`). This is the width
    /// The runtime actually extracts embeddings at — `n_embd` and `n_embd_out`
    /// diverge when `{arch}.embedding_length_out` is present (deepstack models
    /// like qwen3vl). Returns a `c_int` for maximum compatibility.
    #[must_use]
    pub fn n_embd_out(&self) -> c_int {
        unsafe { anet_lm_sys::lm_model_n_embd_out(self.model.as_ptr()) }
    }

    /// The model's classification output width (`n_cls_out`, default 1) — the
    /// width of a RANK-pooled embeddings read (lm.h:1029).
    #[must_use]
    pub fn n_cls_out(&self) -> u32 {
        unsafe { anet_lm_sys::lm_model_n_cls_out(self.model.as_ptr()) }
    }

    /// Returns the total size of all the tensors in the model in bytes.
    pub fn size(&self) -> u64 {
        unsafe { anet_lm_sys::lm_model_size(self.model.as_ptr()) }
    }

    /// Returns the number of parameters in the model.
    pub fn n_params(&self) -> u64 {
        unsafe { anet_lm_sys::lm_model_n_params(self.model.as_ptr()) }
    }

    /// Returns whether the model is a recurrent network (Mamba, RWKV, etc)
    pub fn is_recurrent(&self) -> bool {
        unsafe { anet_lm_sys::lm_model_is_recurrent(self.model.as_ptr()) }
    }

    /// Returns whether the model is a hybrid network (Jamba, Granite, Qwen3xx, etc)
    ///
    /// Hybrid models have both attention layers and recurrent/SSM layers.
    /// They require special handling for state checkpointing.
    pub fn is_hybrid(&self) -> bool {
        unsafe { anet_lm_sys::lm_model_is_hybrid(self.model.as_ptr()) }
    }

    /// Returns the number of layers within the model.
    pub fn n_layer(&self) -> u32 {
        // It's never possible for this to panic because while the API interface is defined as an int32_t,
        // the field it's accessing is a uint32_t.
        u32::try_from(unsafe { anet_lm_sys::lm_model_n_layer(self.model.as_ptr()) }).unwrap()
    }

    /// Returns the number of attention heads within the model.
    pub fn n_head(&self) -> u32 {
        // It's never possible for this to panic because while the API interface is defined as an int32_t,
        // the field it's accessing is a uint32_t.
        u32::try_from(unsafe { anet_lm_sys::lm_model_n_head(self.model.as_ptr()) }).unwrap()
    }

    /// Returns the number of KV attention heads.
    pub fn n_head_kv(&self) -> u32 {
        // It's never possible for this to panic because while the API interface is defined as an int32_t,
        // the field it's accessing is a uint32_t.
        u32::try_from(unsafe { anet_lm_sys::lm_model_n_head_kv(self.model.as_ptr()) }).unwrap()
    }

    /// The raw model, for calls of the runtime this wrapper has no method for.
    #[must_use]
    pub fn as_ptr(&self) -> *mut anet_lm_sys::lm_model {
        self.model.as_ptr()
    }

    /// Get metadata value as a string by key name
    pub fn meta_val_str(&self, key: &str) -> Result<String, MetaValError> {
        let key_cstring = CString::new(key)?;
        let key_ptr = key_cstring.as_ptr();

        extract_meta_string(
            |buf_ptr, buf_len| unsafe {
                anet_lm_sys::lm_model_meta_val_str(self.model.as_ptr(), key_ptr, buf_ptr, buf_len)
            },
            256,
        )
    }

    /// Get the number of metadata key/value pairs
    pub fn meta_count(&self) -> i32 {
        unsafe { anet_lm_sys::lm_model_meta_count(self.model.as_ptr()) }
    }

    /// Get metadata key name by index
    pub fn meta_key_by_index(&self, index: i32) -> Result<String, MetaValError> {
        extract_meta_string(
            |buf_ptr, buf_len| unsafe {
                anet_lm_sys::lm_model_meta_key_by_index(
                    self.model.as_ptr(),
                    index,
                    buf_ptr,
                    buf_len,
                )
            },
            256,
        )
    }

    /// Get metadata value as a string by index
    pub fn meta_val_str_by_index(&self, index: i32) -> Result<String, MetaValError> {
        extract_meta_string(
            |buf_ptr, buf_len| unsafe {
                anet_lm_sys::lm_model_meta_val_str_by_index(
                    self.model.as_ptr(),
                    index,
                    buf_ptr,
                    buf_len,
                )
            },
            256,
        )
    }

    /// Returns the rope type of the model.
    pub fn rope_type(&self) -> Option<RopeType> {
        match unsafe { anet_lm_sys::lm_model_rope_type(self.model.as_ptr()) } {
            anet_lm_sys::LM_ROPE_TYPE_NONE => None,
            anet_lm_sys::LM_ROPE_TYPE_NORM => Some(RopeType::Norm),
            anet_lm_sys::LM_ROPE_TYPE_NEOX => Some(RopeType::NeoX),
            anet_lm_sys::LM_ROPE_TYPE_MROPE => Some(RopeType::MRope),
            anet_lm_sys::LM_ROPE_TYPE_VISION => Some(RopeType::Vision),
            rope_type => {
                tracing::error!(
                    rope_type = rope_type,
                    "Unexpected rope type from the runtime"
                );
                None
            }
        }
    }

    /// Get chat template from model by name. If the name parameter is None, the default chat template will be returned.
    ///
    /// You supply this into [`Self::apply_chat_template`] to get back a string with the appropriate template
    /// substitution applied to convert a list of messages into a prompt the LLM can use to complete
    /// the chat.
    ///
    /// You could also use an external jinja parser, like minijinja,
    /// to parse jinja templates not supported by the runtime template engine.
    ///
    /// # Errors
    ///
    /// * If the model has no chat template by that name
    /// * If the chat template is not a valid [`CString`].
    pub fn chat_template(&self, name: Option<&str>) -> Result<LmChatTemplate, ChatTemplateError> {
        // The name must outlive the call: a CString moved into a match arm
        // is freed at the arm's end, which left the runtime reading freed
        // memory and missing named templates such as `rerank` (specs/0149).
        let name_cstr = name.map(CString::new).transpose()?;
        let name_ptr = name_cstr
            .as_ref()
            .map_or(std::ptr::null(), |name| name.as_ptr());
        let result = unsafe { anet_lm_sys::lm_model_chat_template(self.model.as_ptr(), name_ptr) };

        // Convert result to Rust String if not null
        if result.is_null() {
            Err(ChatTemplateError::MissingTemplate)
        } else {
            let chat_template_cstr = unsafe { CStr::from_ptr(result) };
            let chat_template = CString::new(chat_template_cstr.to_bytes())?;
            Ok(LmChatTemplate(chat_template))
        }
    }

    /// Loads a model from a file.
    ///
    /// # Errors
    ///
    /// See [`LmModelLoadError`] for more information.
    #[tracing::instrument(skip_all, fields(params))]
    pub fn load_from_file(
        _: &LmBackend,
        path: impl AsRef<Path>,
        params: &LmModelParams,
    ) -> Result<Self, LmModelLoadError> {
        let path = path.as_ref();
        debug_assert!(Path::new(path).exists(), "{path:?} does not exist");
        let path = path
            .to_str()
            .ok_or(LmModelLoadError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;
        let lm_model =
            unsafe { anet_lm_sys::lm_model_load_from_file(cstr.as_ptr(), params.params) };

        let model = NonNull::new(lm_model).ok_or(LmModelLoadError::NullResult)?;

        tracing::debug!(?path, "Loaded model");
        Ok(LmModel { model })
    }

    /// Loads a model from a C `FILE` stream that is already open. The runtime
    /// reads and memory-maps the model through that stream's file and never
    /// opens a path, so the model is guaranteed to come from the file the
    /// caller opened.
    ///
    /// # Safety
    ///
    /// `file` must be null or a `FILE` pointer that is open for reading in
    /// binary mode and was created by the same C runtime the runtime is linked
    /// against. It must stay open until this function returns. The runtime
    /// does not close it, so the caller closes it afterwards.
    ///
    /// # Errors
    ///
    /// See [`LmModelLoadError`] for more information.
    #[tracing::instrument(skip_all, fields(params))]
    pub unsafe fn load_from_file_ptr(
        _: &LmBackend,
        file: *mut anet_lm_sys::FILE,
        params: &LmModelParams,
    ) -> Result<Self, LmModelLoadError> {
        let lm_model = unsafe { anet_lm_sys::lm_model_load_from_file_ptr(file, params.params) };

        let model = NonNull::new(lm_model).ok_or(LmModelLoadError::NullResult)?;

        tracing::debug!("Loaded model from an open file");
        Ok(LmModel { model })
    }

    /// Loads a model from open C `FILE` streams, one per split part in
    /// order; a model in one file is a list of one. The runtime reads and
    /// memory-maps every part through its stream and never opens a path.
    ///
    /// # Safety
    ///
    /// Every pointer in `files` must be a `FILE` open for reading in binary
    /// mode, created by the C runtime the runtime is linked against, and
    /// left open until this function returns. The runtime closes none of
    /// them.
    ///
    /// # Errors
    ///
    /// See [`LmModelLoadError`]. A wrong number of parts, a part out of
    /// order or the first part of a split model given alone is refused by
    /// the runtime and reported as [`LmModelLoadError::NullResult`].
    #[tracing::instrument(skip_all, fields(parts = files.len()))]
    pub unsafe fn load_from_file_ptrs(
        _: &LmBackend,
        files: &[*mut anet_lm_sys::FILE],
        params: &LmModelParams,
    ) -> Result<Self, LmModelLoadError> {
        if files.is_empty() {
            return Err(LmModelLoadError::NoFiles);
        }
        let mut files = files.to_vec();
        let lm_model = unsafe {
            anet_lm_sys::lm_model_load_from_file_ptrs(
                files.as_mut_ptr(),
                files.len(),
                params.params,
            )
        };
        let model = NonNull::new(lm_model).ok_or(LmModelLoadError::NullResult)?;
        tracing::debug!(parts = files.len(), "Loaded model from open files");
        Ok(LmModel { model })
    }

    /// What the model holds in host memory beside its buffers: its
    /// vocabulary above all (specs/0191).
    #[must_use]
    pub fn host_bytes(&self) -> u64 {
        // SAFETY: the model is alive, and the call only reads it.
        unsafe { anet_lm_sys::lm_ext_model_host_bytes(self.model.as_ptr()) }
    }

    /// Sets a model up from the headers of its files, one per split part in
    /// order, to tell what it takes (specs/0191). It holds no weights, so
    /// `params` must be set to allocate nothing, and its contexts compute
    /// nothing.
    ///
    /// # Errors
    ///
    /// See [`LmModelLoadError`]. A header the runtime refuses is reported as
    /// [`LmModelLoadError::NullResult`].
    pub fn load_from_headers(
        _: &LmBackend,
        headers: &[ModelHeader<'_>],
        params: &LmModelParams,
    ) -> Result<Self, LmModelLoadError> {
        if headers.is_empty() {
            return Err(LmModelLoadError::NoFiles);
        }
        let headers: Vec<anet_lm_sys::lm_model_header> = headers
            .iter()
            .map(|header| anet_lm_sys::lm_model_header {
                data: header.bytes.as_ptr().cast(),
                size: header.bytes.len(),
                file_size: header.file_bytes,
            })
            .collect();
        // SAFETY: each pointer is to a live slice of the length beside it,
        // and the runtime copies what it keeps before it returns.
        let lm_model = unsafe {
            anet_lm_sys::lm_model_load_from_headers(headers.as_ptr(), headers.len(), params.params)
        };
        let model = NonNull::new(lm_model).ok_or(LmModelLoadError::NullResult)?;
        Ok(LmModel { model })
    }

    /// Loads a model from the paths of its split parts in order, whatever
    /// the files are named.
    ///
    /// # Errors
    ///
    /// See [`LmModelLoadError`].
    #[tracing::instrument(skip_all, fields(parts = paths.len()))]
    pub fn load_from_splits(
        _: &LmBackend,
        paths: &[&Path],
        params: &LmModelParams,
    ) -> Result<Self, LmModelLoadError> {
        if paths.is_empty() {
            return Err(LmModelLoadError::NoFiles);
        }
        let names = paths
            .iter()
            .map(|path| {
                let text = path
                    .to_str()
                    .ok_or_else(|| LmModelLoadError::PathToStrError(path.to_path_buf()))?;
                Ok(CString::new(text)?)
            })
            .collect::<Result<Vec<CString>, LmModelLoadError>>()?;
        let mut pointers: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
        let lm_model = unsafe {
            anet_lm_sys::lm_model_load_from_splits(
                pointers.as_mut_ptr(),
                pointers.len(),
                params.params,
            )
        };
        let model = NonNull::new(lm_model).ok_or(LmModelLoadError::NullResult)?;
        tracing::debug!(parts = paths.len(), "Loaded model from split paths");
        Ok(LmModel { model })
    }

    /// Initializes a lora adapter from a file.
    ///
    /// # Errors
    ///
    /// See [`LmLoraAdapterInitError`] for more information.
    pub fn lora_adapter_init<'a>(
        &'a self,
        path: impl AsRef<Path>,
    ) -> Result<LmLoraAdapter<'a>, LmLoraAdapterInitError> {
        let path = path.as_ref();
        debug_assert!(Path::new(path).exists(), "{path:?} does not exist");

        let path = path
            .to_str()
            .ok_or(LmLoraAdapterInitError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;
        let adapter =
            unsafe { anet_lm_sys::lm_adapter_lora_init(self.model.as_ptr(), cstr.as_ptr()) };

        let adapter = NonNull::new(adapter).ok_or(LmLoraAdapterInitError::NullResult)?;

        tracing::debug!(?path, "Initialized lora adapter");
        Ok(LmLoraAdapter {
            lora_adapter: adapter,
            _model: std::marker::PhantomData,
        })
    }

    /// Create a new context from this model.
    ///
    /// # Errors
    ///
    /// There is many ways this can fail. See [`LmContextLoadError`] for more information.
    // we intentionally do not derive Copy on `LmContextParams` to allow the runtime to change the type to be non-trivially copyable.
    #[allow(clippy::needless_pass_by_value)]
    pub fn new_context<'a>(
        &'a self,
        _: &LmBackend,
        params: LmContextParams,
    ) -> Result<LmContext<'a>, LmContextLoadError> {
        let context_params = params.context_params;
        let context =
            unsafe { anet_lm_sys::lm_init_from_model(self.model.as_ptr(), context_params) };
        let context = NonNull::new(context).ok_or(LmContextLoadError::NullReturn)?;

        Ok(LmContext::new(self, context, params.embeddings()))
    }

    /// Create a new context bound to another context via the runtime's `ctx_other` field.
    ///
    /// This is required for MTP speculative decoding when the target model's
    /// architecture uses `LLM_ARCH_GEMMA4_ASSISTANT`, which asserts that the draft
    /// context references the target context so KV state can be shared.
    ///
    /// # Errors
    ///
    /// See [`LmContextLoadError`].
    #[allow(clippy::needless_pass_by_value)]
    pub fn new_context_with_ctx_other<'a>(
        &'a self,
        _: &LmBackend,
        params: LmContextParams,
        ctx_other: &LmContext<'_>,
    ) -> Result<LmContext<'a>, LmContextLoadError> {
        let mut context_params = params.context_params;
        context_params.ctx_other = ctx_other.context.as_ptr();
        let context =
            unsafe { anet_lm_sys::lm_init_from_model(self.model.as_ptr(), context_params) };
        let context = NonNull::new(context).ok_or(LmContextLoadError::NullReturn)?;

        Ok(LmContext::new(self, context, params.embeddings()))
    }

    /// Creates a new context with backend samplers attached for specific sequences.
    ///
    /// Ownership of the samplers is transferred to the context, ensuring they remain
    /// alive for the context's lifetime. Only samplers that support backend execution
    /// (greedy, dist, temp, top_k, top_p, min_p, logit_bias) will run on the backend.
    ///
    /// # Arguments
    ///
    /// * `params` - Context parameters
    /// * `samplers` - Iterator of `(seq_id, sampler)` pairs where sampler must be a chain
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let sampler = LmSampler::chain([
    ///     LmSampler::min_p(0.01, 64),
    ///     LmSampler::temp(0.1),
    ///     LmSampler::dist(42),
    /// ], false);
    ///
    /// let ctx = model.new_context_with_samplers(
    ///     &backend,
    ///     ctx_params,
    ///     [(0, sampler)],
    /// )?;
    /// ```
    #[allow(clippy::needless_pass_by_value)]
    pub fn new_context_with_samplers<'a>(
        &'a self,
        _: &LmBackend,
        params: LmContextParams,
        samplers: impl IntoIterator<Item = (i32, LmSampler)>,
    ) -> Result<LmContext<'a>, LmContextLoadError> {
        let samplers: Vec<_> = samplers.into_iter().collect();
        let mut context_params = params.context_params;

        let mut sampler_configs: Vec<anet_lm_sys::lm_sampler_seq_config> = samplers
            .iter()
            .map(|(seq_id, sampler)| anet_lm_sys::lm_sampler_seq_config {
                seq_id: *seq_id,
                sampler: sampler.sampler,
            })
            .collect();

        if !sampler_configs.is_empty() {
            context_params.samplers = sampler_configs.as_mut_ptr();
            context_params.n_samplers = sampler_configs.len();
        }

        let context =
            unsafe { anet_lm_sys::lm_init_from_model(self.model.as_ptr(), context_params) };
        let context = NonNull::new(context).ok_or(LmContextLoadError::NullReturn)?;

        Ok(LmContext::with_samplers(
            self,
            context,
            params.embeddings(),
            samplers,
        ))
    }

    /// Apply the models chat template to some messages.
    ///
    /// Unlike the runtime `apply_chat_template` which just randomly uses the ChatML template when given
    /// a null pointer for the template, this requires an explicit template to be specified. If you want to
    /// use "chatml", then just do `LmChatTemplate::new("chatml")` or any other model name or template
    /// string.
    ///
    /// Use [`Self::chat_template`] to retrieve the template baked into the model (this is the preferred
    /// mechanism as using the wrong chat template can result in really unexpected responses from the LLM).
    ///
    /// You probably want to set `add_ass` to true so that the generated template string ends with a the
    /// opening tag of the assistant. If you fail to leave a hanging chat tag, the model will likely generate
    /// one into the output and the output may also have unexpected output aside from that.
    ///
    /// # Errors
    /// There are many ways this can fail. See [`ApplyChatTemplateError`] for more information.
    #[tracing::instrument(skip_all)]
    pub fn apply_chat_template(
        &self,
        tmpl: &LmChatTemplate,
        chat: &[LmChatMessage],
        add_ass: bool,
    ) -> Result<String, ApplyChatTemplateError> {
        // Buffer is twice the length of messages per their recommendation
        let message_length = chat.iter().fold(0, |acc, c| {
            acc + c.role.to_bytes().len() + c.content.to_bytes().len()
        });
        let mut buff: Vec<u8> = vec![0; message_length * 2];

        // Build our anet_lm_sys chat messages
        let chat: Vec<anet_lm_sys::lm_chat_message> = chat
            .iter()
            .map(|c| anet_lm_sys::lm_chat_message {
                role: c.role.as_ptr(),
                content: c.content.as_ptr(),
            })
            .collect();

        let tmpl_ptr = tmpl.0.as_ptr();

        let res = unsafe {
            anet_lm_sys::lm_chat_apply_template(
                tmpl_ptr,
                chat.as_ptr(),
                chat.len(),
                add_ass,
                buff.as_mut_ptr().cast::<c_char>(),
                buff.len().try_into().expect("Buffer size exceeds i32::MAX"),
            )
        };

        if res < 0 {
            return Err(ApplyChatTemplateError::FfiError(res));
        }

        if res > buff.len().try_into().expect("Buffer size exceeds i32::MAX") {
            buff.resize(res.try_into().expect("res is negative"), 0);

            let res = unsafe {
                anet_lm_sys::lm_chat_apply_template(
                    tmpl_ptr,
                    chat.as_ptr(),
                    chat.len(),
                    add_ass,
                    buff.as_mut_ptr().cast::<c_char>(),
                    buff.len().try_into().expect("Buffer size exceeds i32::MAX"),
                )
            };
            if res < 0 {
                return Err(ApplyChatTemplateError::FfiError(res));
            }
            assert_eq!(Ok(res), buff.len().try_into());
        }
        buff.truncate(res.try_into().expect("res is negative"));
        Ok(String::from_utf8(buff)?)
    }
}

/// Generic helper function for extracting string values from the C API
/// This are specifically useful for the the metadata functions, where we pass in a buffer
/// to be populated by a string, not yet knowing if the buffer is large enough.
/// If the buffer was not large enough, we get the correct length back, which can be used to
/// construct a buffer of appropriate size.
fn extract_meta_string<F>(c_function: F, capacity: usize) -> Result<String, MetaValError>
where
    F: Fn(*mut c_char, usize) -> i32,
{
    let mut buffer = vec![0u8; capacity];

    // call the foreign function
    let result = c_function(buffer.as_mut_ptr().cast::<c_char>(), buffer.len());
    if result < 0 {
        return Err(MetaValError::NegativeReturn(result));
    }

    // check if the response fit in our buffer
    let returned_len = result as usize;
    if returned_len >= capacity {
        // buffer wasn't large enough, try again with the correct capacity.
        return extract_meta_string(c_function, returned_len + 1);
    }

    // verify null termination
    debug_assert_eq!(
        buffer.get(returned_len),
        Some(&0),
        "should end with null byte"
    );

    // resize, convert, and return
    buffer.truncate(returned_len);
    Ok(String::from_utf8(buffer)?)
}

impl Drop for LmModel {
    fn drop(&mut self) {
        unsafe { anet_lm_sys::lm_model_free(self.model.as_ptr()) }
    }
}

/// a rusty equivalent of `lm_vocab_type`
#[repr(u32)]
#[derive(Debug, Eq, Copy, Clone, PartialEq)]
pub enum VocabType {
    /// Byte Pair Encoding
    BPE = anet_lm_sys::LM_VOCAB_TYPE_BPE as _,
    /// Sentence Piece Tokenizer
    SPM = anet_lm_sys::LM_VOCAB_TYPE_SPM as _,
}

/// There was an error converting a `lm_vocab_type` to a `VocabType`.
#[derive(thiserror::Error, Debug, Eq, PartialEq)]
pub enum LmTokenTypeFromIntError {
    /// The value is not a valid `lm_token_type`. Contains the int value that was invalid.
    #[error("Unknown Value {0}")]
    UnknownValue(anet_lm_sys::lm_vocab_type),
}

impl TryFrom<anet_lm_sys::lm_vocab_type> for VocabType {
    type Error = LmTokenTypeFromIntError;

    fn try_from(value: anet_lm_sys::lm_vocab_type) -> Result<Self, Self::Error> {
        match value {
            anet_lm_sys::LM_VOCAB_TYPE_BPE => Ok(VocabType::BPE),
            anet_lm_sys::LM_VOCAB_TYPE_SPM => Ok(VocabType::SPM),
            unknown => Err(LmTokenTypeFromIntError::UnknownValue(unknown)),
        }
    }
}

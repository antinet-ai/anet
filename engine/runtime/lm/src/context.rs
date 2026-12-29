//! Safe wrapper around `lm_context`.

use std::fmt::{Debug, Formatter};
use std::num::NonZeroI32;
use std::ptr::NonNull;
use std::slice;

use crate::batch::LmBatch;
use crate::model::{LmLoraAdapter, LmModel};
use crate::sampling::LmSampler;
use crate::timing::LmTimings;
use crate::token::data::LmTokenData;
use crate::token::data_array::LmTokenDataArray;
use crate::token::LmToken;
use crate::{
    DecodeError, EmbeddingsError, EncodeError, LmLoraAdapterRemoveError, LmLoraAdapterSetError,
};

pub mod kv_cache;
pub mod params;
pub mod session;

/// What a context and its model hold in one type of buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPart {
    /// As the runtime names it.
    pub buffer_type: String,
    /// False for the memory of a card, also where the card shares it with
    /// the processor.
    pub in_host_memory: bool,
    pub model_bytes: u64,
    /// Everything kept for the sequences but the recurrent states.
    pub cache_bytes: u64,
    /// The recurrent states, those kept to take tokens back included.
    pub state_bytes: u64,
    pub compute_bytes: u64,
}

impl MemoryPart {
    fn of(part: &anet_lm_sys::lm_ext_memory_part) -> Self {
        // SAFETY: the runtime names every buffer type with a string that
        // lives as long as the program.
        let buffer_type = unsafe { std::ffi::CStr::from_ptr(part.buffer_type) };
        Self {
            buffer_type: buffer_type.to_string_lossy().into_owned(),
            in_host_memory: part.in_host_memory,
            model_bytes: part.model_bytes,
            cache_bytes: part.cache_bytes,
            state_bytes: part.state_bytes,
            compute_bytes: part.compute_bytes,
        }
    }
}

/// Safe wrapper around `lm_context`.
#[allow(clippy::module_name_repetitions)]
pub struct LmContext<'a> {
    pub(crate) context: NonNull<anet_lm_sys::lm_context>,
    /// a reference to the contexts model.
    pub model: &'a LmModel,
    initialized_logits: Vec<i32>,
    embeddings_enabled: bool,
    /// Backend samplers kept alive for the context's lifetime.
    _backend_samplers: Vec<(i32, LmSampler)>,
}

impl Debug for LmContext<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LmContext")
            .field("context", &self.context)
            .finish()
    }
}

impl<'model> LmContext<'model> {
    pub(crate) fn new(
        lm_model: &'model LmModel,
        lm_context: NonNull<anet_lm_sys::lm_context>,
        embeddings_enabled: bool,
    ) -> Self {
        Self {
            context: lm_context,
            model: lm_model,
            initialized_logits: Vec::new(),
            embeddings_enabled,
            _backend_samplers: Vec::new(),
        }
    }

    pub(crate) fn with_samplers(
        lm_model: &'model LmModel,
        lm_context: NonNull<anet_lm_sys::lm_context>,
        embeddings_enabled: bool,
        backend_samplers: Vec<(i32, LmSampler)>,
    ) -> Self {
        Self {
            context: lm_context,
            model: lm_model,
            initialized_logits: Vec::new(),
            embeddings_enabled,
            _backend_samplers: backend_samplers,
        }
    }

    /// Gets the max number of logical tokens that can be submitted to decode. Must be greater than or equal to [`Self::n_ubatch`].
    #[must_use]
    pub fn n_batch(&self) -> u32 {
        unsafe { anet_lm_sys::lm_n_batch(self.context.as_ptr()) }
    }

    /// The raw context, for calls of the runtime this wrapper has no method for.
    #[must_use]
    pub fn as_ptr(&self) -> *mut anet_lm_sys::lm_context {
        self.context.as_ptr()
    }

    /// What the context and its model hold in each type of buffer, or would
    /// hold where the model was loaded without allocations. A drafter's
    /// context that computes in the buffers of its target reports none of
    /// its own (specs/0191).
    #[must_use]
    pub fn memory_parts(&self) -> Vec<MemoryPart> {
        let context = self.context.as_ptr();
        // SAFETY: the context is alive, and a capacity of 0 writes nothing.
        let count =
            unsafe { anet_lm_sys::lm_ext_context_memory_parts(context, std::ptr::null_mut(), 0) };
        let mut parts = Vec::with_capacity(count);
        // SAFETY: there is room for `count` parts, the runtime wrote each of
        // them, and nothing changed the context since it was asked.
        unsafe {
            anet_lm_sys::lm_ext_context_memory_parts(context, parts.as_mut_ptr(), count);
            parts.set_len(count);
        }
        parts.iter().map(MemoryPart::of).collect()
    }

    /// The output buffer, which lies in host memory. Without allocations it
    /// is the one a batch of `rows` outputs needs.
    #[must_use]
    pub fn output_bytes(&mut self, rows: i32) -> u64 {
        // SAFETY: the context is alive and borrowed for this call alone.
        unsafe { anet_lm_sys::lm_ext_context_output_bytes(self.context.as_ptr(), rows) }
    }

    /// What the context holds in host memory beside its buffers: its plans of
    /// the graphs, and the account of its cells once all of them are used.
    #[must_use]
    pub fn host_bytes(&self) -> u64 {
        // SAFETY: the context is alive, and the call only reads it.
        unsafe { anet_lm_sys::lm_ext_context_host_bytes(self.context.as_ptr()) }
    }

    /// What the runtime keeps beside its buffers to compute its last graph,
    /// or, without allocations, the most that any graph it planned needs.
    #[must_use]
    pub fn work_bytes(&self) -> u64 {
        // SAFETY: the context is alive, and the call only reads it.
        unsafe { anet_lm_sys::lm_ext_context_work_bytes(self.context.as_ptr()) }
    }

    /// Gets the max number of physical tokens (hardware level) to decode in batch. Must be less than or equal to [`Self::n_batch`].
    #[must_use]
    pub fn n_ubatch(&self) -> u32 {
        unsafe { anet_lm_sys::lm_n_ubatch(self.context.as_ptr()) }
    }

    /// Gets the size of the context.
    #[must_use]
    pub fn n_ctx(&self) -> u32 {
        unsafe { anet_lm_sys::lm_n_ctx(self.context.as_ptr()) }
    }

    /// Decodes the batch.
    ///
    /// # Errors
    ///
    /// - `DecodeError` if the decoding failed.
    ///
    /// # Panics
    ///
    /// - the returned [`std::ffi::c_int`] from lm-cpp does not fit into a i32 (this should never happen on most systems)
    pub fn decode(&mut self, batch: &mut LmBatch) -> Result<(), DecodeError> {
        let result = unsafe { anet_lm_sys::lm_decode(self.context.as_ptr(), batch.lm_batch) };

        match NonZeroI32::new(result) {
            None => {
                self.initialized_logits
                    .clone_from(&batch.initialized_logits);
                Ok(())
            }
            Some(error) => Err(DecodeError::from(error)),
        }
    }

    /// Encodes the batch.
    ///
    /// # Errors
    ///
    /// - `EncodeError` if the decoding failed.
    ///
    /// # Panics
    ///
    /// - the returned [`std::ffi::c_int`] from lm-cpp does not fit into a i32 (this should never happen on most systems)
    pub fn encode(&mut self, batch: &mut LmBatch) -> Result<(), EncodeError> {
        let result = unsafe { anet_lm_sys::lm_encode(self.context.as_ptr(), batch.lm_batch) };

        match NonZeroI32::new(result) {
            None => {
                self.initialized_logits
                    .clone_from(&batch.initialized_logits);
                Ok(())
            }
            Some(error) => Err(EncodeError::from(error)),
        }
    }

    /// Get the embeddings for the `i`th sequence in the current context.
    ///
    /// # Returns
    ///
    /// A slice containing the embeddings for the last decoded batch.
    /// The size is the pooling-derived output width: `n_cls_out` for RANK,
    /// `n_embd_out` otherwise — NOT `n_embd` (lm.h:1029 /
    /// lm-context.cpp's extraction switch).
    ///
    /// # Errors
    ///
    /// - When the current context was constructed without enabling embeddings.
    /// - If the current model had a pooling type of [`anet_lm_sys::LM_POOLING_TYPE_NONE`]
    /// - If the given sequence index exceeds the max sequence id.
    ///
    /// # Panics
    ///
    /// * `n_embd` does not fit into a usize
    pub fn embeddings_seq_ith(&self, i: i32) -> Result<&[f32], EmbeddingsError> {
        if !self.embeddings_enabled {
            return Err(EmbeddingsError::NotEnabled);
        }

        unsafe {
            let embedding = anet_lm_sys::lm_get_embeddings_seq(self.context.as_ptr(), i);

            // Technically also possible whenever `i >= max(batch.n_seq)`, but can't check that here.
            if embedding.is_null() {
                Err(EmbeddingsError::NonePoolType)
            } else {
                Ok(slice::from_raw_parts(embedding, self.embeddings_out_len()))
            }
        }
    }

    /// Get the embeddings for the `i`th token in the current context.
    ///
    /// # Returns
    ///
    /// A slice containing the embeddings for the last decoded batch of the given token.
    /// The size is the pooling-derived output width: `n_cls_out` for RANK,
    /// `n_embd_out` otherwise — NOT `n_embd` (lm.h:1029 /
    /// lm-context.cpp's extraction switch).
    ///
    /// # Errors
    ///
    /// - When the current context was constructed without enabling embeddings.
    /// - When the given token didn't have logits enabled when it was passed.
    /// - If the given token index exceeds the max token id.
    ///
    /// # Panics
    ///
    /// * `n_embd` does not fit into a usize
    pub fn embeddings_ith(&self, i: i32) -> Result<&[f32], EmbeddingsError> {
        if !self.embeddings_enabled {
            return Err(EmbeddingsError::NotEnabled);
        }

        unsafe {
            let embedding = anet_lm_sys::lm_get_embeddings_ith(self.context.as_ptr(), i);
            // Technically also possible whenever `i >= batch.n_tokens`, but no good way of checking `n_tokens` here.
            if embedding.is_null() {
                Err(EmbeddingsError::LogitsNotEnabled)
            } else {
                Ok(slice::from_raw_parts(embedding, self.embeddings_out_len()))
            }
        }
    }

    /// The pooling the context runs with, as the runtime resolved it from
    /// the parameters and the model's metadata.
    pub fn pooling_type(&self) -> crate::context::params::LmPoolingType {
        let pooling = unsafe { anet_lm_sys::lm_pooling_type(self.context.as_ptr()) };
        crate::context::params::LmPoolingType::from(pooling)
    }

    /// The correct output width for an embeddings read, keyed on the context's
    /// LIVE pooling type rather than the model's `n_embd`.
    ///
    /// RANK reads return `float[n_cls_out]` (default 1) per lm.h:1029; every
    /// other pooling mode extracts at `n_embd_out` per lm-context.cpp's
    /// extraction switch (which diverges from `n_embd` whenever
    /// `{arch}.embedding_length_out` is present).
    fn embeddings_out_len(&self) -> usize {
        let pooling = unsafe { anet_lm_sys::lm_pooling_type(self.context.as_ptr()) };
        if pooling == anet_lm_sys::LM_POOLING_TYPE_RANK {
            usize::try_from(self.model.n_cls_out()).expect("n_cls_out does not fit into a usize")
        } else {
            usize::try_from(self.model.n_embd_out()).expect("n_embd_out does not fit into a usize")
        }
    }

    /// Get the logits for the last token in the context.
    ///
    /// # Returns
    /// An iterator over unsorted `LmTokenData` containing the
    /// logits for the last token in the context.
    ///
    /// # Panics
    ///
    /// - underlying logits data is null
    pub fn candidates(&self) -> impl Iterator<Item = LmTokenData> + '_ {
        (0_i32..).zip(self.get_logits()).map(|(i, logit)| {
            let token = LmToken::new(i);
            LmTokenData::new(token, *logit, 0_f32)
        })
    }

    /// Get the token data array for the last token in the context.
    ///
    /// This is a convience method that implements:
    /// ```ignore
    /// LmTokenDataArray::from_iter(ctx.candidates(), false)
    /// ```
    ///
    /// # Panics
    ///
    /// - underlying logits data is null
    #[must_use]
    pub fn token_data_array(&self) -> LmTokenDataArray {
        LmTokenDataArray::from_iter(self.candidates(), false)
    }

    /// Token logits obtained from the last call to `decode()`.
    /// The logits for which `batch.logits[i] != 0` are stored contiguously
    /// in the order they have appeared in the batch.
    /// Rows: number of tokens for which `batch.logits[i] != 0`
    /// Cols: `n_vocab`
    ///
    /// # Returns
    ///
    /// A slice containing the logits for the last decoded token.
    /// The size corresponds to the `n_vocab` parameter of the context's model.
    ///
    /// # Panics
    ///
    /// - `n_vocab` does not fit into a usize
    /// - token data returned is null
    #[must_use]
    pub fn get_logits(&self) -> &[f32] {
        let data = unsafe { anet_lm_sys::lm_get_logits(self.context.as_ptr()) };
        assert!(!data.is_null(), "logits data for last token is null");
        let len = usize::try_from(self.model.n_vocab()).expect("n_vocab does not fit into a usize");

        unsafe { slice::from_raw_parts(data, len) }
    }

    /// Get the logits for the ith token in the context.
    ///
    /// # Panics
    ///
    /// - logit `i` is not initialized.
    pub fn candidates_ith(&self, i: i32) -> impl Iterator<Item = LmTokenData> + '_ {
        (0_i32..).zip(self.get_logits_ith(i)).map(|(i, logit)| {
            let token = LmToken::new(i);
            LmTokenData::new(token, *logit, 0_f32)
        })
    }

    /// Get the token data array for the ith token in the context.
    ///
    /// This is a convience method that implements:
    /// ```ignore
    /// LmTokenDataArray::from_iter(ctx.candidates_ith(i), false)
    /// ```
    ///
    /// # Panics
    ///
    /// - logit `i` is not initialized.
    #[must_use]
    pub fn token_data_array_ith(&self, i: i32) -> LmTokenDataArray {
        LmTokenDataArray::from_iter(self.candidates_ith(i), false)
    }

    /// Get the logits for the ith token in the context.
    ///
    /// # Panics
    ///
    /// - `i` is greater than `n_ctx`
    /// - `n_vocab` does not fit into a usize
    /// - logit `i` is not initialized.
    #[must_use]
    pub fn get_logits_ith(&self, i: i32) -> &[f32] {
        assert!(
            self.initialized_logits.contains(&i),
            "logit {i} is not initialized. only {:?} is",
            self.initialized_logits
        );
        assert!(
            self.n_ctx() > u32::try_from(i).expect("i does not fit into a u32"),
            "n_ctx ({}) must be greater than i ({})",
            self.n_ctx(),
            i
        );

        let data = unsafe { anet_lm_sys::lm_get_logits_ith(self.context.as_ptr(), i) };
        assert!(
            !data.is_null(),
            "lm_get_logits_ith returned null for index {i}"
        );
        let len = usize::try_from(self.model.n_vocab()).expect("n_vocab does not fit into a usize");

        unsafe { slice::from_raw_parts(data, len) }
    }

    /// Reset the timings for the context.
    pub fn reset_timings(&mut self) {
        unsafe { anet_lm_sys::lm_perf_context_reset(self.context.as_ptr()) }
    }

    /// Returns the timings for the context.
    pub fn timings(&mut self) -> LmTimings {
        let timings = unsafe { anet_lm_sys::lm_perf_context(self.context.as_ptr()) };
        LmTimings { timings }
    }

    /// Sets a lora adapter.
    ///
    /// # Errors
    ///
    /// See [`LmLoraAdapterSetError`] for more information.
    pub fn lora_adapter_set(
        &self,
        adapter: &mut LmLoraAdapter<'_>,
        scale: f32,
    ) -> Result<(), LmLoraAdapterSetError> {
        let mut adapters = [adapter.lora_adapter.as_ptr()];
        let mut scales = [scale];
        let err_code = unsafe {
            anet_lm_sys::lm_set_adapters_lora(
                self.context.as_ptr(),
                adapters.as_mut_ptr(),
                1,
                scales.as_mut_ptr(),
            )
        };
        if err_code != 0 {
            return Err(LmLoraAdapterSetError::ErrorResult(err_code));
        }

        tracing::debug!("Set lora adapter");
        Ok(())
    }

    /// Remove all lora adapters.
    ///
    /// Note: The runtime API now replaces all adapters at once via
    /// `lm_set_adapters_lora`. This clears all adapters from the context.
    ///
    /// # Errors
    ///
    /// See [`LmLoraAdapterRemoveError`] for more information.
    pub fn lora_adapter_remove(
        &self,
        _adapter: &mut LmLoraAdapter<'_>,
    ) -> Result<(), LmLoraAdapterRemoveError> {
        let err_code = unsafe {
            anet_lm_sys::lm_set_adapters_lora(
                self.context.as_ptr(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            )
        };
        if err_code != 0 {
            return Err(LmLoraAdapterRemoveError::ErrorResult(err_code));
        }

        tracing::debug!("Remove lora adapter");
        Ok(())
    }

    /// Get the backend-sampled token at the given index.
    ///
    /// This is part of the experimental backend sampling API. Only usable
    /// when the context was created with at least one `lm_sampler_seq_config`.
    ///
    /// Returns `None` if no token was sampled at the given index
    /// (i.e. the C API returned `LM_TOKEN_NULL`).
    ///
    /// # Arguments
    ///
    /// * `i` - The token index, matching the order from the batch.
    #[must_use]
    pub fn sampled_token_ith(&self, i: i32) -> Option<LmToken> {
        let token = unsafe { anet_lm_sys::lm_get_sampled_token_ith(self.context.as_ptr(), i) };
        // LM_TOKEN_NULL is #define'd as -1 in lm.h (not exposed by bindgen)
        if token == -1 {
            None
        } else {
            Some(LmToken(token))
        }
    }

    /// Print a breakdown of per-device memory use to the default logger.
    #[cfg(feature = "common")]
    pub fn print_memory_breakdown(&self) {
        unsafe { anet_lm_sys::lm_ext_memory_breakdown_print(self.context.as_ptr()) }
    }
}

impl Drop for LmContext<'_> {
    fn drop(&mut self) {
        unsafe { anet_lm_sys::lm_free(self.context.as_ptr()) }
    }
}

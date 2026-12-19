//! an rusty equivalent of `lm_token_data_array`.
use std::ptr;

use crate::{sampling::LmSampler, token::data::LmTokenData};

use super::LmToken;

/// a safe wrapper around `lm_token_data_array`.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::module_name_repetitions)]
pub struct LmTokenDataArray {
    /// the underlying data
    pub data: Vec<LmTokenData>,
    /// the index of the selected token in ``data``
    pub selected: Option<usize>,
    /// is the data sorted?
    pub sorted: bool,
}

impl LmTokenDataArray {
    /// Create a new `LmTokenDataArray` from a vector and whether or not the data is sorted.
    ///
    /// ```
    /// # use anet_lm::token::data::LmTokenData;
    /// # use anet_lm::token::data_array::LmTokenDataArray;
    /// # use anet_lm::token::LmToken;
    /// let array = LmTokenDataArray::new(vec![
    ///         LmTokenData::new(LmToken(0), 0.0, 0.0),
    ///         LmTokenData::new(LmToken(1), 0.1, 0.1)
    ///    ], false);
    /// assert_eq!(array.data.len(), 2);
    /// assert_eq!(array.sorted, false);
    /// ```
    #[must_use]
    pub fn new(data: Vec<LmTokenData>, sorted: bool) -> Self {
        Self {
            data,
            selected: None,
            sorted,
        }
    }

    /// Create a new `LmTokenDataArray` from an iterator and whether or not the data is sorted.
    /// ```
    /// # use anet_lm::token::data::LmTokenData;
    /// # use anet_lm::token::data_array::LmTokenDataArray;
    /// # use anet_lm::token::LmToken;
    /// let array = LmTokenDataArray::from_iter([
    ///     LmTokenData::new(LmToken(0), 0.0, 0.0),
    ///     LmTokenData::new(LmToken(1), 0.1, 0.1)
    /// ], false);
    /// assert_eq!(array.data.len(), 2);
    /// assert_eq!(array.sorted, false);
    pub fn from_iter<T>(data: T, sorted: bool) -> LmTokenDataArray
    where
        T: IntoIterator<Item = LmTokenData>,
    {
        Self::new(data.into_iter().collect(), sorted)
    }

    /// Returns the current selected token, if one exists.
    #[must_use]
    pub fn selected_token(&self) -> Option<LmToken> {
        self.data.get(self.selected?).map(LmTokenData::id)
    }
}

impl LmTokenDataArray {
    /// Modify the underlying data as a `lm_token_data_array`. and reconstruct the `LmTokenDataArray`.
    ///
    /// # Panics
    ///
    /// Panics if some of the safety conditions are not met. (we cannot check all of them at
    /// runtime so breaking them is UB)
    ///
    /// SAFETY:
    /// The returned array formed by the data pointer and the length must entirely consist of
    /// initialized token data and the length must be less than the capacity of this array's data
    /// buffer.
    /// if the data is not sorted, sorted must be false.
    pub(crate) unsafe fn modify_as_c_lm_token_data_array<T>(
        &mut self,
        modify: impl FnOnce(&mut anet_lm_sys::lm_token_data_array) -> T,
    ) -> T {
        let size = self.data.len();
        let data = self
            .data
            .as_mut_ptr()
            .cast::<anet_lm_sys::lm_token_data>();

        let mut c_lm_token_data_array = anet_lm_sys::lm_token_data_array {
            data,
            size,
            selected: self.selected.and_then(|s| s.try_into().ok()).unwrap_or(-1),
            sorted: self.sorted,
        };

        let result = modify(&mut c_lm_token_data_array);

        assert!(
            c_lm_token_data_array.size <= self.data.capacity(),
            "Size of the returned array exceeds the data buffer's capacity!"
        );
        if !ptr::eq(c_lm_token_data_array.data, data) {
            ptr::copy(
                c_lm_token_data_array.data,
                data,
                c_lm_token_data_array.size,
            );
        }
        self.data.set_len(c_lm_token_data_array.size);

        self.sorted = c_lm_token_data_array.sorted;
        self.selected = c_lm_token_data_array
            .selected
            .try_into()
            .ok()
            .filter(|&s| s < self.data.len());

        result
    }

    /// Modifies the data array by applying a sampler to it
    pub fn apply_sampler(&mut self, sampler: &LmSampler) {
        unsafe {
            self.modify_as_c_lm_token_data_array(|c_lm_token_data_array| {
                anet_lm_sys::lm_sampler_apply(sampler.sampler, c_lm_token_data_array);
            });
        }
    }

    /// Modifies the data array by applying a sampler to it
    #[must_use]
    pub fn with_sampler(mut self, sampler: &mut LmSampler) -> Self {
        self.apply_sampler(sampler);
        self
    }

    /// Randomly selects a token from the candidates based on their probabilities.
    ///
    /// # Panics
    /// If the internal the runtime sampler fails to select a token.
    pub fn sample_token(&mut self, seed: u32) -> LmToken {
        self.apply_sampler(&LmSampler::dist(seed));
        self.selected_token()
            .expect("Dist sampler failed to select a token!")
    }

    /// Selects the token with the highest probability.
    ///
    /// # Panics
    /// If the internal the runtime sampler fails to select a token.
    pub fn sample_token_greedy(&mut self) -> LmToken {
        self.apply_sampler(&LmSampler::greedy());
        self.selected_token()
            .expect("Greedy sampler failed to select a token!")
    }
}

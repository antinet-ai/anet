//! Safe wrappers around `lm_token_data` and `lm_token_data_array`.

use std::fmt::Debug;
use std::fmt::Display;

pub mod data;
pub mod data_array;
pub mod logit_bias;

/// A safe wrapper for `lm_token`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[allow(clippy::module_name_repetitions)]
pub struct LmToken(pub anet_lm_sys::lm_token);

impl Display for LmToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl LmToken {
    /// Create a new `LmToken` from a i32.
    ///
    /// ```
    /// # use anet_lm::token::LmToken;
    /// let token = LmToken::new(0);
    /// assert_eq!(token, LmToken(0));
    /// ```
    #[must_use]
    pub fn new(token_id: i32) -> Self {
        Self(token_id)
    }
}

//! Safe wrapper around `lm_logit_bias`.
use crate::token::LmToken;

/// A transparent wrapper around `lm_logit_bias`.
///
/// Represents a bias to be applied to a specific token during text generation.
/// The bias modifies the likelihood of the token being selected.
///
/// Do not rely on `repr(transparent)` for this type. It should be considered an implementation
/// detail and may change across minor versions.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
#[allow(clippy::module_name_repetitions)]
pub struct LmLogitBias {
    logit_bias: anet_lm_sys::lm_logit_bias,
}

impl LmLogitBias {
    /// Creates a new logit bias for a specific token with the given bias value.
    ///
    /// # Examples
    /// ```
    /// # use anet_lm::token::{LmToken, logit_bias::LmLogitBias};
    /// let token = LmToken::new(1);
    /// let bias = LmLogitBias::new(token, 1.5);
    /// ```
    #[must_use]
    pub fn new(LmToken(token): LmToken, bias: f32) -> Self {
        Self {
            logit_bias: anet_lm_sys::lm_logit_bias { token, bias },
        }
    }

    /// Gets the token this bias applies to.
    ///
    /// # Examples
    /// ```
    /// # use anet_lm::token::{LmToken, logit_bias::LmLogitBias};
    /// let token = LmToken::new(1);
    /// let bias = LmLogitBias::new(token, 1.5);
    /// assert_eq!(bias.token(), token);
    /// ```
    #[must_use]
    pub fn token(&self) -> LmToken {
        LmToken(self.logit_bias.token)
    }

    /// Gets the bias value.
    ///
    /// # Examples
    /// ```
    /// # use anet_lm::token::{LmToken, logit_bias::LmLogitBias};
    /// let token = LmToken::new(1);
    /// let bias = LmLogitBias::new(token, 1.5);
    /// assert_eq!(bias.bias(), 1.5);
    /// ```
    #[must_use]
    pub fn bias(&self) -> f32 {
        self.logit_bias.bias
    }

    /// Sets the token this bias applies to.
    ///
    /// # Examples
    /// ```
    /// # use anet_lm::token::{LmToken, logit_bias::LmLogitBias};
    /// let token = LmToken::new(1);
    /// let mut bias = LmLogitBias::new(token, 1.5);
    /// let new_token = LmToken::new(2);
    /// bias.set_token(new_token);
    /// assert_eq!(bias.token(), new_token);
    /// ```
    pub fn set_token(&mut self, token: LmToken) {
        self.logit_bias.token = token.0;
    }

    /// Sets the bias value.
    ///
    /// # Examples
    /// ```
    /// # use anet_lm::token::{LmToken, logit_bias::LmLogitBias};
    /// let token = LmToken::new(1);
    /// let mut bias = LmLogitBias::new(token, 1.5);
    /// bias.set_bias(2.0);
    /// assert_eq!(bias.bias(), 2.0);
    /// ```
    pub fn set_bias(&mut self, bias: f32) {
        self.logit_bias.bias = bias;
    }
}

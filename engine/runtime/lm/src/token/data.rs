//! Safe wrapper around `lm_token_data`.
use crate::token::LmToken;

/// A transparent wrapper around `lm_token_data`.
///
/// Do not rely on `repr(transparent)` for this type. It should be considered an implementation
/// detail and may change across minor versions.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
#[allow(clippy::module_name_repetitions)]
pub struct LmTokenData {
    data: anet_lm_sys::lm_token_data,
}

impl LmTokenData {
    /// Create a new token data from a token, logit, and probability.
    /// ```
    /// # use anet_lm::token::LmToken;
    /// # use anet_lm::token::data::LmTokenData;
    /// let token = LmToken::new(1);
    /// let token_data = LmTokenData::new(token, 1.0, 1.0);
    #[must_use]
    pub fn new(LmToken(id): LmToken, logit: f32, p: f32) -> Self {
        LmTokenData {
            data: anet_lm_sys::lm_token_data { id, logit, p },
        }
    }
    /// Get the token's id
    /// ```
    /// # use anet_lm::token::LmToken;
    /// # use anet_lm::token::data::LmTokenData;
    /// let token = LmToken::new(1);
    /// let token_data = LmTokenData::new(token, 1.0, 1.0);
    /// assert_eq!(token_data.id(), token);
    /// ```
    #[must_use]
    pub fn id(&self) -> LmToken {
        LmToken(self.data.id)
    }

    /// Get the token's logit
    /// ```
    /// # use anet_lm::token::LmToken;
    /// # use anet_lm::token::data::LmTokenData;
    /// let token = LmToken::new(1);
    /// let token_data = LmTokenData::new(token, 1.0, 1.0);
    /// assert_eq!(token_data.logit(), 1.0);
    /// ```
    #[must_use]
    pub fn logit(&self) -> f32 {
        self.data.logit
    }

    /// Get the token's probability
    /// ```
    /// # use anet_lm::token::LmToken;
    /// # use anet_lm::token::data::LmTokenData;
    /// let token = LmToken::new(1);
    /// let token_data = LmTokenData::new(token, 1.0, 1.0);
    /// assert_eq!(token_data.p(), 1.0);
    /// ```
    #[must_use]
    pub fn p(&self) -> f32 {
        self.data.p
    }

    /// Set the token's id
    /// ```
    /// # use anet_lm::token::LmToken;
    /// # use anet_lm::token::data::LmTokenData;
    /// let token = LmToken::new(1);
    /// let mut token_data = LmTokenData::new(token, 1.0, 1.0);
    /// token_data.set_id(LmToken::new(2));
    /// assert_eq!(token_data.id(), LmToken::new(2));
    /// ```
    pub fn set_id(&mut self, id: LmToken) {
        self.data.id = id.0;
    }

    /// Set the token's logit
    /// ```
    /// # use anet_lm::token::LmToken;
    /// # use anet_lm::token::data::LmTokenData;
    /// let token = LmToken::new(1);
    /// let mut token_data = LmTokenData::new(token, 1.0, 1.0);
    /// token_data.set_logit(2.0);
    /// assert_eq!(token_data.logit(), 2.0);
    /// ```
    pub fn set_logit(&mut self, logit: f32) {
        self.data.logit = logit;
    }

    /// Set the token's probability
    /// ```
    /// # use anet_lm::token::LmToken;
    /// # use anet_lm::token::data::LmTokenData;
    /// let token = LmToken::new(1);
    /// let mut token_data = LmTokenData::new(token, 1.0, 1.0);
    /// token_data.set_p(2.0);
    /// assert_eq!(token_data.p(), 2.0);
    /// ```
    pub fn set_p(&mut self, p: f32) {
        self.data.p = p;
    }
}

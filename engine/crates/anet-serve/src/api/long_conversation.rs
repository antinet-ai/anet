//! The header by which a caller that shortens its own conversations asks for
//! a refusal in place of the turns specs/0052 drops (specs/0171, CDA-22).

use crate::errors::ServeError;
use axum::http::HeaderMap;
use std::num::NonZeroU32;

/// How much of the context a conversation that keeps its turns has to leave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnswerRoom {
    OneToken,
    /// For a caller to whom an answer cut short is a failure (CDA-31).
    WholeAnswer,
}

impl AnswerRoom {
    pub(super) fn tokens(self, answer_limit: NonZeroU32) -> NonZeroU32 {
        match self {
            Self::OneToken => NonZeroU32::MIN,
            Self::WholeAnswer => answer_limit,
        }
    }
}

const HEADER: &str = "anet-long-conversation";
const REFUSE: &str = "refuse";

pub(super) fn keeps_its_turns(headers: &HeaderMap) -> Result<bool, ServeError> {
    match headers.get(HEADER) {
        None => Ok(false),
        Some(asked) if asked == REFUSE => Ok(true),
        Some(_) => Err(ServeError::Bound {
            field: HEADER,
            reason: format!("only {REFUSE:?} is allowed"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn only_the_one_value_is_taken() {
        let mut headers = HeaderMap::new();
        assert!(!keeps_its_turns(&headers).unwrap());
        headers.insert(HEADER, HeaderValue::from_static(REFUSE));
        assert!(keeps_its_turns(&headers).unwrap());
        headers.insert(HEADER, HeaderValue::from_static("drop"));
        assert!(matches!(
            keeps_its_turns(&headers),
            Err(ServeError::Bound { field: HEADER, .. })
        ));
    }
}

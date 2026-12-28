//! Text an answer owes after a refused call (specs/0170, TCL-19) and after
//! its thinking (specs/0186, TQA-18): a model may otherwise end there and
//! leave its caller with nothing.

use anet_lm::model::LmModel;
use anet_lm::token::LmToken;

use crate::chat::generated_token_bytes;
use crate::token_selection::ThinkingMarkers;

/// How many tokens without text an answer that owes some may spend before
/// only tokens with text are chosen.
pub(crate) const MOST_SILENT_TOKENS: u32 = 16;

/// Whether `token` holds text other than white space. One whose text cannot
/// be read holds none here; reading the answer reports it if it is ever
/// chosen.
pub(crate) fn holds_text(model: &LmModel, token: LmToken) -> bool {
    generated_token_bytes(model, token).is_ok_and(|bytes| {
        String::from_utf8_lossy(&bytes)
            .chars()
            .any(|character| !character.is_whitespace())
    })
}

/// The state of an answer whose thinking block is closed, until the answer
/// holds text or starts a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextOwedAfterThinking {
    markers: ThinkingMarkers,
    silent_tokens: u32,
}

impl TextOwedAfterThinking {
    pub(crate) fn new(markers: ThinkingMarkers) -> Self {
        Self {
            markers,
            silent_tokens: 0,
        }
    }

    /// What a second block holds is hidden from the caller, so none is opened
    /// before there is text.
    pub(crate) fn allows(&self, model: &LmModel, token: LmToken) -> bool {
        !model.is_eog_token(token)
            && token != self.markers.open()
            && (self.silent_tokens < MOST_SILENT_TOKENS || self.is_settled_by(model, token))
    }

    /// The state after `token` was written, or `None` once it gave text.
    pub(crate) fn after(self, model: &LmModel, token: LmToken) -> Option<Self> {
        (!self.is_settled_by(model, token)).then(|| Self {
            silent_tokens: self.silent_tokens.saturating_add(1),
            ..self
        })
    }

    fn is_settled_by(&self, model: &LmModel, token: LmToken) -> bool {
        token != self.markers.open() && token != self.markers.close() && holds_text(model, token)
    }
}

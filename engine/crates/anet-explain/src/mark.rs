//! One text that marks a part of an answer, found in what a model wrote
//! (specs/0190). Most marks hold a token their vocabulary keeps apart from
//! ordinary text; the same text spelled in ordinary tokens is no mark, as the
//! runtime's reader takes it too.

use std::ops::Range;

use anet_lm::model::{AddBos, LmModel};
use anet_lm::token::LmToken;
use anet_lm::token_type::LmTokenAttr;

use crate::errors::ToolCallError;
use crate::tokenizer::is_control_token;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Mark {
    text: String,
    /// Where in the text its first special token begins.
    special_at: Option<usize>,
}

/// What a model wrote, control tokens included, and where its special tokens
/// begin.
#[derive(Debug, Clone, Default)]
pub(crate) struct Written {
    pub(crate) text: Vec<u8>,
    special_starts: Vec<usize>,
}

/// Whether the vocabulary keeps `token` apart from ordinary text.
pub(crate) fn is_special(model: &LmModel, token: LmToken) -> bool {
    is_control_token(model, token) || model.token_attr(token).contains(LmTokenAttr::UserDefined)
}

/// The tokens of `text`, a template's. Some vocabularies put a space before
/// the text they are given and after each control token, which the template
/// did not write.
pub(crate) fn tokens_as_written(
    model: &LmModel,
    text: &str,
) -> Result<Vec<LmToken>, ToolCallError> {
    let tokens = model
        .str_to_token(text, AddBos::Never)
        .map_err(|_| ToolCallError::Tokens)?;
    let mut rest = text.as_bytes();
    let mut written = Vec::with_capacity(tokens.len());
    for token in tokens {
        let text = model
            .token_to_piece_bytes(token, 256, true, None)
            .map_err(|_| ToolCallError::Tokens)?;
        match rest.strip_prefix(text.as_slice()) {
            Some(after) => rest = after,
            None if text == b" " => continue,
            None => {}
        }
        written.push(token);
    }
    Ok(written)
}

/// Whether the tokens of `text` spell it as it is. A vocabulary that puts a
/// space into the word after a control token spells marks in another way than
/// its template.
pub(crate) fn is_spelled_as_it_is(model: &LmModel, text: &str) -> Result<bool, ToolCallError> {
    let mut spelled = Vec::with_capacity(text.len());
    for token in tokens_as_written(model, text)? {
        let piece = model.token_to_piece_bytes(token, 256, true, None);
        spelled.extend(piece.map_err(|_| ToolCallError::Tokens)?);
    }
    Ok(spelled == text.as_bytes())
}

impl Mark {
    /// `text` as a mark of a model whose vocabulary has no token for any part
    /// of it.
    pub(crate) fn spelled(text: &str) -> Self {
        Self {
            text: text.to_string(),
            special_at: None,
        }
    }

    /// `text` as `model` writes it.
    pub(crate) fn of(model: &LmModel, text: &str) -> Self {
        let special_at = model
            .str_to_token(text, AddBos::Never)
            .unwrap_or_default()
            .into_iter()
            .filter(|token| is_special(model, *token))
            .filter_map(|token| {
                let spelled = model.token_to_piece_bytes(token, 256, true, None).ok()?;
                let spelled = String::from_utf8(spelled).ok()?;
                (!spelled.trim().is_empty())
                    .then(|| text.find(&spelled))
                    .flatten()
            })
            .min();
        Self {
            text: text.to_string(),
            special_at,
        }
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Where it first stands in `written` from `from` on.
    pub(crate) fn find_in(&self, written: &Written, from: usize) -> Option<Range<usize>> {
        if self.is_empty() {
            return None;
        }
        let rest = written.text.get(from..)?;
        rest.windows(self.text.len())
            .enumerate()
            .filter(|(_, window)| *window == self.text.as_bytes())
            .map(|(at, _)| from + at)
            .find(|at| self.is_written_at(written, *at))
            .map(|at| at..at + self.text.len())
    }

    /// Whether `written` is the beginning of this mark, or begins with it.
    pub(crate) fn may_begin(&self, written: &Written) -> bool {
        let shared = written.text.len().min(self.text.len());
        shared > 0
            && written.text[..shared] == self.text.as_bytes()[..shared]
            && (self.special_at.is_none_or(|at| at >= shared) || self.is_written_at(written, 0))
    }

    fn is_written_at(&self, written: &Written, at: usize) -> bool {
        self.special_at
            .is_none_or(|special_at| written.special_starts.contains(&(at + special_at)))
    }
}

impl Written {
    pub(crate) fn of(text: &str, special_starts: &[usize]) -> Self {
        Self {
            text: text.as_bytes().to_vec(),
            special_starts: special_starts.to_vec(),
        }
    }

    pub(crate) fn push(&mut self, text: &[u8], is_special: bool) {
        if is_special {
            self.special_starts.push(self.text.len());
        }
        self.text.extend_from_slice(text);
    }

    /// Drops all but the last `kept` bytes.
    pub(crate) fn keep_the_last(&mut self, kept: usize) {
        let dropped = self.text.len().saturating_sub(kept);
        self.text.drain(..dropped);
        self.special_starts.retain(|start| *start >= dropped);
        for start in &mut self.special_starts {
            *start -= dropped;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.text.clear();
        self.special_starts.clear();
    }
}

//! A prompt as the model's context holds it: one entry per position, and
//! beside them the media that lie on some of the positions (specs/0183,
//! CCO-6).

use std::collections::BTreeMap;
use std::sync::Arc;

use anet_lm::mtmd::MtmdInputChunk;
use anet_lm::token::LmToken;

use crate::errors::TokenizationError;

/// A projector chunk the engine evaluates as one unit. It is immutable once
/// made and read by the engine thread alone under the inference lock, which
/// is why it may cross into that thread.
pub struct MediaChunk {
    chunk: MtmdInputChunk<'static>,
    n_positions: u32,
    /// The context cells the chunk fills: one per embedding, more than its
    /// positions under M-RoPE (specs/0144, LCF-12).
    n_cells: usize,
}

// SAFETY: the chunk is plain data the runtime wrote once; nothing mutates it
// after creation, and the only reader is the engine thread that holds the
// global inference lock while it evaluates it.
unsafe impl Send for MediaChunk {}
unsafe impl Sync for MediaChunk {}

impl MediaChunk {
    pub(crate) fn chunk(&self) -> &MtmdInputChunk<'static> {
        &self.chunk
    }

    fn positions(&self) -> usize {
        self.n_positions as usize
    }
}

impl std::fmt::Debug for MediaChunk {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MediaChunk")
            .field("n_positions", &self.n_positions)
            .field("n_cells", &self.n_cells)
            .finish_non_exhaustive()
    }
}

/// What one context position holds, for comparing a prompt with what is
/// cached (specs/0063, PCH-3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PositionKey {
    Token(i32),
    /// A position of a medium, which is named by the SHA-256 of its bytes
    /// and which of its chunks lies here, so an unchanged medium keeps its
    /// place in the context across turns.
    Media {
        name: Arc<str>,
        position_in_chunk: u32,
    },
}

/// The next part of a prompt to read.
pub(crate) enum PromptPiece {
    Tokens(Vec<i32>),
    /// A media chunk, which is read whole.
    Media(Arc<MediaChunk>),
}

#[derive(Clone, Debug, Default)]
pub struct PromptTokens {
    positions: Vec<PositionKey>,
    /// By the first position each lies on.
    media: BTreeMap<usize, Arc<MediaChunk>>,
}

impl PromptTokens {
    pub(crate) fn of_text(tokens: &[LmToken]) -> Self {
        let mut prompt = Self::default();
        prompt.push_text(tokens);
        prompt
    }

    pub(crate) fn push_text(&mut self, tokens: &[LmToken]) {
        self.positions
            .extend(tokens.iter().map(|token| PositionKey::Token(token.0)));
    }

    /// Places the next chunk of a medium after what the prompt holds. A
    /// chunk of no positions has no place and is refused.
    pub(crate) fn push_medium(
        &mut self,
        name: String,
        chunk: MtmdInputChunk<'static>,
        n_positions: u32,
        n_cells: usize,
    ) -> Result<(), TokenizationError> {
        if n_positions == 0 {
            return Err(TokenizationError::MediaChunkWithoutPositions);
        }
        let name: Arc<str> = Arc::from(name);
        let medium = Arc::new(MediaChunk {
            chunk,
            n_positions,
            n_cells,
        });
        self.media.insert(self.positions.len(), medium);
        self.positions.extend(
            (0..n_positions).map(|position_in_chunk| PositionKey::Media {
                name: Arc::clone(&name),
                position_in_chunk,
            }),
        );
        Ok(())
    }

    pub fn n_positions(&self) -> usize {
        self.positions.len()
    }

    /// The context cells the prompt fills: one for each token, and those of
    /// each medium.
    pub fn n_cells(&self) -> usize {
        let on_media: usize = self.media.values().map(|medium| medium.positions()).sum();
        let of_media: usize = self.media.values().map(|medium| medium.n_cells).sum();
        self.n_positions() - on_media + of_media
    }

    /// The token at each position, `None` where a medium lies.
    pub fn token_ids(&self) -> Vec<Option<i32>> {
        self.positions.iter().map(PositionKey::token).collect()
    }

    /// The text at the prompt's end, back to the last medium.
    pub(crate) fn text_after_media(&self) -> Vec<LmToken> {
        let start = self
            .media
            .last_key_value()
            .map_or(0, |(first, medium)| first + medium.positions());
        self.positions[start..]
            .iter()
            .filter_map(PositionKey::token)
            .map(LmToken::new)
            .collect()
    }

    pub(crate) fn position_keys(&self) -> &[PositionKey] {
        &self.positions
    }

    /// The piece to read from position `index` on: the medium that starts
    /// there, or at most `budget` tokens of text. `None` past the end and
    /// inside a medium.
    pub(crate) fn piece_at(&self, index: usize, budget: usize) -> Option<PromptPiece> {
        if let Some(medium) = self.media.get(&index) {
            return Some(PromptPiece::Media(Arc::clone(medium)));
        }
        let tokens: Vec<i32> = self
            .positions
            .get(index..)?
            .iter()
            .take(budget)
            .map_while(PositionKey::token)
            .collect();
        (!tokens.is_empty()).then_some(PromptPiece::Tokens(tokens))
    }
}

impl PositionKey {
    fn token(&self) -> Option<i32> {
        match self {
            Self::Token(token) => Some(*token),
            Self::Media { .. } => None,
        }
    }
}

#[cfg(test)]
#[path = "prompt_tokens_tests.rs"]
mod tests;

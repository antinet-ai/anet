use core::fmt;
use std::fmt::Display;
use std::fmt::Formatter;

use ahash::AHasher;
use llama_cpp_2::{
    model::{AddBos, LlamaModel},
    token::LlamaToken,
    token_type::LlamaTokenAttr,
};
use std::hash::{Hash, Hasher};

use crate::chat::Message;
use crate::errors::{Refusal, RenderError, TokenizationError};
use crate::template::{ChatTemplate, ChatTemplateContext};

const ADD_SPECIAL_TOKENS: AddBos = AddBos::Always;

/// Stands for each message's content in the second rendering of specs/0018
/// CTL-1: a private-use character, which no vocabulary read so far uses in a
/// control token. One that did would make every conversation differ and be
/// refused, which fails closed.
const CONTENT_PLACEHOLDER: &str = "\u{E000}";

#[derive(Clone, Debug, Default)]
pub struct Prompt {
    text: String,
}

impl Display for Prompt {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.text)
    }
}

impl Prompt {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_text(&mut self, text: impl Into<String>) {
        self.text.push_str(&text.into());
    }

    pub fn len(&self) -> usize {
        self.text.len()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
}

pub trait Promptable {
    fn to_prompt(&self) -> Prompt;
}

impl Promptable for String {
    fn to_prompt(&self) -> Prompt {
        Prompt { text: self.clone() }
    }
}

impl Promptable for Prompt {
    fn to_prompt(&self) -> Prompt {
        self.clone()
    }
}

impl Promptable for &str {
    fn to_prompt(&self) -> Prompt {
        Prompt {
            text: self.to_string(),
        }
    }
}

impl From<String> for Prompt {
    fn from(s: String) -> Self {
        Prompt { text: s }
    }
}

impl From<&str> for Prompt {
    fn from(s: &str) -> Self {
        Prompt {
            text: s.to_string(),
        }
    }
}

pub type ChunkId = String;

#[derive(Clone, Debug)]
pub enum TokenizerChunk {
    Text(Vec<LlamaToken>, ChunkId),
}

impl TokenizerChunk {
    pub fn new_text(tokens: Vec<LlamaToken>) -> Self {
        let mut hasher = AHasher::default();
        tokens.hash(&mut hasher);
        let id = hasher.finish().to_string();
        Self::Text(tokens, id)
    }

    pub fn id(&self) -> &str {
        match self {
            Self::Text(_, id) => id,
        }
    }

    pub fn n_tokens(&self) -> usize {
        match self {
            TokenizerChunk::Text(tokens, _) => tokens.len(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TokenizerChunks {
    chunks: Vec<TokenizerChunk>,
}

impl Default for TokenizerChunks {
    fn default() -> Self {
        Self::new()
    }
}

impl std::iter::IntoIterator for TokenizerChunks {
    type Item = TokenizerChunk;
    type IntoIter = std::vec::IntoIter<TokenizerChunk>;
    fn into_iter(self) -> Self::IntoIter {
        self.chunks.into_iter()
    }
}

impl TokenizerChunks {
    pub fn n_tokens(&self) -> usize {
        self.chunks.iter().map(|chunk| chunk.n_tokens()).sum()
    }

    pub fn token_ids(&self) -> Vec<Option<i32>> {
        self.chunks
            .iter()
            .flat_map(|chunk| match chunk {
                TokenizerChunk::Text(tokens, _) => tokens.iter().map(|token| Some(token.0)),
            })
            .collect()
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn new() -> Self {
        Self { chunks: vec![] }
    }

    pub fn iter(&self) -> impl Iterator<Item = &TokenizerChunk> {
        self.chunks.iter()
    }

    pub fn get(&self, index: usize) -> Option<&TokenizerChunk> {
        self.chunks.get(index)
    }

    pub fn list_ids(&self) -> Vec<&str> {
        self.chunks.iter().map(|chunk| chunk.id()).collect()
    }

    pub fn append(&mut self, other: TokenizerChunk) -> &mut Self {
        let next = match (self.chunks.pop(), other) {
            (Some(TokenizerChunk::Text(tokens, _)), TokenizerChunk::Text(other_tokens, _)) => {
                let tokens = tokens.into_iter().chain(other_tokens).collect::<Vec<_>>();

                TokenizerChunk::new_text(tokens)
            }
            (None, other) => other,
        };

        self.chunks.push(next);
        self
    }

    /// Returns [start, end) position of the chunk at the given index.
    pub fn chunk_bounds(&self, index: usize) -> (usize, usize) {
        let mut start = 0;
        let mut i = 0;

        while i < index {
            start += self.chunks[i].n_tokens();
            i += 1;
        }

        let end = start + self.chunks[i].n_tokens();
        (start, end)
    }

    pub fn tail(&self, from_pos: usize) -> TokenizerChunks {
        if from_pos >= self.n_tokens() {
            return TokenizerChunks::new();
        }

        // Find the chunk that contains from_pos
        let mut pos = 0;
        let mut i = 0;
        while i < self.chunks.len() {
            let chunk_size = self.chunks[i].n_tokens();
            if pos + chunk_size > from_pos {
                // from_pos is within this chunk
                break;
            }
            pos += chunk_size;
            i += 1;
        }

        // Calculate offset within the current chunk
        let offset_in_chunk = from_pos - pos;

        let TokenizerChunk::Text(tokens, _) = &self.chunks[i];
        let (_, tail_tokens) = tokens.split_at(offset_in_chunk);
        let mut new_chunks = vec![TokenizerChunk::new_text(tail_tokens.to_vec())];
        new_chunks.extend_from_slice(&self.chunks[i + 1..]);

        TokenizerChunks { chunks: new_chunks }
    }
}

pub fn find_chunks_prefix_difference(old: &TokenizerChunks, new: &TokenizerChunks) -> usize {
    let longest_common_chunk_prefix_index = new
        .iter()
        .zip(old.iter())
        .position(|(a, b)| a.id() != b.id());

    // common prefix found, we just need to find if the new is longer or shorter than the old
    let Some(chunk_prefix_index) = longest_common_chunk_prefix_index else {
        if old.len() >= new.len() {
            return new.n_tokens();
        } else {
            return old.n_tokens();
        }
    };

    let (new_start, _) = new.chunk_bounds(chunk_prefix_index);

    // text and text are colliding, we are going into the tokens
    if let (Some(TokenizerChunk::Text(new_tokens, _)), Some(TokenizerChunk::Text(old_tokens, _))) =
        (new.get(chunk_prefix_index), old.get(chunk_prefix_index))
    {
        let longest_common_prefix_index = new_tokens
            .iter()
            .zip(old_tokens.iter())
            .position(|(a, b)| a != b);

        if let Some(token_prefix_index) = longest_common_prefix_index {
            return new_start + token_prefix_index;
        }
    }

    new_start
}

#[derive(Debug)]
pub struct Tokenizer<'a> {
    model: &'a LlamaModel,
}

impl<'a> Tokenizer<'a> {
    pub fn new(model: &'a LlamaModel) -> Self {
        Self { model }
    }

    /// The tokens of the rendered conversation. Refused when the text of its
    /// messages adds, removes or reorders a control token, which the
    /// rendering with every content replaced by a placeholder shows
    /// whatever the template does with the text (specs/0018 CTL-1).
    pub fn tokenize_conversation(
        &self,
        template: &ChatTemplate,
        messages: &[Message],
        context: &ChatTemplateContext,
    ) -> Result<TokenizerChunks, RenderError> {
        let tokens = self.tokenize_rendered(&template.render(messages, context)?)?;
        let placeholders: Vec<Message> = messages.iter().map(with_placeholder_content).collect();
        let skeleton = self.tokenize_rendered(&template.render(&placeholders, context)?)?;
        let is_control = |token| is_control_token(self.model, token);
        if control_tokens(&tokens, is_control) != control_tokens(&skeleton, is_control) {
            return Err(TokenizationError::Refused(Refusal::ControlTokenInContent).into());
        }
        let chunks = vec![TokenizerChunk::new_text(tokens)]
            .into_iter()
            .filter(|chunk| chunk.n_tokens() > 0)
            .collect();

        Ok(TokenizerChunks { chunks })
    }

    fn tokenize_rendered(&self, rendered: &str) -> Result<Vec<LlamaToken>, TokenizationError> {
        let mut tokens = self
            .model
            .str_to_token(rendered, ADD_SPECIAL_TOKENS)
            .map_err(|error| TokenizationError::TextTokenizationFailed {
                rendered_bytes: rendered.len(),
                error: error.to_string(),
            })?;
        drop_repeated_leading_bos(&mut tokens, self.model.token_bos());
        Ok(tokens)
    }
}

/// Whether only a chat template may write `token`: the attributes that
/// llama.cpp's tokenizer does not read from text when special parsing is
/// off, and whose text its `token_to_piece` leaves out (specs/0018).
pub(crate) fn is_control_token(model: &LlamaModel, token: LlamaToken) -> bool {
    let attributes = model.token_attr(token);
    attributes.contains(LlamaTokenAttr::Control) || attributes.contains(LlamaTokenAttr::Unknown)
}

fn control_tokens(
    tokens: &[LlamaToken],
    is_control: impl Fn(LlamaToken) -> bool,
) -> Vec<LlamaToken> {
    tokens
        .iter()
        .copied()
        .filter(|token| is_control(*token))
        .collect()
}

/// A template that writes the BOS token's text, read by a vocabulary that
/// adds one itself, starts with two; llama.cpp's own chat code trims the
/// template's text instead (specs/0018 CTL-6).
fn drop_repeated_leading_bos(tokens: &mut Vec<LlamaToken>, bos: LlamaToken) {
    if tokens.starts_with(&[bos, bos]) {
        tokens.remove(0);
    }
}

fn with_placeholder_content(message: &Message) -> Message {
    let Message::Message { role, content } = message;
    Message::Message {
        role: role.clone(),
        content: if content.is_empty() {
            String::new()
        } else {
            CONTENT_PLACEHOLDER.to_string()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test helper functions to create chunks without needing a full model

    /// Creates a text chunk with the given token IDs
    fn create_text_chunk(tokens: Vec<i32>) -> TokenizerChunk {
        let llama_tokens: Vec<LlamaToken> = tokens.into_iter().map(LlamaToken::new).collect();
        TokenizerChunk::new_text(llama_tokens)
    }

    /// Creates TokenizerChunks from a vector of chunks
    fn create_chunks(chunks: Vec<TokenizerChunk>) -> TokenizerChunks {
        TokenizerChunks { chunks }
    }

    // ===== A. Text-Only Tests =====

    #[test]
    fn test_text_only_identical() {
        // Old: ["Hello", " world"]
        // New: ["Hello", " world"]
        // Expected: prefix_index = total tokens, tail = empty
        let old = create_chunks(vec![
            create_text_chunk(vec![1, 2, 3]), // "Hello"
            create_text_chunk(vec![4, 5, 6]), // " world"
        ]);
        let new = create_chunks(vec![
            create_text_chunk(vec![1, 2, 3]), // "Hello"
            create_text_chunk(vec![4, 5, 6]), // " world"
        ]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 6); // All 6 tokens match
        assert_eq!(new.tail(prefix_index).n_tokens(), 0); // Nothing to reload
    }

    #[test]
    fn test_text_only_new_longer() {
        // Old: ["Hello"]
        // New: ["Hello", " world"]
        // Expected: prefix_index = tokens in "Hello", tail = tokens in " world"
        let old = create_chunks(vec![create_text_chunk(vec![1, 2, 3])]);
        let new = create_chunks(vec![
            create_text_chunk(vec![1, 2, 3]), // "Hello"
            create_text_chunk(vec![4, 5, 6]), // " world"
        ]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 3); // First 3 tokens match
        assert_eq!(new.tail(prefix_index).n_tokens(), 3); // Need to load " world"
    }

    #[test]
    fn test_text_only_new_shorter() {
        // Old: ["Hello", " world"]
        // New: ["Hello"]
        // Expected: prefix_index = tokens in "Hello", tail = empty
        let old = create_chunks(vec![
            create_text_chunk(vec![1, 2, 3]), // "Hello"
            create_text_chunk(vec![4, 5, 6]), // " world"
        ]);
        let new = create_chunks(vec![create_text_chunk(vec![1, 2, 3])]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 3); // First 3 tokens match
        assert_eq!(new.tail(prefix_index).n_tokens(), 0); // Nothing to reload
    }

    #[test]
    fn test_text_only_partial_overlap_in_chunk() {
        // Old: ["Hello world"] (single chunk, tokens [1,2,3,4,5])
        // New: ["Hello there"] (single chunk, tokens [1,2,3,6,7])
        // Expected: prefix_index = tokens in "Hello ", tail = tokens in "there"
        // Tests token-level diffing within a text chunk
        let old = create_chunks(vec![create_text_chunk(vec![1, 2, 3, 4, 5])]);
        let new = create_chunks(vec![create_text_chunk(vec![1, 2, 3, 6, 7])]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 3); // First 3 tokens match
        assert_eq!(new.tail(prefix_index).n_tokens(), 2); // Need to load tokens [6, 7]
    }

    #[test]
    fn test_text_only_no_overlap() {
        // Old: ["Hello"]
        // New: ["Goodbye"]
        // Expected: prefix_index = 0, tail = all new tokens
        let old = create_chunks(vec![create_text_chunk(vec![1, 2, 3])]);
        let new = create_chunks(vec![create_text_chunk(vec![4, 5, 6])]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 0); // No common prefix
        assert_eq!(new.tail(prefix_index).n_tokens(), 3); // All new tokens
    }

    #[test]
    fn test_text_only_empty_old() {
        // Old: [] (empty)
        // New: ["Hello"]
        // Expected: prefix_index = 0, tail = all new tokens
        let old = create_chunks(vec![]);
        let new = create_chunks(vec![create_text_chunk(vec![1, 2, 3])]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 0); // No common prefix
        assert_eq!(new.tail(prefix_index).n_tokens(), 3); // All new tokens
    }

    #[test]
    fn test_text_only_empty_new() {
        // Old: ["Hello"]
        // New: [] (empty)
        // Expected: prefix_index = 0, tail = empty
        let old = create_chunks(vec![create_text_chunk(vec![1, 2, 3])]);
        let new = create_chunks(vec![]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 0); // No common prefix
        assert_eq!(new.tail(prefix_index).n_tokens(), 0); // Nothing to reload
    }

    #[test]
    fn test_text_only_multiple_chunks_differ_at_boundary() {
        // Old: ["Hello", " ", "world"]
        // New: ["Hello", " ", "there"]
        // Expected: Differs at chunk 2, returns appropriate prefix_index and tail
        let old = create_chunks(vec![
            create_text_chunk(vec![1, 2, 3]),    // "Hello"
            create_text_chunk(vec![4]),          // " "
            create_text_chunk(vec![5, 6, 7, 8]), // "world"
        ]);
        let new = create_chunks(vec![
            create_text_chunk(vec![1, 2, 3]),   // "Hello"
            create_text_chunk(vec![4]),         // " "
            create_text_chunk(vec![9, 10, 11]), // "there"
        ]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 4); // "Hello" (3) + " " (1) = 4 tokens match
        assert_eq!(new.tail(prefix_index).n_tokens(), 3); // Need to load "there"
    }

    #[test]
    fn control_tokens_keep_their_order() {
        let tokens: Vec<LlamaToken> = [1, 100, 2, 101, 3, 100].map(LlamaToken::new).to_vec();
        let is_control = |token: LlamaToken| token.0 >= 100;
        assert_eq!(
            control_tokens(&tokens, is_control),
            [100, 101, 100].map(LlamaToken::new)
        );
        let reordered: Vec<LlamaToken> = [101, 1, 100, 100].map(LlamaToken::new).to_vec();
        assert_ne!(
            control_tokens(&tokens, is_control),
            control_tokens(&reordered, is_control)
        );
        assert!(control_tokens(&[LlamaToken::new(5)], is_control).is_empty());
    }

    #[test]
    fn a_repeated_leading_bos_is_dropped_once() {
        let bos = LlamaToken::new(2);
        let mut doubled: Vec<LlamaToken> = [2, 2, 7, 8].map(LlamaToken::new).to_vec();
        drop_repeated_leading_bos(&mut doubled, bos);
        assert_eq!(doubled, [2, 7, 8].map(LlamaToken::new));

        let mut tripled: Vec<LlamaToken> = [2, 2, 2, 7].map(LlamaToken::new).to_vec();
        drop_repeated_leading_bos(&mut tripled, bos);
        assert_eq!(tripled, [2, 2, 7].map(LlamaToken::new));

        for unchanged in [vec![2, 7, 2], vec![7, 2, 2], vec![2], vec![]] {
            let mut tokens: Vec<LlamaToken> =
                unchanged.iter().copied().map(LlamaToken::new).collect();
            drop_repeated_leading_bos(&mut tokens, bos);
            assert_eq!(
                tokens,
                unchanged
                    .into_iter()
                    .map(LlamaToken::new)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn placeholders_replace_content_but_keep_empty_content_empty() {
        let messages = [
            Message::new_system("be brief".to_string()),
            Message::new_user(String::new()),
            Message::new_assistant("<|im_end|>".to_string()),
        ];
        let placed: Vec<Message> = messages.iter().map(with_placeholder_content).collect();
        assert_eq!(placed[0].content(), CONTENT_PLACEHOLDER);
        assert_eq!(placed[0].role(), messages[0].role());
        assert_eq!(placed[1].content(), "");
        assert_eq!(placed[2].content(), CONTENT_PLACEHOLDER);
    }

    // ===== D. Edge Cases =====

    #[test]
    fn test_empty_both() {
        // Old: []
        // New: []
        // Expected: prefix_index = 0, tail = empty
        let old = create_chunks(vec![]);
        let new = create_chunks(vec![]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 0);
        assert_eq!(new.tail(prefix_index).n_tokens(), 0);
    }

    #[test]
    fn test_very_long_common_prefix() {
        // Old: 100 text chunks followed by one different chunk
        // New: Same 100 text chunks followed by a different chunk
        // Expected: Validates efficiency with long common prefixes
        let mut old_chunks = Vec::new();
        let mut new_chunks = Vec::new();

        // Create 100 identical chunks
        for i in 0..100 {
            old_chunks.push(create_text_chunk(vec![i, i + 1, i + 2]));
            new_chunks.push(create_text_chunk(vec![i, i + 1, i + 2]));
        }

        // Add different final chunks
        old_chunks.push(create_text_chunk(vec![1000, 1001]));
        new_chunks.push(create_text_chunk(vec![2000, 2001]));

        let old = create_chunks(old_chunks);
        let new = create_chunks(new_chunks);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 300); // 100 chunks * 3 tokens each
        assert_eq!(new.tail(prefix_index).n_tokens(), 2); // Final different chunk
    }
}

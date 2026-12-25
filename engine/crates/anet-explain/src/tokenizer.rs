use core::fmt;
use std::fmt::Display;
use std::fmt::Formatter;

use ahash::AHasher;
use anet_lm::{
    model::{AddBos, LmModel},
    token::LmToken,
    token_type::LmTokenAttr,
};
use serde_json::Value;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use crate::chat::Message;
use crate::errors::{MediaKindName, Refusal, RenderError, TokenizationError};
use crate::own_tool_format::{tool_texts, with_placeholder_texts, OwnToolFormat, TemplateSettings};
use crate::template::{ChatTemplate, ChatTemplateContext};
use crate::tool_conversation::ToolConversation;
use anet_lm::mtmd::{MtmdBitmap, MtmdContext, MtmdInputChunk, MtmdInputChunkType, MtmdInputText};
use std::sync::Arc;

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
    Text(Vec<LmToken>, ChunkId),
    /// An image or an audio clip, encoded by the projector when the worker
    /// reads it (specs/0026, VIS-3). Its id is the medium's SHA-256, so an
    /// unchanged medium keeps its place in the context across turns.
    Media(Arc<MediaChunk>, ChunkId),
}

/// A projector chunk the worker evaluates as one unit. It is immutable once
/// made and read by the worker alone under the inference lock, which is why
/// it may cross into the worker's thread.
pub struct MediaChunk {
    chunk: MtmdInputChunk<'static>,
    n_positions: usize,
    /// The context cells the chunk fills: one per embedding, more than its positions under
    /// M-RoPE (specs/0144, LCF-12).
    n_cells: usize,
}

// SAFETY: the chunk is plain data the runtime wrote once; nothing mutates it
// after creation, and the only reader is the worker that holds the global
// inference lock while it evaluates it.
unsafe impl Send for MediaChunk {}
unsafe impl Sync for MediaChunk {}

impl MediaChunk {
    pub(crate) fn chunk(&self) -> &MtmdInputChunk<'static> {
        &self.chunk
    }

    pub(crate) fn n_positions(&self) -> usize {
        self.n_positions
    }
}

impl std::fmt::Debug for MediaChunk {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MediaChunk")
            .field("n_positions", &self.n_positions)
            .field("n_cells", &self.n_cells)
            .finish()
    }
}

/// A medium a message carries, decoded by `anet-media` into what the
/// projector takes (specs/0026, VIS-2): pixels or samples, and the SHA-256
/// of the bytes it came from, which names it in logs and chunk ids.
#[derive(Clone, Debug, PartialEq)]
pub struct MediaItem {
    pub kind: MediaKind,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MediaKind {
    Image {
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    },
    Audio {
        sample_rate: u32,
        samples: Vec<f32>,
    },
}

impl MediaKind {
    pub fn name(&self) -> MediaKindName {
        match self {
            Self::Image { .. } => MediaKindName::Image,
            Self::Audio { .. } => MediaKindName::Audio,
        }
    }
}

/// What the projector of a loaded model can take (specs/0026, VIS-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectorCapabilities {
    pub vision: bool,
    pub audio: bool,
    pub audio_sample_rate: Option<u32>,
}

impl TokenizerChunk {
    pub fn new_text(tokens: Vec<LmToken>) -> Self {
        let mut hasher = AHasher::default();
        tokens.hash(&mut hasher);
        let id = hasher.finish().to_string();
        Self::Text(tokens, id)
    }

    pub fn id(&self) -> &str {
        match self {
            Self::Text(_, id) | Self::Media(_, id) => id,
        }
    }

    /// The positions the chunk takes in the context: one per token for
    /// text, what the projector reports for a medium.
    pub fn n_tokens(&self) -> usize {
        match self {
            TokenizerChunk::Text(tokens, _) => tokens.len(),
            TokenizerChunk::Media(chunk, _) => chunk.n_positions,
        }
    }

    /// The context cells the chunk fills: one per token for text, one per embedding for a
    /// medium.
    pub fn n_cells(&self) -> usize {
        match self {
            TokenizerChunk::Text(tokens, _) => tokens.len(),
            TokenizerChunk::Media(chunk, _) => chunk.n_cells,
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

    pub fn n_cells(&self) -> usize {
        self.chunks.iter().map(|chunk| chunk.n_cells()).sum()
    }

    pub fn token_ids(&self) -> Vec<Option<i32>> {
        self.chunks
            .iter()
            .flat_map(|chunk| match chunk {
                TokenizerChunk::Text(tokens, _) => {
                    tokens.iter().map(|token| Some(token.0)).collect::<Vec<_>>()
                }
                TokenizerChunk::Media(media, _) => vec![None; media.n_positions],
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
            (Some(previous), other) => {
                self.chunks.push(previous);
                other
            }
            (None, other) => other,
        };

        self.chunks.push(next);
        self
    }

    /// `pos`, moved back to the start of the media chunk it falls inside,
    /// since a medium is evaluated whole (specs/0026, VIS-3).
    pub fn snap_to_chunk_start(&self, pos: usize) -> usize {
        let mut start = 0;
        for chunk in &self.chunks {
            let end = start + chunk.n_tokens();
            if pos > start && pos < end && matches!(chunk, TokenizerChunk::Media(..)) {
                return start;
            }
            if pos < end {
                return pos;
            }
            start = end;
        }
        pos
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

        let first = match &self.chunks[i] {
            TokenizerChunk::Text(tokens, _) => {
                let (_, tail_tokens) = tokens.split_at(offset_in_chunk);
                TokenizerChunk::new_text(tail_tokens.to_vec())
            }
            // A medium is evaluated whole; the caller snapped the position
            // to its start (`snap_to_chunk_start`).
            media @ TokenizerChunk::Media(..) => media.clone(),
        };
        let mut new_chunks = vec![first];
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
        // One list is a prefix of the other, as when a request repeats the
        // previous one or adds a turn to it: the shorter list is shared
        // whole (specs/0051, PFX-1).
        return new_start + new_tokens.len().min(old_tokens.len());
    }

    new_start
}

/// A conversation with tools as the model reads it.
pub(crate) struct ToolConversationTokens {
    pub(crate) prompt: TokenizerChunks,
    /// Its text without the opening of the answer, `None` where the text
    /// does not end with the opening the format names (specs/0176).
    pub(crate) without_opening: Option<String>,
}

#[derive(Debug)]
pub struct Tokenizer<'a> {
    model: &'a LmModel,
    projector: Option<(&'a MtmdContext, ProjectorCapabilities)>,
}

impl<'a> Tokenizer<'a> {
    pub fn new(model: &'a LmModel) -> Self {
        Self {
            model,
            projector: None,
        }
    }

    /// The projector that turns media into chunks (specs/0026).
    pub fn with_projector(
        mut self,
        projector: Option<(&'a MtmdContext, ProjectorCapabilities)>,
    ) -> Self {
        self.projector = projector;
        self
    }

    /// The marker the engine writes into a message's content for each
    /// medium, in order; a message may not spell it itself.
    pub fn media_marker() -> &'static str {
        anet_lm::mtmd::mtmd_default_marker()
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
        media: &[MediaItem],
    ) -> Result<TokenizerChunks, RenderError> {
        let rendered = template.render(messages, context)?;
        let placeholders: Vec<Message> = messages.iter().map(with_placeholder_content).collect();
        let skeleton = template.render(&placeholders, context)?;
        self.tokenize_beside_skeleton(&rendered, &skeleton, media)
    }

    /// As [`Self::tokenize_conversation`], for a conversation with tools in
    /// the model's own format (specs/0170, TCL-2). Refused as well when a
    /// text of a tool, a call or a result spells a control token or one of
    /// `marker_tokens` (TCL-7).
    pub(crate) fn tokenize_tool_conversation(
        &self,
        format: &OwnToolFormat,
        marker_tokens: &HashSet<LmToken>,
        conversation: &ToolConversation,
        messages: &[Value],
        settings: &TemplateSettings<'_>,
        media: &[MediaItem],
    ) -> Result<ToolConversationTokens, RenderError> {
        for text in tool_texts(&conversation.tools, messages) {
            for token in self.model.str_to_token(text, AddBos::Never)? {
                if is_control_token(self.model, token) {
                    return Err(TokenizationError::Refused(Refusal::ControlTokenInContent).into());
                }
                if marker_tokens.contains(&token) {
                    return Err(TokenizationError::Refused(Refusal::ToolMarkerInToolText).into());
                }
            }
        }
        let rendered = format.prompt(messages, &conversation.tools, settings)?;
        let placeholders = with_placeholder_texts(messages, CONTENT_PLACEHOLDER);
        let skeleton = format.prompt(&placeholders, &conversation.tools, settings)?;
        Ok(ToolConversationTokens {
            prompt: self.tokenize_beside_skeleton(&rendered.text, &skeleton.text, media)?,
            without_opening: rendered
                .text
                .strip_suffix(rendered.opening.as_str())
                .map(str::to_string),
        })
    }

    /// How many tokens `prompt` and the rendered `text` share from their
    /// start (specs/0176).
    pub(crate) fn shared_tokens(
        &self,
        prompt: &TokenizerChunks,
        text: &str,
    ) -> Result<u32, RenderError> {
        let shared = self
            .tokenize_rendered(text)?
            .iter()
            .zip(prompt.token_ids())
            .take_while(|(token, in_prompt)| Some(token.0) == *in_prompt)
            .count();
        Ok(shared as u32)
    }

    /// The tokens of `rendered`, whose control tokens must be those of
    /// `skeleton`, the same conversation without its texts.
    fn tokenize_beside_skeleton(
        &self,
        rendered: &str,
        skeleton: &str,
        media: &[MediaItem],
    ) -> Result<TokenizerChunks, RenderError> {
        let tokens = self.tokenize_rendered(rendered)?;
        let skeleton = self.tokenize_rendered(skeleton)?;
        let is_control = |token| is_control_token(self.model, token);
        if control_tokens(&tokens, is_control) != control_tokens(&skeleton, is_control) {
            return Err(TokenizationError::Refused(Refusal::ControlTokenInContent).into());
        }
        if media.is_empty() {
            if rendered.contains(Self::media_marker()) {
                return Err(TokenizationError::Refused(Refusal::MediaMarkerInContent).into());
            }
            let chunks = vec![TokenizerChunk::new_text(tokens)]
                .into_iter()
                .filter(|chunk| chunk.n_tokens() > 0)
                .collect();
            return Ok(TokenizerChunks { chunks });
        }
        Ok(self.tokenize_with_media(rendered, media)?)
    }

    /// The render with its media, through the projector: text chunks as
    /// The runtime tokenizes them and one media chunk per marker, whose id is
    /// the medium's digest (specs/0026, VIS-3).
    fn tokenize_with_media(
        &self,
        rendered: &str,
        media: &[MediaItem],
    ) -> Result<TokenizerChunks, TokenizationError> {
        let (projector, capabilities) = self
            .projector
            .ok_or(TokenizationError::Refused(Refusal::MediaNotSupported))?;
        let markers = rendered.matches(Self::media_marker()).count();
        if markers != media.len() {
            return Err(TokenizationError::MediaMarkerMismatch {
                markers,
                media: media.len(),
            });
        }
        let mut bitmaps = Vec::with_capacity(media.len());
        for item in media {
            let mut bitmap = match &item.kind {
                MediaKind::Image { width, height, rgb } => {
                    if !capabilities.vision {
                        return Err(TokenizationError::Refused(Refusal::MediaKindNotSupported {
                            kind: MediaKindName::Image,
                        }));
                    }
                    MtmdBitmap::from_image_data(*width, *height, rgb)?
                }
                MediaKind::Audio {
                    sample_rate,
                    samples,
                } => {
                    if !capabilities.audio {
                        return Err(TokenizationError::Refused(Refusal::MediaKindNotSupported {
                            kind: MediaKindName::Audio,
                        }));
                    }
                    let samples = at_projector_rate(samples, *sample_rate, capabilities)?;
                    MtmdBitmap::from_audio_data(&samples)?
                }
            };
            // The projector names every chunk it makes from this bitmap
            // by the bitmap's id, so a medium the projector splits into
            // several chunks (an image and its tiles) keeps one name.
            bitmap
                .set_id(&item.sha256)
                .map_err(|_| TokenizationError::MediaIdNotText)?;
            bitmaps.push(bitmap);
        }
        let bitmap_refs: Vec<&MtmdBitmap> = bitmaps.iter().collect();
        let input = MtmdInputText {
            text: rendered.to_string(),
            add_special: true,
            parse_special: true,
        };
        let projected = projector.tokenize(input, &bitmap_refs)?;
        let mut chunks = TokenizerChunks::new();
        let mut chunks_per_medium: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let mut first_text = true;
        for index in 0..projected.len() {
            let Some(chunk) = projected.get(index) else {
                break;
            };
            match chunk.chunk_type() {
                MtmdInputChunkType::Text => {
                    let mut tokens = chunk
                        .text_tokens()
                        .map(<[LmToken]>::to_vec)
                        .unwrap_or_default();
                    if first_text {
                        drop_repeated_leading_bos(&mut tokens, self.model.token_bos());
                        first_text = false;
                    }
                    if !tokens.is_empty() {
                        chunks.append(TokenizerChunk::new_text(tokens));
                    }
                }
                MtmdInputChunkType::Image | MtmdInputChunkType::Audio => {
                    let owned = chunk.copy()?;
                    let n_positions = usize::try_from(chunk.n_positions())
                        .map_err(|_| TokenizationError::MediaChunkWithoutPositions)?;
                    let n_cells = chunk.n_tokens();
                    let medium = chunk
                        .id()
                        .filter(|id| media.iter().any(|item| &item.sha256 == id))
                        .ok_or(TokenizationError::MediaChunkWithoutMedium)?;
                    let ordinal = chunks_per_medium.entry(medium.clone()).or_insert(0);
                    let id = format!("{medium}#{ordinal}");
                    *ordinal += 1;
                    chunks.append(TokenizerChunk::Media(
                        Arc::new(MediaChunk {
                            chunk: owned,
                            n_positions,
                            n_cells,
                        }),
                        id,
                    ));
                }
            }
        }
        Ok(chunks)
    }

    fn tokenize_rendered(&self, rendered: &str) -> Result<Vec<LmToken>, TokenizationError> {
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
/// The runtime's tokenizer does not read from text when special parsing is
/// off, and whose text its `token_to_piece` leaves out (specs/0018).
pub(crate) fn is_control_token(model: &LmModel, token: LmToken) -> bool {
    let attributes = model.token_attr(token);
    attributes.contains(LmTokenAttr::Control) || attributes.contains(LmTokenAttr::Unknown)
}

fn control_tokens(tokens: &[LmToken], is_control: impl Fn(LmToken) -> bool) -> Vec<LmToken> {
    tokens
        .iter()
        .copied()
        .filter(|token| is_control(*token))
        .collect()
}

/// A template that writes the BOS token's text, read by a vocabulary that
/// adds one itself, starts with two; the runtime's own chat code trims the
/// template's text instead (specs/0018 CTL-6).
fn drop_repeated_leading_bos(tokens: &mut Vec<LmToken>, bos: LmToken) {
    if tokens.starts_with(&[bos, bos]) {
        tokens.remove(0);
    }
}

fn with_placeholder_content(message: &Message) -> Message {
    let placeholder = |text: &str| {
        if text.is_empty() {
            String::new()
        } else {
            CONTENT_PLACEHOLDER.to_string()
        }
    };
    let Message::Message {
        role,
        content,
        reasoning,
    } = message;
    Message::Message {
        role: role.clone(),
        content: placeholder(content),
        // Reasoning is message text as well, so a control token it spells
        // is caught the same way (specs/0018 CTL-1, specs/0139 RSN-7).
        reasoning: reasoning.as_deref().map(placeholder),
    }
}

/// The clip at the rate the projector takes (specs/0104, CFU-4): the
/// projector's rate is known only where the model is loaded, so a clip at
/// another rate is resampled here rather than refused by the service.
fn at_projector_rate<'samples>(
    samples: &'samples [f32],
    sample_rate: u32,
    capabilities: ProjectorCapabilities,
) -> Result<std::borrow::Cow<'samples, [f32]>, TokenizationError> {
    match capabilities.audio_sample_rate {
        Some(required) if required != sample_rate => {
            let resampled = anet_media::resample_mono(samples, sample_rate, required).map_err(
                |error| {
                    tracing::warn!(%error, found = sample_rate, required, "an audio clip could not be resampled");
                    TokenizationError::Refused(Refusal::AudioSampleRate {
                        found: sample_rate,
                        required,
                    })
                },
            )?;
            Ok(std::borrow::Cow::Owned(resampled))
        }
        _ => Ok(std::borrow::Cow::Borrowed(samples)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audio_projector(rate: Option<u32>) -> ProjectorCapabilities {
        ProjectorCapabilities {
            vision: false,
            audio: true,
            audio_sample_rate: rate,
        }
    }

    #[test]
    fn a_clip_at_another_rate_is_resampled_to_the_projectors() {
        let one_second_at_44100: Vec<f32> = (0..44_100)
            .map(|frame| (frame as f32 * 440.0 * std::f32::consts::TAU / 44_100.0).sin())
            .collect();
        let resampled =
            at_projector_rate(&one_second_at_44100, 44_100, audio_projector(Some(16_000)))
                .expect("the clip was not resampled");
        assert!(matches!(resampled, std::borrow::Cow::Owned(_)));
        assert!(
            (15_990..=16_010).contains(&resampled.len()),
            "one second at 16 kHz has about 16000 frames, not {}",
            resampled.len()
        );
    }

    #[test]
    fn a_clip_at_the_projectors_rate_or_without_one_is_passed_through() {
        let clip = vec![0.25_f32; 1600];
        let same = at_projector_rate(&clip, 16_000, audio_projector(Some(16_000))).unwrap();
        assert!(matches!(same, std::borrow::Cow::Borrowed(_)));
        let unnamed = at_projector_rate(&clip, 22_050, audio_projector(None)).unwrap();
        assert!(matches!(unnamed, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn a_clip_that_cannot_be_resampled_is_refused_with_both_rates() {
        let clip = vec![0.25_f32; 16];
        let refusal = at_projector_rate(&clip, 0, audio_projector(Some(16_000)))
            .expect_err("a rate of zero was resampled");
        assert!(matches!(
            refusal,
            TokenizationError::Refused(Refusal::AudioSampleRate {
                found: 0,
                required: 16_000
            })
        ));
    }

    // Test helper functions to create chunks without needing a full model

    /// Creates a text chunk with the given token IDs
    fn create_text_chunk(tokens: Vec<i32>) -> TokenizerChunk {
        let lm_tokens: Vec<LmToken> = tokens.into_iter().map(LmToken::new).collect();
        TokenizerChunk::new_text(lm_tokens)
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
    fn a_chunk_that_extends_the_old_one_shares_the_old_tokens() {
        // A conversation that grew by a turn: one text chunk each, the old
        // tokens a prefix of the new (specs/0051, PFX-1).
        let old = create_chunks(vec![create_text_chunk(vec![1, 2, 3, 4])]);
        let new = create_chunks(vec![create_text_chunk(vec![1, 2, 3, 4, 5, 6])]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 4);
        assert_eq!(new.tail(prefix_index).n_tokens(), 2);
    }

    #[test]
    fn a_chunk_that_is_a_prefix_of_the_old_one_is_shared_whole() {
        // A repeated request: the new prompt ends where the old answer began.
        let old = create_chunks(vec![create_text_chunk(vec![1, 2, 3, 4, 5, 6])]);
        let new = create_chunks(vec![create_text_chunk(vec![1, 2, 3])]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 3);
        assert_eq!(new.tail(prefix_index).n_tokens(), 0);
    }

    #[test]
    fn a_difference_inside_the_old_answer_stops_the_shared_part_there() {
        // The answer the context holds differs from the new render's copy
        // of it at its third token (specs/0051, PFX-5).
        let old = create_chunks(vec![create_text_chunk(vec![1, 2, 3, 10, 11, 12])]);
        let new = create_chunks(vec![create_text_chunk(vec![1, 2, 3, 10, 11, 99, 7, 8])]);

        let prefix_index = find_chunks_prefix_difference(&old, &new);

        assert_eq!(prefix_index, 5);
        assert_eq!(new.tail(prefix_index).n_tokens(), 3);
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
        let tokens: Vec<LmToken> = [1, 100, 2, 101, 3, 100].map(LmToken::new).to_vec();
        let is_control = |token: LmToken| token.0 >= 100;
        assert_eq!(
            control_tokens(&tokens, is_control),
            [100, 101, 100].map(LmToken::new)
        );
        let reordered: Vec<LmToken> = [101, 1, 100, 100].map(LmToken::new).to_vec();
        assert_ne!(
            control_tokens(&tokens, is_control),
            control_tokens(&reordered, is_control)
        );
        assert!(control_tokens(&[LmToken::new(5)], is_control).is_empty());
    }

    #[test]
    fn a_repeated_leading_bos_is_dropped_once() {
        let bos = LmToken::new(2);
        let mut doubled: Vec<LmToken> = [2, 2, 7, 8].map(LmToken::new).to_vec();
        drop_repeated_leading_bos(&mut doubled, bos);
        assert_eq!(doubled, [2, 7, 8].map(LmToken::new));

        let mut tripled: Vec<LmToken> = [2, 2, 2, 7].map(LmToken::new).to_vec();
        drop_repeated_leading_bos(&mut tripled, bos);
        assert_eq!(tripled, [2, 2, 7].map(LmToken::new));

        for unchanged in [vec![2, 7, 2], vec![7, 2, 2], vec![2], vec![]] {
            let mut tokens: Vec<LmToken> = unchanged.iter().copied().map(LmToken::new).collect();
            drop_repeated_leading_bos(&mut tokens, bos);
            assert_eq!(
                tokens,
                unchanged.into_iter().map(LmToken::new).collect::<Vec<_>>()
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

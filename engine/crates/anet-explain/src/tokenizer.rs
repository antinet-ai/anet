//! A rendered conversation as tokens, its media through the projector
//! (specs/0018, specs/0026).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use anet_lm::model::{AddBos, LmModel};
use anet_lm::mtmd::{MtmdBitmap, MtmdContext, MtmdInputChunkType, MtmdInputText};
use anet_lm::token::LmToken;
use anet_lm::token_type::LmTokenAttr;
use serde_json::Value;

use crate::chat::Message;
use crate::errors::{MediaKindName, Refusal, RenderError, TokenizationError};
use crate::own_tool_format::{tool_texts, with_placeholder_texts, OwnToolFormat};
use crate::prompt_tokens::PromptTokens;
use crate::template::{ChatTemplate, TemplateSettings};
use crate::tool_conversation::ToolConversation;

const ADD_SPECIAL_TOKENS: AddBos = AddBos::Always;

/// Stands for each message's content in the second rendering of specs/0018
/// CTL-1: a private-use character, which no vocabulary read so far uses in a
/// control token. One that did would make every conversation differ and be
/// refused, which fails closed.
const CONTENT_PLACEHOLDER: &str = "\u{E000}";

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

/// A conversation with tools as the model reads it.
pub(crate) struct ToolConversationTokens {
    pub(crate) prompt: PromptTokens,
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
        settings: &TemplateSettings<'_>,
        media: &[MediaItem],
    ) -> Result<PromptTokens, RenderError> {
        let rendered = template.render(messages, settings)?;
        let placeholders: Vec<Message> = messages.iter().map(with_placeholder_content).collect();
        let skeleton = template.render(&placeholders, settings)?;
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
        prompt: &PromptTokens,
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
    ) -> Result<PromptTokens, RenderError> {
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
            return Ok(PromptTokens::of_text(&tokens));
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
    ) -> Result<PromptTokens, TokenizationError> {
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
        let mut prompt = PromptTokens::default();
        let mut chunks_per_medium: HashMap<String, usize> = HashMap::new();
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
                    prompt.push_text(&tokens);
                }
                MtmdInputChunkType::Image | MtmdInputChunkType::Audio => {
                    let owned = chunk.copy()?;
                    let n_positions = u32::try_from(chunk.n_positions())
                        .map_err(|_| TokenizationError::MediaChunkWithoutPositions)?;
                    let n_cells = chunk.n_tokens();
                    let medium = chunk
                        .id()
                        .filter(|id| media.iter().any(|item| &item.sha256 == id))
                        .ok_or(TokenizationError::MediaChunkWithoutMedium)?;
                    let ordinal = chunks_per_medium.entry(medium.clone()).or_insert(0);
                    let name = format!("{medium}#{ordinal}");
                    *ordinal += 1;
                    prompt.push_medium(name, owned, n_positions, n_cells)?;
                }
            }
        }
        Ok(prompt)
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

/// Reasoning is message text as well, so a control token it spells is
/// caught the same way (specs/0018 CTL-1, specs/0139 RSN-7).
fn with_placeholder_content(message: &Message) -> Message {
    message.with_texts(|text| {
        if text.is_empty() {
            String::new()
        } else {
            CONTENT_PLACEHOLDER.to_string()
        }
    })
}

/// The clip at the rate the projector takes (specs/0104, CFU-4): the
/// projector's rate is known only where the model is loaded, so a clip at
/// another rate is resampled here rather than refused by the service.
fn at_projector_rate<'samples>(
    samples: &'samples [f32],
    sample_rate: u32,
    capabilities: ProjectorCapabilities,
) -> Result<Cow<'samples, [f32]>, TokenizationError> {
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
            Ok(Cow::Owned(resampled))
        }
        _ => Ok(Cow::Borrowed(samples)),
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
        assert!(matches!(resampled, Cow::Owned(_)));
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
        assert!(matches!(same, Cow::Borrowed(_)));
        let unnamed = at_projector_rate(&clip, 22_050, audio_projector(None)).unwrap();
        assert!(matches!(unnamed, Cow::Borrowed(_)));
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
}

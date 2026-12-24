//! A prompt that no chat template writes, turned into tokens (specs/0172,
//! FIM-13 to FIM-17): one that its sender wrote whole, or the text on both
//! sides of a cursor.

use std::collections::HashSet;

use anet_lm::model::LmModel;
use anet_lm::token::LmToken;
use serde::{Deserialize, Serialize};

use crate::errors::{Refusal, TokenizationError};
use crate::infill::{every_mark, InfillFormat, Mark};
use crate::tokenizer::is_control_token;

/// What a vocabulary writes for a space, and what it puts before the first
/// word of a text by itself.
const SPACE_IN_VOCABULARY: &str = "\u{2581}";

/// A character no vocabulary joins with what follows it.
const LONE_CHARACTER: &str = "\u{263A}";

/// The text a completion goes on from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TextPrompt {
    /// As its sender wrote it, marks included.
    Raw { text: String },
    /// The text on both sides of the cursor.
    Around {
        before: String,
        after: String,
        format: InfillFormat,
    },
}

struct HeldMark {
    token: LmToken,
    texts: Vec<&'static str>,
}

/// The marks of the format table that one model's vocabulary holds.
pub(crate) struct VocabularyMarks {
    held: Vec<HeldMark>,
    tokens: HashSet<LmToken>,
    /// The tokens of [`LONE_CHARACTER`], where the vocabulary puts a space
    /// before a text by itself.
    lone_character: Option<Vec<LmToken>>,
}

enum Piece<'text> {
    Text(&'text str),
    Mark(LmToken),
}

impl VocabularyMarks {
    pub(crate) fn of(model: &LmModel) -> Result<Self, TokenizationError> {
        let marks = every_mark();
        let held: Vec<HeldMark> = (0..model.n_vocab())
            .map(LmToken::new)
            .filter_map(|token| {
                let text = model.token_text(token)?;
                let texts: Vec<&'static str> = marks
                    .iter()
                    .filter(|mark| mark.text == text)
                    .flat_map(|mark| [Some(mark.text), mark.editors_text])
                    .flatten()
                    .collect();
                (!texts.is_empty()).then_some(HeldMark { token, texts })
            })
            .collect();
        let lone_character = model.tokenize(LONE_CHARACTER, false, false)?;
        let puts_a_space_first = lone_character
            .first()
            .and_then(|token| model.token_text(*token))
            .is_some_and(|text| text.starts_with(SPACE_IN_VOCABULARY));
        Ok(Self {
            tokens: held.iter().map(|mark| mark.token).collect(),
            held,
            lone_character: puts_a_space_first.then_some(lone_character),
        })
    }

    /// Every mark, all of which end a completion (FIM-17).
    pub(crate) fn tokens(&self) -> &HashSet<LmToken> {
        &self.tokens
    }

    fn token_of(&self, mark: Mark) -> Result<LmToken, TokenizationError> {
        self.held
            .iter()
            .find(|held| held.texts.contains(&mark.text))
            .map(|held| held.token)
            .ok_or(TokenizationError::MarkMissing { mark: mark.text })
    }

    /// `text` cut at its marks, read once from its start. Of two marks that
    /// start together the longer one counts.
    fn pieces<'text>(&self, text: &'text str) -> Vec<Piece<'text>> {
        let mut places: Vec<(usize, usize, LmToken)> = self
            .held
            .iter()
            .flat_map(|held| held.texts.iter().map(|spelled| (held.token, *spelled)))
            .flat_map(|(token, spelled)| {
                text.match_indices(spelled)
                    .map(move |(start, _)| (start, start + spelled.len(), token))
            })
            .collect();
        places.sort_unstable_by_key(|(start, end, _)| (*start, std::cmp::Reverse(*end)));
        let mut pieces = Vec::new();
        let mut read_to = 0;
        for (start, end, token) in places {
            if start < read_to {
                continue;
            }
            pieces.push(Piece::Text(&text[read_to..start]));
            pieces.push(Piece::Mark(token));
            read_to = end;
        }
        pieces.push(Piece::Text(&text[read_to..]));
        pieces
    }
}

/// Reads text prompts for one model.
pub(crate) struct TextPromptReader<'a> {
    pub(crate) model: &'a LmModel,
    pub(crate) marks: &'a VocabularyMarks,
}

impl TextPromptReader<'_> {
    pub(crate) fn tokens(&self, prompt: &TextPrompt) -> Result<Vec<LmToken>, TokenizationError> {
        let mut tokens = Vec::new();
        if self.model.adds_bos() {
            tokens.push(self.model.token_bos());
        }
        match prompt {
            TextPrompt::Raw { text } => self.push_raw(text, &mut tokens)?,
            TextPrompt::Around {
                before,
                after,
                format,
            } => {
                tokens.push(self.marks.token_of(format.prefix())?);
                tokens.extend(self.plain_after_a_mark(before)?);
                tokens.push(self.marks.token_of(format.suffix())?);
                tokens.extend(self.plain_after_a_mark(after)?);
                if let Some(middle) = format.middle() {
                    tokens.push(self.marks.token_of(middle)?);
                }
            }
        }
        Ok(tokens)
    }

    fn push_raw(&self, text: &str, tokens: &mut Vec<LmToken>) -> Result<(), TokenizationError> {
        let pieces = self.marks.pieces(text);
        let holds_a_mark = pieces.len() > 1;
        if !holds_a_mark && self.spells_a_control_token(text)? {
            return Err(TokenizationError::Refused(Refusal::ControlTokenInContent));
        }
        for (index, piece) in pieces.into_iter().enumerate() {
            match piece {
                Piece::Mark(token) => tokens.push(token),
                Piece::Text(text) if index == 0 => tokens.extend(self.plain(text, false)?),
                Piece::Text(text) => tokens.extend(self.plain_after_a_mark(text)?),
            }
        }
        Ok(())
    }

    fn spells_a_control_token(&self, text: &str) -> Result<bool, TokenizationError> {
        Ok(self
            .model
            .tokenize(text, false, true)?
            .into_iter()
            .any(|token| is_control_token(self.model, token)))
    }

    fn plain_after_a_mark(&self, text: &str) -> Result<Vec<LmToken>, TokenizationError> {
        self.plain(text, true)
    }

    /// The tokens of `text`, none of them a control token or a mark. A
    /// vocabulary can make one out of plain text all the same: marks its
    /// file calls ordinary, and marks that its merges spell. Such a text is
    /// cut inside the mark and read in parts.
    fn plain(&self, text: &str, follows_a_mark: bool) -> Result<Vec<LmToken>, TokenizationError> {
        let mut cut_inside: Vec<String> = Vec::new();
        loop {
            let mut tokens = Vec::new();
            for (index, part) in parts_cut_inside(text, &cut_inside).into_iter().enumerate() {
                let continues = follows_a_mark || index > 0;
                tokens.extend(self.text_tokens(part, continues)?);
            }
            let Some(unwanted) = tokens.iter().copied().find(|token| {
                self.marks.tokens.contains(token) || is_control_token(self.model, *token)
            }) else {
                return Ok(tokens);
            };
            let spelled = self
                .model
                .token_text(unwanted)
                .map(|text| text.replace(SPACE_IN_VOCABULARY, " "))
                .filter(|spelled| !cut_inside.contains(spelled));
            let Some(spelled) = spelled else {
                return Err(TokenizationError::Refused(Refusal::ControlTokenInContent));
            };
            cut_inside.extend(self.model.token_text(unwanted).map(str::to_string));
            // The vocabulary's own space before a text is not in the text.
            let without_space = spelled.trim_start_matches(' ');
            if !without_space.is_empty() && without_space != spelled {
                cut_inside.push(without_space.to_string());
            }
            if !cut_inside.contains(&spelled) {
                cut_inside.push(spelled);
            }
        }
    }

    /// The tokens of `text`, without the space a vocabulary would put before
    /// it where it `continues` the prompt: the text next to a cursor starts
    /// exactly where the person's text does.
    fn text_tokens(&self, text: &str, continues: bool) -> Result<Vec<LmToken>, TokenizationError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let Some(lone_character) = self.marks.lone_character.as_deref().filter(|_| continues)
        else {
            return Ok(self.model.tokenize(text, false, false)?);
        };
        let mut tokens = self
            .model
            .tokenize(&format!("{LONE_CHARACTER}{text}"), false, false)?;
        if !tokens.starts_with(lone_character) {
            return Err(TokenizationError::JoinedLoneCharacter);
        }
        Ok(tokens.split_off(lone_character.len()))
    }
}

/// `text` cut after the first character of every place that spells one of
/// `spelled`.
fn parts_cut_inside<'text>(text: &'text str, spelled: &[String]) -> Vec<&'text str> {
    let mut cuts: Vec<usize> = spelled
        .iter()
        .flat_map(|spelled| {
            let first_character = spelled.chars().next().map_or(0, char::len_utf8);
            text.match_indices(spelled.as_str())
                .map(move |(start, _)| start + first_character)
        })
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut parts = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0;
    for cut in cuts {
        parts.push(&text[start..cut]);
        start = cut;
    }
    parts.push(&text[start..]);
    parts
}

#[cfg(test)]
#[path = "text_prompt_tests.rs"]
mod tests;

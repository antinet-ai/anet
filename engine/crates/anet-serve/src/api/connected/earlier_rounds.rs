//! What an answer's rounds gave before the one being written, so that a route delivers all of
//! them as one answer (specs/0170, CNX-2).

use crate::errors::ServeError;
use anet_explain::chat::AnswerPiece;
use anet_explain::errors::Refusal;

/// What the rounds before the one being written gave.
#[derive(Default)]
pub struct EarlierRounds {
    pub completion_tokens: u32,
    pub reasoning_tokens: u32,
    reasoning: String,
    /// Whether answer text was delivered in an earlier round, and in this
    /// one.
    gave_text: bool,
    this_gave_text: bool,
    this_gave_reasoning: bool,
    /// The answer text of the round being written.
    text: String,
    pub failure: Option<RoundFailure>,
}

/// Set between the texts of two rounds, which the model wrote apart.
const BETWEEN_ROUNDS: &str = "\n\n";

/// Why the next round could not start. Kept as what it is, since `failure`
/// may be asked more than once.
pub enum RoundFailure {
    Refused(Refusal),
    QueueFull(String),
    Other(String),
}

impl RoundFailure {
    pub fn of(error: ServeError) -> Self {
        match error {
            ServeError::Refused(refusal) => Self::Refused(refusal),
            ServeError::QueueFull(model) => Self::QueueFull(model),
            ServeError::Engine(text) => Self::Other(text),
            other => Self::Other(other.to_string()),
        }
    }

    pub fn error(&self) -> ServeError {
        match self {
            Self::Refused(refusal) => ServeError::Refused(*refusal),
            Self::QueueFull(model) => ServeError::QueueFull(model.clone()),
            Self::Other(text) => ServeError::Engine(text.clone()),
        }
    }
}

impl EarlierRounds {
    /// A piece of the round being written as the answer carries it: its
    /// first text and its first reasoning stand apart from an earlier
    /// round's.
    pub fn piece_after_them(&mut self, piece: AnswerPiece) -> AnswerPiece {
        match piece {
            AnswerPiece::Answer(text) => AnswerPiece::Answer(self.text_after_them(text)),
            AnswerPiece::HeldAnswer(text) => AnswerPiece::HeldAnswer(self.text_after_them(text)),
            AnswerPiece::Reasoning(text) | AnswerPiece::HeldReasoning(text) => {
                let is_first = !std::mem::replace(&mut self.this_gave_reasoning, true);
                AnswerPiece::Reasoning(if is_first && !self.reasoning.is_empty() {
                    format!("{BETWEEN_ROUNDS}{text}")
                } else {
                    text
                })
            }
            call @ AnswerPiece::ToolCall(_) => call,
        }
    }

    fn text_after_them(&mut self, text: String) -> String {
        self.text.push_str(&text);
        let is_first = !std::mem::replace(&mut self.this_gave_text, true);
        if is_first && self.gave_text {
            format!("{BETWEEN_ROUNDS}{text}")
        } else {
            text
        }
    }

    /// Lines of the engine's own, apart from what the model wrote.
    pub fn lines_below_them(&self, lines: &str) -> String {
        if self.have_text() {
            format!("{BETWEEN_ROUNDS}{lines}")
        } else {
            lines.to_string()
        }
    }

    pub fn reasoning_with(&self, of_this_round: &str) -> String {
        if self.reasoning.is_empty() || of_this_round.is_empty() {
            return format!("{}{of_this_round}", self.reasoning);
        }
        format!("{}{BETWEEN_ROUNDS}{of_this_round}", self.reasoning)
    }

    /// Whether the answer has any text so far.
    pub fn have_text(&self) -> bool {
        self.gave_text || self.this_gave_text
    }

    /// Takes the text of the round that ended.
    pub fn take_text(&mut self) -> String {
        std::mem::take(&mut self.text)
    }

    pub fn close_round(&mut self, reasoning: &str, reasoning_tokens: u32, completion_tokens: u32) {
        self.reasoning = self.reasoning_with(reasoning);
        self.reasoning_tokens += reasoning_tokens;
        self.completion_tokens = completion_tokens;
        self.gave_text |= self.this_gave_text;
        self.this_gave_text = false;
        self.this_gave_reasoning = false;
    }
}

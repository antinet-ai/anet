//! Calls a model starts before it closed its thinking (specs/0190, THK-7 to
//! THK-9 and THK-26). The runtime's library says of some formats that the
//! start of a call ends the thinking there; whether its reader then finds the
//! call is tried once, when the model loads.

use std::collections::VecDeque;
use std::rc::Rc;

use anet_lm::model::{AddBos, LmModel};
use anet_lm::token::LmToken;

use crate::errors::ToolCallError;
use crate::mark::tokens_as_written;

/// Room for the text of any token.
const TOKEN_BYTES: usize = 256;

/// What the start of a call means inside a thinking block.
#[derive(Debug, Clone)]
pub(crate) enum CallsInThinking {
    /// It is thinking like the rest, since the format's reader finds no call
    /// there.
    AreThoughts,
    /// The answer may hold no call, so the grammar's rule against them holds
    /// inside the block as well.
    AreBarred,
    /// It ends the block, and what follows is a call.
    EndIt(Rc<CallWords>),
}

/// One way a call starts.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CallWord {
    text: Vec<u8>,
    /// The token that is all of it, where there is one. The same text spelled
    /// in ordinary tokens is then no call.
    token: Option<LmToken>,
}

/// The ways a call starts in a model's format.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct CallWords {
    starts: Vec<CallWord>,
}

impl CallWords {
    /// `None` where the format has no word that starts a call.
    pub(crate) fn of(model: &LmModel, words: &[String]) -> Result<Option<Self>, ToolCallError> {
        let mut starts = Vec::new();
        for word in words.iter().map(|word| word.trim()) {
            if word.is_empty() {
                continue;
            }
            let tokens = model
                .str_to_token(word, AddBos::Never)
                .map_err(|_| ToolCallError::Tokens)?;
            starts.push(CallWord {
                text: word.as_bytes().to_vec(),
                token: match tokens.as_slice() {
                    [token] => Some(*token),
                    _ => None,
                },
            });
        }
        Ok((!starts.is_empty()).then_some(Self { starts }))
    }

    #[cfg(test)]
    pub(crate) fn of_one_token(token: LmToken) -> Self {
        Self {
            starts: vec![CallWord {
                text: Vec::new(),
                token: Some(token),
            }],
        }
    }

    /// The starts that take several tokens, whose first ones are read before
    /// it is certain what they are.
    pub(crate) fn of_several_tokens(&self) -> Vec<String> {
        self.starts
            .iter()
            .filter(|start| start.token.is_none())
            .map(|start| String::from_utf8_lossy(&start.text).into_owned())
            .collect()
    }

    /// The first tokens of `bridge` that every start of a call has as well.
    pub(crate) fn common_beginning(
        &self,
        model: &LmModel,
        mut bridge: Vec<LmToken>,
    ) -> Result<Vec<LmToken>, ToolCallError> {
        for start in &self.starts {
            let word = String::from_utf8_lossy(&start.text);
            let shared = tokens_as_written(model, &word)?
                .iter()
                .zip(&bridge)
                .take_while(|(left, right)| left == right)
                .count();
            bridge.truncate(shared);
        }
        Ok(bridge)
    }

    fn longest(&self) -> usize {
        self.starts
            .iter()
            .map(|start| start.text.len())
            .max()
            .unwrap_or_default()
    }
}

/// Follows the tokens of a thinking block up to the start of a call.
#[derive(Debug, Clone)]
pub(crate) struct CallStartWatch {
    starts: Rc<CallWords>,
    /// The last tokens with their texts, as many as a start can take.
    recent: VecDeque<(LmToken, Vec<u8>)>,
    recent_bytes: usize,
}

impl CallStartWatch {
    pub(crate) fn new(starts: Rc<CallWords>) -> Self {
        Self {
            starts,
            recent: VecDeque::new(),
            recent_bytes: 0,
        }
    }

    /// Starts anew, where what was written before leads to no call.
    pub(crate) fn forget(&mut self) {
        self.recent.clear();
        self.recent_bytes = 0;
    }

    /// Takes the next token of the block. Returns the tokens a call is started
    /// with once it is, `token` as the last.
    pub(crate) fn note(&mut self, model: &LmModel, token: LmToken) -> Option<Vec<LmToken>> {
        let is_a_start = |start: &CallWord| start.token == Some(token);
        if self.starts.starts.iter().any(is_a_start) {
            return Some(vec![token]);
        }
        let text = token_text(model, token);
        self.recent_bytes += text.len();
        self.recent.push_back((token, text));
        let written: Vec<u8> = self
            .recent
            .iter()
            .flat_map(|(_, text)| text.iter().copied())
            .collect();
        let started_at = self
            .starts
            .starts
            .iter()
            .filter(|start| start.token.is_none())
            .find_map(|start| {
                written
                    .windows(start.text.len())
                    .position(|window| window == start.text)
            });
        if let Some(started_at) = started_at {
            let tokens = self.tokens_from(started_at);
            self.forget();
            return Some(tokens);
        }
        self.forget_what_no_start_can_reach();
        None
    }

    /// How many tokens of `draft` come up to the first that is a start by
    /// itself, that one included.
    pub(crate) fn up_to_a_start(&self, draft: &[LmToken]) -> usize {
        draft
            .iter()
            .position(|token| {
                self.starts
                    .starts
                    .iter()
                    .any(|start| start.token == Some(*token))
            })
            .map_or(draft.len(), |at| at + 1)
    }

    fn tokens_from(&self, started_at: usize) -> Vec<LmToken> {
        let mut end = 0;
        self.recent
            .iter()
            .filter(|(_, text)| {
                end += text.len();
                end > started_at
            })
            .map(|(token, _)| *token)
            .collect()
    }

    fn forget_what_no_start_can_reach(&mut self) {
        while let Some((_, first)) = self.recent.front() {
            if self.recent_bytes - first.len() + 1 < self.starts.longest() {
                return;
            }
            self.recent_bytes -= first.len();
            self.recent.pop_front();
        }
    }
}

/// The text of a token as the model wrote it. One whose text cannot be read
/// starts no call; reading the answer reports it.
pub(crate) fn token_text(model: &LmModel, token: LmToken) -> Vec<u8> {
    model
        .token_to_piece_bytes(token, TOKEN_BYTES, true, None)
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "calls_in_thinking_tests.rs"]
mod tests;

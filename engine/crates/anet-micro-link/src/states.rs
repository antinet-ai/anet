//! The states a board reports, as typed values (specs/0144, LCF-28). Each serialises, and prints,
//! as the words the link's JSON records have always carried.

use serde::Serialize;

use crate::LinkError;

/// What a decision board's model slot holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SlotState {
    #[serde(rename = "empty")]
    Empty,
    #[serde(rename = "verified")]
    Verified,
    #[serde(rename = "refused")]
    Refused,
    #[serde(rename = "not checked")]
    NotChecked,
}

/// Whether the chat firmware serves a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ChatModelState {
    #[serde(rename = "none")]
    None,
    #[serde(rename = "served")]
    Served,
    #[serde(rename = "refused")]
    Refused,
    #[serde(rename = "upload in progress")]
    UploadInProgress,
}

/// The chat board's screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ScreenState {
    #[serde(rename = "none built in")]
    NoneBuiltIn,
    #[serde(rename = "working")]
    Working,
    #[serde(rename = "absent")]
    Absent,
    #[serde(rename = "failed")]
    Failed,
}

/// How the served chat model takes a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TextMode {
    /// No model is served.
    #[serde(rename = "none")]
    None,
    /// Turns of a conversation.
    #[serde(rename = "chat")]
    Chat,
    /// Each message starts a new text.
    #[serde(rename = "completion")]
    Completion,
}

/// Why the board ended a reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ReplyEnd {
    #[serde(rename = "end of turn")]
    EndOfTurn,
    #[serde(rename = "reply token limit")]
    ReplyTokenLimit,
    #[serde(rename = "full context")]
    FullContext,
    #[serde(rename = "stop request")]
    StopRequest,
}

impl SlotState {
    pub(crate) fn from_code(code: u8) -> Result<Self, LinkError> {
        match code {
            0 => Ok(Self::Empty),
            1 => Ok(Self::Verified),
            2 => Ok(Self::Refused),
            3 => Ok(Self::NotChecked),
            _ => Err(LinkError::Record("an unknown slot state")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Verified => "verified",
            Self::Refused => "refused",
            Self::NotChecked => "not checked",
        }
    }
}

impl ChatModelState {
    pub(crate) fn from_code(code: u8) -> Result<Self, LinkError> {
        match code {
            0 => Ok(Self::None),
            1 => Ok(Self::Served),
            2 => Ok(Self::Refused),
            3 => Ok(Self::UploadInProgress),
            _ => Err(LinkError::Record("an unknown model state")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Served => "served",
            Self::Refused => "refused",
            Self::UploadInProgress => "upload in progress",
        }
    }
}

impl ScreenState {
    pub(crate) fn from_code(code: u8) -> Result<Self, LinkError> {
        match code {
            0 => Ok(Self::NoneBuiltIn),
            1 => Ok(Self::Working),
            2 => Ok(Self::Absent),
            3 => Ok(Self::Failed),
            _ => Err(LinkError::Record("an unknown screen state")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoneBuiltIn => "none built in",
            Self::Working => "working",
            Self::Absent => "absent",
            Self::Failed => "failed",
        }
    }
}

impl TextMode {
    pub(crate) fn from_code(code: u8) -> Result<Self, LinkError> {
        match code {
            0 => Ok(Self::None),
            1 => Ok(Self::Chat),
            2 => Ok(Self::Completion),
            _ => Err(LinkError::Record("an unknown text mode")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Chat => "chat",
            Self::Completion => "completion",
        }
    }
}

impl ReplyEnd {
    pub(crate) fn from_code(code: u8) -> Result<Self, LinkError> {
        match code {
            0 => Ok(Self::EndOfTurn),
            1 => Ok(Self::ReplyTokenLimit),
            2 => Ok(Self::FullContext),
            3 => Ok(Self::StopRequest),
            _ => Err(LinkError::Record("an unknown reply end")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::EndOfTurn => "end of turn",
            Self::ReplyTokenLimit => "reply token limit",
            Self::FullContext => "full context",
            Self::StopRequest => "stop request",
        }
    }
}

macro_rules! display_as_str {
    ($($state:ty),+) => {
        $(impl std::fmt::Display for $state {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(self.as_str())
            }
        })+
    };
}

display_as_str!(SlotState, ChatModelState, ScreenState, TextMode, ReplyEnd);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_state_serialises_as_the_words_it_prints() {
        for (json, shown) in [
            (
                serde_json::to_value(SlotState::NotChecked),
                SlotState::NotChecked.to_string(),
            ),
            (
                serde_json::to_value(ChatModelState::UploadInProgress),
                ChatModelState::UploadInProgress.to_string(),
            ),
            (
                serde_json::to_value(ScreenState::NoneBuiltIn),
                ScreenState::NoneBuiltIn.to_string(),
            ),
            (
                serde_json::to_value(TextMode::Completion),
                TextMode::Completion.to_string(),
            ),
            (
                serde_json::to_value(ReplyEnd::FullContext),
                ReplyEnd::FullContext.to_string(),
            ),
        ] {
            assert_eq!(json.expect("serialises"), serde_json::Value::String(shown));
        }
    }
}

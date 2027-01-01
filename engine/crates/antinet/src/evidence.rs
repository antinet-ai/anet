//! What an answer was read from (specs/0170, CNX-5). The service builds it from the calls it
//! ran, never from the model's text.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One call to a connection that ran for an answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    pub connection: String,
    pub tool: String,
    pub arguments: Value,
    #[serde(default)]
    pub sources: Vec<EvidenceSource>,
    /// The digest of the text the model was given.
    pub result_sha256: String,
    /// Whether the connection holds more than the model was given.
    #[serde(default)]
    pub was_cut: bool,
    /// The tables of the conversation (specs/0186) that were read without the
    /// row of totals at their end.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub totals_left_out: Vec<String>,
    /// Whether the call saw the changes this answer had prepared, and not
    /// only what is there.
    #[serde(default)]
    pub sees_prepared_change: bool,
    /// What became of the change the call asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub change: Option<EvidenceOfChange>,
    /// Why the call gave nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// The change a call belongs to (specs/0177, CHG-12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceOfChange {
    /// Its number, where it waits for a yes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub number: Option<u64>,
    /// `waiting`, or `not_kept` where nothing of the call is left.
    pub state: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EvidenceSource {
    FileLines {
        file: String,
        first_line: usize,
        last_line: usize,
        /// The pages of a document that hold these lines of its text, counted
        /// from one. A file that is text has none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_page: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        last_page: Option<usize>,
    },
    Query {
        statement: String,
        row_count: usize,
    },
    /// A kind a newer service knows.
    #[serde(other)]
    Unknown,
}

/// A connection the caller may use that the answer's model was not offered,
/// so that the answer could not read it (specs/0201, WIC-4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectionNotOffered {
    pub connection: String,
    pub reason: WhyNotOffered,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WhyNotOffered {
    /// The model has no tool format of its own.
    NoToolFormat,
    /// The model's context has no room for the tools beside the
    /// conversation.
    NoRoom,
    /// The model cannot take the text of the connection's tools.
    TextNotTaken,
    /// A reason a newer service knows.
    #[serde(other)]
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{ChatChunk, ChatCompletion};
    use serde_json::json;

    fn answer(not_offered: Option<serde_json::Value>) -> serde_json::Value {
        let mut answer = json!({
            "id": "chatcmpl-1",
            "model": "test-model",
            "choices": [],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
                "prompt_tokens_details": { "cached_tokens": 0 },
                "completion_tokens_details": { "reasoning_tokens": 0 }
            }
        });
        if let Some(not_offered) = not_offered {
            answer["connections_not_offered"] = not_offered;
        }
        answer
    }

    #[test]
    fn an_answer_names_the_connections_it_could_not_read_and_why() {
        let named = json!([
            { "connection": "notes", "reason": "no_tool_format" },
            { "connection": "letters", "reason": "no_room" },
            { "connection": "cnet", "reason": "text_not_taken" },
            { "connection": "later", "reason": "a_reason_of_a_newer_service" }
        ]);
        let whole: ChatCompletion = serde_json::from_value(answer(Some(named.clone()))).unwrap();
        let reasons: Vec<WhyNotOffered> = whole
            .connections_not_offered
            .iter()
            .map(|entry| entry.reason)
            .collect();
        assert_eq!(
            reasons,
            [
                WhyNotOffered::NoToolFormat,
                WhyNotOffered::NoRoom,
                WhyNotOffered::TextNotTaken,
                WhyNotOffered::Unknown
            ]
        );
        assert_eq!(whole.connections_not_offered[0].connection, "notes");
        let chunk: ChatChunk = serde_json::from_value(answer(Some(named))).unwrap();
        assert_eq!(chunk.connections_not_offered.len(), 4);

        // An answer of a site where every connection was offered, or of an older service.
        let without: ChatCompletion = serde_json::from_value(answer(None)).unwrap();
        assert!(without.connections_not_offered.is_empty());
        assert!(
            !serde_json::to_string(&without)
                .unwrap()
                .contains("connections_not_offered")
        );
    }
}

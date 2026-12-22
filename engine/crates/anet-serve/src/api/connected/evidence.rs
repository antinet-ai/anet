//! What an answer was read from (specs/0170, CNX-5): built from the calls the engine ran, and
//! never from what the model wrote.

use anet_connections::Source;
use anet_trust::Sha256Digest;
use serde::Serialize;
use serde_json::Value;

/// One call that ran for the answer.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Evidence {
    pub connection: String,
    pub tool: String,
    pub arguments: Value,
    /// The file and lines, or the query and its row count.
    pub sources: Vec<Source>,
    /// The digest of the text the model was given.
    pub result_sha256: Sha256Digest,
    /// Whether the connection holds more than the model was given.
    pub was_cut: bool,
    /// Why the call gave nothing, which the model was told as well (CNX-12).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

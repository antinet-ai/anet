//! The connections a caller may use whose tools the model was not offered, and why (specs/0201,
//! WIC-4). An answer says so, since it otherwise reads as if nothing were connected.

use serde::Serialize;

/// One connection that the answer could not read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NotOffered {
    pub connection: String,
    pub reason: WhyNotOffered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WhyNotOffered {
    /// The model has no tool format of its own.
    NoToolFormat,
    /// The model's context has no room for the tools beside the
    /// conversation.
    NoRoom,
    /// The model cannot take the text of the connection's tools.
    TextNotTaken,
}

impl NotOffered {
    pub fn each(connections: impl IntoIterator<Item = String>, reason: WhyNotOffered) -> Vec<Self> {
        connections
            .into_iter()
            .map(|connection| Self { connection, reason })
            .collect()
    }
}

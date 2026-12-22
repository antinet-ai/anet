//! Which connected tools a model is offered, and under which names (specs/0170, CNX-4).

use anet_connections::{ConnectedSource, shared_word_count};
use anet_trust::Sha256Digest;
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::BTreeMap;

/// The tool that searches the tools that are not offered. A connected tool's
/// name always holds an underscore, so none can have this one.
pub const FIND_TOOLS: &str = "find-tools";
const MAX_TOOL_NAME_BYTES: usize = 64;
/// How many tools one search brings in.
const MAX_FOUND_TOOLS: usize = 3;
const DIGEST_CHARACTERS_IN_NAME: usize = 8;

/// A tool of one connection, as the model is offered it.
#[derive(Clone, Debug)]
pub struct OfferedTool {
    /// Its name in the prompt, which no other connection's tool has.
    pub name: String,
    pub connection: String,
    pub tool: &'static str,
    description: String,
    parameters: Value,
    was_called: bool,
}

impl OfferedTool {
    fn definition(&self) -> Value {
        definition(&self.name, &self.description, &self.parameters)
    }

    fn matching(&self, question: &str) -> usize {
        shared_word_count(question, &format!("{} {}", self.name, self.description))
    }
}

fn definition(name: &str, description: &str, parameters: &Value) -> Value {
    json!({
        "type": "function",
        "function": { "name": name, "description": description, "parameters": parameters }
    })
}

/// The connected tools of one request and those of them the prompt holds.
#[derive(Clone, Debug)]
pub struct ToolOffer {
    tools: Vec<OfferedTool>,
    /// Places in `tools`, in the prompt's order.
    offered: Vec<usize>,
}

impl ToolOffer {
    /// Offers every tool where they fit into `most_tools`, and otherwise the
    /// ones that best match the conversation's first question beside the
    /// tool that searches the rest. The same connections and the same first
    /// question always give the same offer, so a conversation's prompts
    /// start alike and the engine reads that start once.
    pub fn new(
        connections: &BTreeMap<String, ConnectedSource>,
        first_question: &str,
        most_tools: usize,
    ) -> Self {
        let tools: Vec<OfferedTool> = connections
            .iter()
            .flat_map(|(connection, source)| {
                source.tools().into_iter().map(move |tool| OfferedTool {
                    name: name_for(connection, tool.name),
                    connection: connection.clone(),
                    tool: tool.name,
                    description: format!("Connection \"{connection}\": {}", tool.description),
                    parameters: tool.parameters,
                    was_called: false,
                })
            })
            .collect();
        let mut offered: Vec<usize> = (0..tools.len()).collect();
        if tools.len() > most_tools {
            offered.sort_by_key(|&place| Reverse(tools[place].matching(first_question)));
            offered.truncate(most_tools.saturating_sub(1));
            offered.sort_unstable();
        }
        Self { tools, offered }
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    fn has_unoffered_tools(&self) -> bool {
        self.offered.len() < self.tools.len()
    }

    /// The offer as a chat template reads it.
    pub fn definitions(&self) -> Vec<Value> {
        let mut definitions: Vec<Value> = self
            .offered
            .iter()
            .map(|&place| self.tools[place].definition())
            .collect();
        if self.has_unoffered_tools() {
            definitions.push(definition(
                FIND_TOOLS,
                "Find more tools by what they are about. The tools it names can be called next.",
                &json!({
                    "type": "object",
                    "properties": {
                        "words": { "type": "string", "description": "What the tool is about" }
                    },
                    "required": ["words"],
                    "additionalProperties": false
                }),
            ));
        }
        definitions
    }

    /// The offered tool of that name, marked as called.
    pub fn take_up(&mut self, name: &str) -> Option<OfferedTool> {
        let place = *self
            .offered
            .iter()
            .find(|&&place| self.tools[place].name == name)?;
        self.tools[place].was_called = true;
        Some(self.tools[place].clone())
    }

    /// Offers the tools that best match `words` in place of ones that were
    /// never called, so the prompt never holds more tools than it may, and
    /// says which they are.
    pub fn find_tools(&mut self, words: &str) -> String {
        let mut matching: Vec<(usize, usize)> = (0..self.tools.len())
            .filter(|place| !self.offered.contains(place))
            .map(|place| (self.tools[place].matching(words), place))
            .filter(|(shared_words, _)| *shared_words > 0)
            .collect();
        matching.sort_by_key(|(shared_words, _)| Reverse(*shared_words));
        let mut replaceable: Vec<usize> = (0..self.offered.len())
            .filter(|&slot| !self.tools[self.offered[slot]].was_called)
            .collect();
        replaceable.sort_by_key(|&slot| self.tools[self.offered[slot]].matching(words));
        let mut found = Vec::new();
        for ((_, place), slot) in matching.into_iter().zip(replaceable).take(MAX_FOUND_TOOLS) {
            self.offered[slot] = place;
            let tool = &self.tools[place];
            found.push(format!("{}: {}", tool.name, tool.description));
        }
        if found.is_empty() {
            return "No other tool matches these words.".to_string();
        }
        format!("These tools can be called now:\n{}", found.join("\n"))
    }
}

/// The connection's name and the tool's, within the length a tool name may
/// have. A name that had to be cut carries a digest of the whole, so two
/// long names stay apart.
fn name_for(connection: &str, tool: &str) -> String {
    let whole = format!("{connection}_{tool}");
    if whole.len() <= MAX_TOOL_NAME_BYTES {
        return whole;
    }
    let digest = Sha256Digest::of_bytes(whole.as_bytes()).to_string();
    let digest = &digest[digest.len() - DIGEST_CHARACTERS_IN_NAME..];
    let kept = MAX_TOOL_NAME_BYTES.saturating_sub(tool.len() + digest.len() + 2);
    format!(
        "{}-{digest}_{tool}",
        &connection[..connection.floor_char_boundary(kept)]
    )
}

#[cfg(test)]
#[path = "offer_tests.rs"]
mod tests;

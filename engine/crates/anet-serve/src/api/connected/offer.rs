//! Which connected tools a model is offered, and under which names (specs/0170, CNX-4).

use crate::connections::THE_CONVERSATION;
use anet_connections::{ConnectedTool, QUERY_TABLE_TOOL, shared_word_count};
use anet_trust::Sha256Digest;
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

/// The tool that searches the tools that are not offered. A connected tool's
/// name always holds an underscore, so none can have this one.
pub const FIND_TOOLS: &str = "find-tools";
/// The tool that says a request is not about the table in the conversation
/// (specs/0186, TQA-15).
pub const WITHOUT_TABLE_TOOL: &str = "answer_without_table";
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
    pub tool: String,
    description: String,
    parameters: Value,
    was_called: bool,
}

impl OfferedTool {
    /// A tool of the engine's own over what stands in the conversation.
    pub fn of_the_conversation(tool: ConnectedTool) -> Self {
        Self {
            name: tool.name.clone(),
            connection: THE_CONVERSATION.to_string(),
            tool: tool.name,
            description: tool.description,
            parameters: tool.parameters,
            was_called: false,
        }
    }

    pub fn definition(&self) -> Value {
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
#[derive(Clone, Debug, Default)]
pub struct ToolOffer {
    tools: Vec<OfferedTool>,
    /// Places in `tools`, in the prompt's order.
    offered: Vec<usize>,
}

impl ToolOffer {
    /// Offers every tool where they fit into `most_tools`, and otherwise the
    /// ones that best match the conversation's first question beside the
    /// tool that searches the rest, with one of every connection before a
    /// second of any. The same connections and the same first
    /// question always give the same offer, so a conversation's prompts
    /// start alike and the engine reads that start once.
    pub fn new(
        connections: &BTreeMap<String, Vec<ConnectedTool>>,
        first_question: &str,
        most_tools: usize,
    ) -> Self {
        let tools: Vec<OfferedTool> = connections
            .iter()
            .flat_map(|(connection, tools)| {
                tools.iter().map(move |tool| OfferedTool {
                    name: name_for(connection, &tool.name),
                    connection: connection.clone(),
                    tool: tool.name.clone(),
                    description: format!("Connection \"{connection}\": {}", tool.description),
                    parameters: tool.parameters.clone(),
                    was_called: false,
                })
            })
            .collect();
        let mut offered: Vec<usize> = (0..tools.len()).collect();
        if tools.len() > most_tools {
            put_best_first(&tools, &mut offered, first_question);
            offered.truncate(most_tools.saturating_sub(1));
            offered.sort_unstable();
        }
        Self { tools, offered }
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Every tool, offered or not.
    pub fn all_tools(&self) -> &[OfferedTool] {
        &self.tools
    }

    /// Of the connection whose offered tools take the most room, the one that
    /// takes the most.
    pub fn largest_of_the_largest_connection(&self) -> Option<OfferedTool> {
        let mut rooms: BTreeMap<&str, usize> = BTreeMap::new();
        let sizes: Vec<(&OfferedTool, usize)> = self
            .offered
            .iter()
            .map(|&place| &self.tools[place])
            .map(|tool| (tool, tool.definition().to_string().len()))
            .collect();
        for (tool, size) in &sizes {
            *rooms.entry(&tool.connection).or_default() += size;
        }
        let (largest, _) = rooms.into_iter().max_by_key(|(_, room)| *room)?;
        sizes
            .into_iter()
            .filter(|(tool, _)| tool.connection == largest)
            .max_by_key(|(_, size)| *size)
            .map(|(tool, _)| tool.clone())
    }

    pub fn has_unoffered_tools(&self) -> bool {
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

    pub fn offered(&self, name: &str) -> Option<&OfferedTool> {
        self.place_of(name).map(|place| &self.tools[place])
    }

    fn place_of(&self, name: &str) -> Option<usize> {
        self.offered
            .iter()
            .copied()
            .find(|&place| self.tools[place].name == name)
    }

    /// The offered tool of that name, marked as called.
    pub fn take_up(&mut self, name: &str) -> Option<OfferedTool> {
        let place = self.place_of(name)?;
        self.tools[place].was_called = true;
        Some(self.tools[place].clone())
    }

    /// Offers the tools that best match `words` in place of ones that were
    /// never called, so the prompt never holds more tools than it may, and
    /// says which they are.
    pub fn find_tools(&mut self, words: &str) -> String {
        let mut matching: Vec<usize> = (0..self.tools.len())
            .filter(|place| !self.offered.contains(place))
            .filter(|&place| self.tools[place].matching(words) > 0)
            .collect();
        put_best_first(&self.tools, &mut matching, words);
        let mut replaceable: Vec<usize> = (0..self.offered.len())
            .filter(|&slot| !self.tools[self.offered[slot]].was_called)
            .collect();
        replaceable.sort_by_key(|&slot| self.tools[self.offered[slot]].matching(words));
        let mut found = Vec::new();
        for (place, slot) in matching.into_iter().zip(replaceable).take(MAX_FOUND_TOOLS) {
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

/// Sorts places in `tools` by how well they match `words`, the best one of
/// each connection before a second of any, so that a connection whose
/// descriptions match everything does not take the place of the others.
fn put_best_first(tools: &[OfferedTool], places: &mut [usize], words: &str) {
    places.sort_by_key(|&place| Reverse(tools[place].matching(words)));
    let mut seen = BTreeSet::new();
    let second: BTreeSet<usize> = places
        .iter()
        .filter(|&&place| !seen.insert(tools[place].connection.as_str()))
        .copied()
        .collect();
    places.sort_by_key(|place| second.contains(place));
}

/// The connection's name and the tool's, within the length a tool name may
/// have. A name that had to be cut carries a digest of the whole, so two
/// long names stay apart, and so does one that is also the engine's own.
fn name_for(connection: &str, tool: &str) -> String {
    let whole = format!("{connection}_{tool}");
    let is_the_engines = [QUERY_TABLE_TOOL, WITHOUT_TABLE_TOOL].contains(&whole.as_str());
    if whole.len() <= MAX_TOOL_NAME_BYTES && !is_the_engines {
        return whole;
    }
    let digest = Sha256Digest::of_bytes(whole.as_bytes()).to_string();
    let digest = &digest[digest.len() - DIGEST_CHARACTERS_IN_NAME..];
    let kept = MAX_TOOL_NAME_BYTES.saturating_sub(tool.len() + digest.len() + 2);
    if kept == 0 {
        let kept = MAX_TOOL_NAME_BYTES - digest.len() - 1;
        return format!("{digest}_{}", &tool[..tool.floor_char_boundary(kept)]);
    }
    format!(
        "{}-{digest}_{tool}",
        &connection[..connection.floor_char_boundary(kept)]
    )
}

#[cfg(test)]
#[path = "offer_tests.rs"]
mod tests;

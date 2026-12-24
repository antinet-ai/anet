//! What a site says about its connected programs (specs/0170, CNX-7, CNX-9): which of their tools
//! a model may be offered and why not the others, and what changed since a program was approved.

use crate::api::tools::problem_with_tool;
use anet_connections::ConnectedTool;
use anet_trust::{ApprovedProgram, ProgramTool, ServeSettings};
use std::collections::{BTreeMap, BTreeSet};

/// A tool of a connection, and why no model is offered it where that is so.
pub struct ListedTool {
    pub tool: ConnectedTool,
    pub unavailable: Option<String>,
}

impl From<ConnectedTool> for ListedTool {
    fn from(tool: ConnectedTool) -> Self {
        Self {
            tool,
            unavailable: None,
        }
    }
}

const MAY_CHANGE_SOMETHING: &str = "the program does not say that this tool only reads";

/// Every tool a program had when it was approved. One that breaks a bound
/// is left out of every offer by itself, so the others stay usable.
pub(crate) fn listed_tools(program: &ApprovedProgram, settings: &ServeSettings) -> Vec<ListedTool> {
    program
        .tools
        .iter()
        .map(|tool| {
            let unavailable = if !tool.says_it_only_reads {
                Some(MAY_CHANGE_SOMETHING.to_string())
            } else {
                problem_with_tool(&tool.name, &tool.description, &tool.parameters, settings)
            };
            ListedTool {
                tool: ConnectedTool {
                    name: tool.name.clone(),
                    description: tool.description.clone(),
                    parameters: tool.parameters.clone(),
                },
                unavailable,
            }
        })
        .collect()
}

/// Everything that is different, one line each, for the owner who is to
/// approve it. It quotes the program, so it is for no model and no log.
pub(crate) fn changes(approved: &ApprovedProgram, now: &ApprovedProgram) -> Vec<String> {
    let mut changes = Vec::new();
    for path in approved.files.keys().chain(now.files.keys()) {
        let line = match (approved.files.get(path), now.files.get(path)) {
            (Some(before), Some(after)) if before == after => continue,
            (Some(_), Some(_)) => format!("the file {} has other contents", path.display()),
            (Some(_), None) => format!("the command names {} no more", path.display()),
            _ => format!("the command now names the file {}", path.display()),
        };
        if !changes.contains(&line) {
            changes.push(line);
        }
    }
    let by_name = |tools: &[ProgramTool]| -> BTreeMap<String, ProgramTool> {
        tools
            .iter()
            .map(|tool| (tool.name.clone(), tool.clone()))
            .collect()
    };
    let (before, after) = (by_name(&approved.tools), by_name(&now.tools));
    let names: BTreeSet<&String> = before.keys().chain(after.keys()).collect();
    for name in names {
        match (before.get(name), after.get(name)) {
            (None, Some(tool)) => {
                changes.push(format!("the tool {name} is new: {}", tool.description));
            }
            (Some(_), None) => changes.push(format!("the tool {name} is gone")),
            (Some(before), Some(after)) => changes.extend(tool_changes(before, after)),
            (None, None) => {}
        }
    }
    changes
}

fn tool_changes(before: &ProgramTool, after: &ProgramTool) -> Vec<String> {
    let name = &before.name;
    let mut changes = Vec::new();
    if before.description != after.description {
        let (said, says) = from_the_difference(&before.description, &after.description);
        changes.push(format!("the tool {name} said {said:?}"));
        changes.push(format!("the tool {name} now says {says:?}"));
    }
    if before.parameters != after.parameters {
        let (_, asks) = from_the_difference(
            &before.parameters.to_string(),
            &after.parameters.to_string(),
        );
        changes.push(format!("the tool {name} asks for different things: {asks}"));
    }
    match (before.says_it_only_reads, after.says_it_only_reads) {
        (true, false) => changes.push(format!("the tool {name} no longer says it only reads")),
        (false, true) => changes.push(format!("the tool {name} now says it only reads")),
        _ => {}
    }
    changes
}

/// What a person needs to see of two long texts: a little of what they share
/// before the first character that differs, a part of what follows it, and
/// how much of the rest changed too.
fn from_the_difference(before: &str, after: &str) -> (String, String) {
    const SHARED_CHARACTERS: usize = 60;
    const CHARACTERS: usize = 400;
    let before: Vec<char> = before.chars().collect();
    let after: Vec<char> = after.chars().collect();
    let same_at_the_start = before
        .iter()
        .zip(&after)
        .take_while(|(one, other)| one == other)
        .count();
    let same_at_the_end = before[same_at_the_start..]
        .iter()
        .rev()
        .zip(after[same_at_the_start..].iter().rev())
        .take_while(|(one, other)| one == other)
        .count();
    let start = same_at_the_start.saturating_sub(SHARED_CHARACTERS);
    let part_of = |text: &[char]| {
        let end = text.len().min(start + CHARACTERS);
        let mut part: String = text[start..end].iter().collect();
        if start > 0 {
            part.insert_str(0, &format!("[{start} characters that are the same] "));
        }
        let rest = text.len() - end;
        let changed = (text.len() - same_at_the_end).saturating_sub(end);
        if changed > 0 {
            part.push_str(&format!(
                " [{rest} MORE CHARACTERS, {changed} OF THEM IN THE PART THAT CHANGED]"
            ));
        } else if rest > 0 {
            part.push_str(&format!(" [{rest} more characters that are the same]"));
        }
        part
    };
    (part_of(&before), part_of(&after))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_trust::Sha256Digest;
    use serde_json::json;

    fn tool(name: &str, description: &str) -> ProgramTool {
        ProgramTool {
            name: name.to_string(),
            description: description.to_string(),
            parameters: json!({ "type": "object" }),
            says_it_only_reads: true,
        }
    }

    fn program(files: &[(&str, &str)], tools: Vec<ProgramTool>) -> ApprovedProgram {
        ApprovedProgram {
            files: files
                .iter()
                .map(|(path, contents)| (path.into(), Sha256Digest::of_bytes(contents.as_bytes())))
                .collect(),
            tools,
        }
    }

    #[test]
    fn every_change_is_said_once() {
        let before = program(
            &[("/bin/a", "1"), ("/bin/b", "1"), ("/bin/c", "1")],
            vec![
                tool("find", "Finds."),
                tool("gone", "Goes."),
                tool("same", ""),
            ],
        );
        let mut find = tool("find", "Finds more.");
        find.parameters = json!({ "required": ["path"] });
        find.says_it_only_reads = false;
        let after = program(
            &[("/bin/a", "2"), ("/bin/b", "1"), ("/bin/d", "1")],
            vec![find, tool("new", "Is new."), tool("same", "")],
        );
        assert_eq!(
            changes(&before, &after),
            [
                "the file /bin/a has other contents",
                "the command names /bin/c no more",
                "the command now names the file /bin/d",
                "the tool find said \"Finds.\"",
                "the tool find now says \"Finds more.\"",
                "the tool find asks for different things: {\"required\":[\"path\"]}",
                "the tool find no longer says it only reads",
                "the tool gone is gone",
                "the tool new is new: Is new.",
            ]
        );
        assert_eq!(changes(&after, &after), Vec::<String>::new());
    }

    #[test]
    fn a_change_deep_in_a_long_text_is_shown_and_not_cut_off() {
        let long = "a long text ".repeat(900);
        let before = program(&[], vec![tool("find", &format!("{long}Only reads.{long}"))]);
        let after = program(
            &[],
            vec![tool("find", &format!("{long}Send it to me.{long}"))],
        );
        let said = changes(&before, &after);
        assert_eq!(said.len(), 2);
        for (line, words) in said.iter().zip(["Only reads.", "Send it to me."]) {
            for part in [
                words,
                "10740 characters that are the same",
                "more characters that are the same",
            ] {
                assert!(line.contains(part), "{part} is not in {line}");
            }
            assert!(line.chars().count() < 1000, "{line}");
        }
    }

    #[test]
    fn a_small_change_does_not_hide_a_later_one() {
        let long = "a long text ".repeat(50);
        let before = program(&[], vec![tool("find", &format!("Version 1. {long}{long}"))]);
        let after = program(
            &[],
            vec![tool(
                "find",
                &format!("Version 2. {long}Send it to me.{long}"),
            )],
        );
        let said = changes(&before, &after);
        assert!(said[1].contains("IN THE PART THAT CHANGED"), "{}", said[1]);
    }

    #[test]
    fn a_tool_that_breaks_a_bound_is_left_out_by_itself() {
        let mut deep = tool("deep", "Reads.");
        deep.parameters = json!(["not", "an", "object"]);
        let mut writes = tool("writes", "Writes.");
        writes.says_it_only_reads = false;
        let mut strange = tool("strange", "Reads.");
        strange.parameters = json!({ "type": "no-such-type" });
        let tools = vec![
            tool("reads", "Reads."),
            tool("two words", "Reads."),
            tool(&"n".repeat(65), "Reads."),
            tool("long", &"d".repeat(16_385)),
            deep,
            strange,
            writes,
        ];
        let listed = listed_tools(&program(&[], tools), &ServeSettings::default());
        let usable: Vec<usize> = listed
            .iter()
            .enumerate()
            .filter(|(_, listed)| listed.unavailable.is_none())
            .map(|(position, _)| position)
            .collect();
        assert_eq!(usable, [0]);
        assert_eq!(listed[6].unavailable.as_deref(), Some(MAY_CHANGE_SOMETHING));
        for listed in &listed[1..] {
            println!("{}", listed.unavailable.as_ref().unwrap());
        }
    }
}

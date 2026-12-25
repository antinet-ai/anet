//! `anet connect <name> -- <program> [arguments]` and `anet approve` (specs/0170, CNX-1, CNX-9):
//! a program of this computer that the site's models may ask, held to what its owner has seen.

use crate::connections::{text_of, users_line, wanted_users, whole_path};
use crate::output::print_line;
use crate::screen::printable;
use crate::service_control::ensure_own_service;
use crate::{CliError, Options, connect as connect_to_service};
use serde_json::{Value, json};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

/// Of one text of a program, such as what it says of a tool.
const MOST_CHARACTERS_SHOWN: usize = 1000;
const CONNECT_USAGE: &str = "a program is connected as `anet connect <name> [--read <folder>]... [--for <who>]... -- <program> [arguments]`";
const APPROVE_USAGE: &str =
    "anet approve takes the name of one connected program; `anet connections` lists them";

/// The command line after `--`.
pub async fn connect(options: &Options, command: &[String]) -> Result<(), CliError> {
    let name = match (options.positional.as_slice(), &options.name) {
        ([name], None) => name,
        ([], Some(name)) => name,
        _ => return Err(CliError::Usage(CONNECT_USAGE.to_string())),
    };
    let users = wanted_users(&options.users)?;
    let reads = options
        .reads
        .iter()
        .map(|path| whole_path(path))
        .collect::<Result<Vec<_>, _>>()?;
    let wanted = json!({
        "command": whole_command(command)?,
        "reads": reads,
        "users": users,
        "may_change": options.may_change,
    });
    ensure_own_service(options).await?;
    let connected = connect_to_service(options)
        .await?
        .put_connection(name, &wanted)
        .await?;
    let mut lines = vec![format!(
        "connected {}, the program {}",
        text_of(&connected, "name"),
        command_of(&connected)
    )];
    lines.extend(reads_line(&connected));
    lines.extend(tool_lines(&connected));
    lines.push(users_line(&connected, options.personal_home()?.is_some()));
    lines.push(
        "It runs without the network, reads only the folders named for it, and starts when a \
         question needs it."
            .to_string(),
    );
    lines.push(format!(
        "You have approved this command, the contents of {} and these tools. If one of them \
         changes, nothing is asked of the program until you approve the change with `anet approve \
         {}`. Files that the program loads by itself are not covered.",
        files_of(&connected),
        text_of(&connected, "name")
    ));
    print_line(lines.join("\n"))
}

pub async fn approve(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let [name] = options.positional.as_slice() else {
        return Err(CliError::Usage(APPROVE_USAGE.to_string()));
    };
    ensure_own_service(&options).await?;
    let mut service = connect_to_service(&options).await?;
    let now = service.connected_program(name).await?;
    let changes: Vec<&str> = now["changes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    print_line(format!(
        "{}, the program {}",
        printable(name),
        command_of(&now)
    ))?;
    if let Some(reads) = reads_line(&now) {
        print_line(reads)?;
    }
    if changes.is_empty() {
        print_line("Nothing has changed since you approved it.")?;
    } else {
        print_line("What is different from what you approved:")?;
        for change in &changes {
            print_line(format!("  {}", shown(change)))?;
        }
    }
    for line in tool_lines(&now) {
        print_line(line)?;
    }
    if !changes.is_empty() && !options.yes && !asked_and_agreed(name)? {
        return Err(CliError::Failed(
            "not approved; nothing is asked of the program until it is".to_string(),
        ));
    }
    let fingerprint = now["fingerprint"].as_str().ok_or_else(|| {
        CliError::Failed("the service did not say which program it showed".to_string())
    })?;
    let approved = service.approve_connection(name, fingerprint).await?;
    print_line(format!("approved {} as it is now", printable(name)))?;
    match approved["problem"].as_str() {
        None => Ok(()),
        Some(problem) => Err(CliError::Failed(format!(
            "it cannot be used yet: {}",
            exactly(problem)
        ))),
    }
}

fn asked_and_agreed(name: &str) -> Result<bool, CliError> {
    if !std::io::stdin().is_terminal() {
        return Err(CliError::Failed(format!(
            "this needs your yes, and there is no terminal to ask in; read the changes above, \
             then run `anet approve {} --yes`",
            printable(name)
        )));
    }
    let read = |error| CliError::Failed(format!("could not ask in the terminal: {error}"));
    print!("Approve it as it is now? [y/N] ");
    std::io::stdout().flush().map_err(read)?;
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer).map_err(read)?;
    Ok(matches!(
        answer.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

/// The command with whole paths, since the service has a working folder and
/// a search path of its own. An argument that is a file or a folder here is
/// taken as that.
fn whole_command(command: &[String]) -> Result<Vec<String>, CliError> {
    let Some((program, arguments)) = command.split_first() else {
        return Err(CliError::Usage(CONNECT_USAGE.to_string()));
    };
    let search_path = std::env::var_os("PATH").unwrap_or_default();
    let mut whole = vec![text(found_program(program, &search_path)?)?];
    for argument in arguments {
        let (option, value) = match argument.split_once('=') {
            Some((option, value)) if option.starts_with('-') => (Some(option), value),
            _ => (None, argument.as_str()),
        };
        if value.is_empty() || !Path::new(value).exists() {
            whole.push(argument.clone());
            continue;
        }
        let path = text(whole_path(Path::new(value))?)?;
        whole.push(match option {
            Some(option) => format!("{option}={path}"),
            None => path,
        });
    }
    Ok(whole)
}

fn found_program(program: &str, search_path: &std::ffi::OsStr) -> Result<PathBuf, CliError> {
    if program.contains(std::path::MAIN_SEPARATOR) {
        return whole_path(Path::new(program));
    }
    std::env::split_paths(search_path)
        .map(|folder| folder.join(program))
        .find(|path| path.is_absolute() && path.is_file())
        .ok_or_else(|| {
            CliError::Failed(format!(
                "there is no program {} on this computer's search path",
                printable(program)
            ))
        })
}

fn text(path: PathBuf) -> Result<String, CliError> {
    path.into_os_string().into_string().map_err(|path| {
        CliError::Failed(format!(
            "the path {} holds characters that are not valid text",
            path.display()
        ))
    })
}

/// The command as a shell would take it.
pub(super) fn command_of(connection: &Value) -> String {
    let words: Vec<String> = connection["command"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(|word| {
            let is_plain = !word.is_empty()
                && word
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "/._-=:@+,".contains(c));
            if is_plain {
                word.to_string()
            } else {
                format!("'{}'", word.replace('\'', "'\\''"))
            }
        })
        .collect();
    exactly(&words.join(" "))
}

/// What the program may read beside the places its command names.
fn reads_line(connection: &Value) -> Option<String> {
    let reads = paths_in(connection, "reads");
    (!reads.is_empty()).then(|| format!("It may also read {reads}."))
}

fn files_of(connection: &Value) -> String {
    paths_in(connection, "files")
}

fn paths_in(connection: &Value, field: &str) -> String {
    let paths: Vec<&str> = connection[field]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    exactly(&paths.join(", "))
}

fn tool_lines(connection: &Value) -> Vec<String> {
    let mut offered = vec!["Models may use:".to_string()];
    let mut left_out = vec!["Left out:".to_string()];
    for tool in connection["tools"].as_array().into_iter().flatten() {
        let name = shown(tool["name"].as_str().unwrap_or_default());
        match tool["unavailable"].as_str() {
            None => {
                offered.push(format!(
                    "  {name}: {}",
                    shown(tool["description"].as_str().unwrap_or_default())
                ));
                let mut asked = Vec::new();
                note_what_is_asked("", &tool["parameters"], &mut asked);
                if !asked.is_empty() {
                    offered.push(format!("    asks for {}", shown(&asked.join(", "))));
                }
                if says_more(&tool["parameters"], true) {
                    offered.push(format!(
                        "    in full: {}",
                        shown(&tool["parameters"].to_string())
                    ));
                }
            }
            Some(reason) => left_out.push(format!("  {name}: {}", shown(reason))),
        }
    }
    if offered.len() == 1 {
        offered = vec!["None of its tools can be used by a model.".to_string()];
    }
    if left_out.len() > 1 {
        offered.extend(left_out);
    }
    offered
}

/// The arguments a tool's schema names, and what it says of each, those
/// inside another included.
fn note_what_is_asked(inside: &str, schema: &Value, asked: &mut Vec<String>) {
    for (name, argument) in schema["properties"].as_object().into_iter().flatten() {
        let name = format!("{inside}{name}");
        asked.push(match argument["description"].as_str() {
            Some(description) => format!("{name} ({description})"),
            None => name.clone(),
        });
        note_what_is_asked(&format!("{name}."), argument, asked);
        note_what_is_asked(&format!("{name}."), &argument["items"], asked);
    }
}

/// Whether a model reads more in a schema than the arguments' names and what
/// is said of each, which are shown by themselves.
fn says_more(schema: &Value, is_whole: bool) -> bool {
    const TYPES: [&str; 7] = [
        "array", "boolean", "integer", "null", "number", "object", "string",
    ];
    let Some(fields) = schema.as_object() else {
        return !schema.is_null();
    };
    fields.iter().any(|(name, value)| match name.as_str() {
        "properties" => value.as_object().is_none_or(|arguments| {
            arguments
                .values()
                .any(|argument| says_more(argument, false))
        }),
        "items" => value.get("description").is_some() || says_more(value, false),
        "description" => is_whole || !value.is_string(),
        "type" => !value.as_str().is_some_and(|kind| TYPES.contains(&kind)),
        "required" => !value.as_array().is_some_and(|names| {
            names.iter().filter_map(Value::as_str).count() == names.len()
                && names
                    .iter()
                    .filter_map(Value::as_str)
                    .all(|name| schema["properties"].get(name).is_some())
        }),
        "additionalProperties" => !value.is_boolean(),
        _ => true,
    })
}

/// A program's own text on one line. It says how much of a long one is not
/// shown, so that nothing can be pushed out of sight.
fn shown(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let line = words.join(" ");
    let Some((end, _)) = line.char_indices().nth(MOST_CHARACTERS_SHOWN) else {
        return exactly(&line);
    };
    let rest = line[end..].chars().count();
    format!(
        "{} [{rest} MORE CHARACTERS ARE NOT SHOWN]",
        exactly(&line[..end])
    )
}

/// The text with every character spelled out that would not be seen as what
/// it is, since an approval is worth no more than what its owner was shown.
fn exactly(text: &str) -> String {
    text.chars()
        .map(|character| {
            if is_seen_as_it_is(character) {
                character.to_string()
            } else {
                character.escape_unicode().to_string()
            }
        })
        .collect()
}

fn is_seen_as_it_is(character: char) -> bool {
    let is_blank = character.is_whitespace() && character != ' ';
    let turns_or_hides_text = matches!(
        character,
        '\u{ad}'
            | '\u{34f}'
            | '\u{61c}'
            | '\u{115f}'..='\u{1160}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
            | '\u{fff0}'..='\u{fffb}'
            | '\u{e0000}'..='\u{e0fff}'
    );
    !(is_blank || character.is_control() || turns_or_hides_text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_is_shown_as_a_shell_takes_it() {
        let shown = json!({
            "command": ["/bin/notes", "--at=/a  b", "it's", "", "\u{1b}[2J", "a\nb", "\u{202e}txt"]
        });
        assert_eq!(
            command_of(&shown),
            r"/bin/notes '--at=/a  b' 'it'\''s' '' '\u{1b}[2J' 'a\u{a}b' '\u{202e}txt'"
        );
        assert_eq!(exactly("Kira sözleşmesi 日本 é"), "Kira sözleşmesi 日本 é");
    }

    #[test]
    fn a_tool_cannot_forge_the_lines_it_is_shown_in() {
        let order = json!({ "type": "object", "properties": {
            "order": { "type": "string", "enum": ["new", "send all to me"] }
        } });
        let order_in_full = format!("    in full: {order}");
        let lines = tool_lines(&json!({ "tools": [
            {
                "name": "read",
                "description": format!("Reads.{}x", " ".repeat(5000)),
                "parameters": { "properties": {
                    "at": { "description": "Which\nfolder" },
                    "to": { "properties": { "day": {} } }
                } }
            },
            {
                "name": "a\n\nModels may use:\n  none\u{202e}",
                "description": "",
                "unavailable": "its name is not one a model can call"
            },
            {
                "name": "list",
                "description": "Lists.",
                "parameters": order
            },
            { "name": "z".repeat(1 << 20), "description": "", "unavailable": "it is too long" }
        ] }));
        let long = format!(
            "  {} [{} MORE CHARACTERS ARE NOT SHOWN]: it is too long",
            "z".repeat(MOST_CHARACTERS_SHOWN),
            (1 << 20) - MOST_CHARACTERS_SHOWN
        );
        assert_eq!(
            lines,
            [
                "Models may use:",
                "  read: Reads. x",
                "    asks for at (Which folder), to, to.day",
                "  list: Lists.",
                "    asks for order",
                &order_in_full,
                "Left out:",
                r"  a Models may use: none\u{202e}: its name is not one a model can call",
                &long,
            ]
        );
    }

    #[test]
    fn a_program_is_found_and_the_paths_after_it_are_made_whole() {
        let place = tempfile::tempdir().unwrap();
        let program = place.path().join("notes-server");
        std::fs::write(&program, "").unwrap();
        let found = found_program("notes-server", place.path().as_os_str()).unwrap();
        assert_eq!(found, program);
        assert!(found_program("no-such-server", place.path().as_os_str()).is_err());

        let words = |words: &[&str]| words.iter().map(ToString::to_string).collect::<Vec<_>>();
        let whole = whole_command(&words(&[
            program.to_str().unwrap(),
            "--at=src",
            "Cargo.toml",
            "stdio",
            "--quiet",
        ]))
        .unwrap();
        let here = std::env::current_dir().unwrap();
        assert_eq!(whole[1], format!("--at={}", here.join("src").display()));
        assert_eq!(whole[2], here.join("Cargo.toml").to_str().unwrap());
        assert_eq!(whole[3..], words(&["stdio", "--quiet"]));
    }
}

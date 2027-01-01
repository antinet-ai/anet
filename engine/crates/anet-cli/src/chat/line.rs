//! What a typed line asks for (TCH-11, TCH-12, TCH-21, TCH-23, TCH-24): a
//! message, a chat command, or an `anet` command run in place.

use super::commands::split_command_line;
use crate::help::prompt_commands;

#[derive(Debug, PartialEq, Eq)]
pub enum Command<'line> {
    /// A message to send, without the line's surrounding blanks.
    Say(&'line str),
    /// A blank line: the prompt again.
    Empty,
    Bye,
    Clear,
    Help,
    /// The last answer as the service sent it (specs/0199, TSC-31).
    Raw,
    /// `/system`'s text; empty removes the prompt.
    System(&'line str),
    /// `/model <name>` or `/chat <name>`; empty when no name was given.
    Model(&'line str),
    Models,
    /// `/serve` and what followed it.
    Serve(&'line str),
    /// An `anet` command and its arguments, split as a shell splits them.
    Run(Vec<String>),
    /// A command line that cannot be split, and why.
    Invalid(String),
    /// A `/word` that names no command; nothing is sent.
    Unknown(&'line str),
}

/// A line is a command when its very first character is `/`, or when it
/// starts with `anet ` and a command's name, as people type out of habit. A
/// line that starts with a space is always a message.
pub fn parse_line(line: &str) -> Command<'_> {
    let line = line.trim_end_matches(['\r', '\n']);
    if let Some(after_slash) = line.strip_prefix('/') {
        let (word, rest) = first_word(after_slash);
        return match word {
            "bye" => Command::Bye,
            "clear" => Command::Clear,
            "help" => Command::Help,
            "raw" => Command::Raw,
            "system" => Command::System(rest),
            "models" => Command::Models,
            _ => named_command(word, rest).unwrap_or(Command::Unknown(&line[..word.len() + 1])),
        };
    }
    if let Some(after_anet) = line.strip_prefix("anet ") {
        let (word, rest) = first_word(after_anet.trim_start());
        if word == "help" && rest.is_empty() {
            return Command::Help;
        }
        if let Some(command) = named_command(word, rest) {
            return command;
        }
    }
    let text = line.trim();
    if text.is_empty() {
        Command::Empty
    } else {
        Command::Say(text)
    }
}

fn first_word(text: &str) -> (&str, &str) {
    let end = text.find(char::is_whitespace).unwrap_or(text.len());
    (&text[..end], text[end..].trim())
}

/// The commands both `/name` and `anet name` reach.
fn named_command<'line>(word: &str, rest: &'line str) -> Option<Command<'line>> {
    match word {
        "model" | "chat" => Some(Command::Model(rest)),
        "serve" => Some(Command::Serve(rest)),
        runnable if prompt_commands().any(|name| name == runnable) => {
            Some(match split_command_line(rest) {
                Ok(arguments) => Command::Run(
                    std::iter::once(runnable.to_string())
                        .chain(arguments)
                        .collect(),
                ),
                Err(why) => Command::Invalid(why),
            })
        }
        _ => None,
    }
}

#[cfg(not(windows))]
const END_OF_INPUT: &str = "Ctrl-D";
#[cfg(windows)]
const END_OF_INPUT: &str = "Ctrl-Z then Enter";

/// `/help`'s list.
pub fn help_text() -> String {
    format!(
        "/model <model>   chat with a model, downloading it first if needed\n\
         /models          the chat models on this machine\n\
         /pull <model>    download a model\n\
         /serve           start the service, and say where apps reach it\n\
         /system <text>   set the system prompt; /system alone removes it\n\
         /clear           forget the conversation; the system prompt stays\n\
         /raw             the last answer as it was sent, with its Markdown\n\
         /bye             end ({END_OF_INPUT} does too)\n\
         \n\
         Every anet command runs here too, as /<command> or anet <command>:\n\
         {}.\n\
         Ctrl-C stops a reply or a command. A line that starts with a space is sent as a message.\n",
        prompt_commands().collect::<Vec<_>>().join(", ")
    )
}

/// What Ctrl-C at the prompt says (TCH-10).
pub fn how_to_end() -> String {
    format!("(Type /bye or press {END_OF_INPUT} to end.)")
}

/// What `/model` answers when it was not given one name (specs/0199,
/// TSC-44). The words of a catalog model's name written with a space are
/// shown joined; the built-in catalog is asked, so no request is sent. Any
/// other line is told what the command takes.
pub fn one_model_wanted(given: &str) -> String {
    let words: Vec<&str> = given.split_whitespace().collect();
    let joined = words.concat();
    let is_a_name_with_spaces = words.len() > 1
        && words.iter().all(|word| !word.starts_with('-'))
        && is_in_the_catalog(&joined);
    if is_a_name_with_spaces {
        format!("A model's name has no space in it: /model {joined}\n")
    } else {
        "/model takes one model's name and nothing after it, such as /model qwen3:4b\n".to_string()
    }
}

/// Whether `name` resolves in the built-in catalog as `anet pull` resolves
/// it.
fn is_in_the_catalog(name: &str) -> bool {
    let Ok(anet_pull::ModelReference::Catalog { name, tag }) =
        anet_pull::ModelReference::parse(name)
    else {
        return false;
    };
    anet_catalog::Catalog::embedded()
        .is_ok_and(|catalog| catalog.entry(&name, tag.as_deref()).is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(words: &[&str]) -> Command<'static> {
        Command::Run(words.iter().map(|word| word.to_string()).collect())
    }

    #[test]
    fn messages_and_chat_commands() {
        assert_eq!(
            parse_line("  hello there \r\n"),
            Command::Say("hello there")
        );
        assert_eq!(parse_line(" \t\n"), Command::Empty);
        assert_eq!(parse_line(""), Command::Empty);
        assert_eq!(parse_line("/bye\n"), Command::Bye);
        assert_eq!(parse_line("/clear"), Command::Clear);
        assert_eq!(parse_line("/help me"), Command::Help);
        assert_eq!(parse_line("/raw\n"), Command::Raw);
        assert_eq!(parse_line("/rawer"), Command::Unknown("/rawer"));
        assert_eq!(
            parse_line("/system   Answer in French.  \n"),
            Command::System("Answer in French.")
        );
        assert_eq!(parse_line("/system\n"), Command::System(""));
        assert_eq!(parse_line("/exit now"), Command::Unknown("/exit"));
        assert_eq!(parse_line("/systemd"), Command::Unknown("/systemd"));
        assert_eq!(parse_line("/"), Command::Unknown("/"));
        assert_eq!(parse_line("/système"), Command::Unknown("/système"));
        assert_eq!(
            parse_line(" /etc/hosts holds what?"),
            Command::Say("/etc/hosts holds what?")
        );
    }

    #[test]
    fn model_commands_and_serve() {
        assert_eq!(parse_line("/model qwen3:4b"), Command::Model("qwen3:4b"));
        assert_eq!(parse_line("/chat qwen3:4b"), Command::Model("qwen3:4b"));
        assert_eq!(parse_line("anet chat qwen3:4b"), Command::Model("qwen3:4b"));
        assert_eq!(parse_line("/model"), Command::Model(""));
        assert_eq!(parse_line("/models"), Command::Models);
        assert_eq!(parse_line("/serve"), Command::Serve(""));
        assert_eq!(
            parse_line("anet serve --listen 0.0.0.0:8443"),
            Command::Serve("--listen 0.0.0.0:8443")
        );
    }

    #[test]
    fn every_anet_command_runs_from_a_slash_or_an_anet_prefix() {
        assert_eq!(parse_line("/pull qwen3:4b"), run(&["pull", "qwen3:4b"]));
        assert_eq!(parse_line("anet pull qwen3:4b"), run(&["pull", "qwen3:4b"]));
        assert_eq!(parse_line("anet   list"), run(&["list"]));
        assert_eq!(parse_line("/version"), run(&["version"]));
        assert_eq!(
            parse_line("/import '/Models/My Model.gguf' --name mine --version 1"),
            run(&[
                "import",
                "/Models/My Model.gguf",
                "--name",
                "mine",
                "--version",
                "1"
            ])
        );
        assert_eq!(
            parse_line("/pull 'unclosed"),
            Command::Invalid("a single quote is not closed".to_string())
        );
        assert_eq!(parse_line("anet help"), Command::Help);
        assert_eq!(
            parse_line("anet is a nice name"),
            Command::Say("anet is a nice name")
        );
        assert_eq!(
            parse_line(" anet list the steps"),
            Command::Say("anet list the steps")
        );
    }

    /// specs/0199, TSC-44.
    #[test]
    fn a_catalog_name_with_a_space_is_shown_without_it() {
        assert_eq!(
            one_model_wanted("qwen3: 4b"),
            "A model's name has no space in it: /model qwen3:4b\n"
        );
        let otherwise =
            "/model takes one model's name and nothing after it, such as /model qwen3:4b\n";
        for given in [
            "",
            "qwen3 4b",
            "qwen3:4b --think",
            "no such: model",
            "a b c",
        ] {
            assert_eq!(one_model_wanted(given), otherwise, "{given:?}");
        }
    }

    #[test]
    fn the_prompt_takes_load_as_a_command() {
        assert_eq!(
            parse_line("/load qwen3:4b"),
            Command::Run(vec!["load".to_string(), "qwen3:4b".to_string()])
        );
    }
}

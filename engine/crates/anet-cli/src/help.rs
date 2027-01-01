//! Every command's name, usage and explanation (specs/0156, CMD-1, CMD-4).
//! `anet help`, `--help`, the suggestion for a mistyped command and the
//! prompt read this one table, so no command exists without its help.

use std::fmt::Write;

pub struct CommandHelp {
    pub name: &'static str,
    pub purpose: &'static str,
    /// Each way to write the command, after `anet`.
    pub usage: &'static [&'static str],
    pub explanation: &'static str,
    /// Whether it runs in the prompt as it does in a shell (specs/0153,
    /// TCH-21). `serve`, `chat` and `help` have a form of their own there.
    pub in_prompt: bool,
}

const SITE_OPTIONS: &str = "\
Options of every command that asks the service:
  --as <person>     run as this person; the password is read from the terminal
  --home <dir>      the site's folder, instead of $ANET_HOME or your account's own
  --socket <path>   the service's socket or pipe, instead of the site's or $ANET_SOCKET";

pub const COMMANDS: &[CommandHelp] = &[
    CommandHelp {
        name: "pull",
        purpose: "download a model",
        usage: &["pull <model> [--no-drafter] [--no-projector]"],
        explanation: "\
<model> is a name from the release's catalog, such as qwen3:4b, or
hf.co/<owner>/<repository> for any other GGUF model. A repository with several
models takes a label: hf.co/<owner>/<repository>:Q8_0, or :<folder>/Q8_0 for a
model in a folder. The file is checked against its publisher's digest, then
checked again and signed by the service.
On a machine with no site, a personal one is set up first.
Some catalog models come with a drafter, a small second model that makes their
answers faster on this kind of machine. It is left out where there is no room.
A model that sees or hears brings its projector, the file it does that with.
  --no-drafter     leave the drafter out
  --no-projector   leave the projector out; the model then answers text only",
        in_prompt: true,
    },
    CommandHelp {
        name: "chat",
        purpose: "chat with a model, downloading it first if needed",
        usage: &["chat [model] [prompt] [--system <text>] [--max-tokens <n>] [--think]"],
        explanation: "\
Without a prompt it opens a conversation in the terminal. A prompt, or a
message piped in, is sent once and its answer printed. Without a model it
opens a prompt that takes every command and chooses a model at the first
message.
  --system <text>    the system prompt
  --max-tokens <n>   the longest answer
  --think            let a model that can think do so before it answers",
        in_prompt: false,
    },
    CommandHelp {
        name: "run",
        purpose: "the same as anet chat",
        usage: &["run <model> [prompt]"],
        explanation: "See anet help chat.",
        in_prompt: false,
    },
    CommandHelp {
        name: "code",
        purpose: "work with a coding agent on a model of this site",
        usage: &[
            "code",
            "code claude [model] [--context <n>] [-- <arguments for the agent>]",
            "code codex [model] [--context <n>] [-- <arguments for the agent>]",
            "code --prepare <model> [--context <n>]",
            "code --reset <model>",
        ],
        explanation: "\
Starts Claude Code or Codex, which you install from its maker, in this folder
and terminal. Its requests go to the model and none of its configuration files
is changed. Without a model it takes the largest one here that the agent can work
with; one that is not here is downloaded first. anet code alone lists the agents.
  --context <n>       the context in tokens, instead of the largest of 65536,
                      49152 and 32768 that fits the engine's memory; Codex
                      needs at least 49152
  --prepare <model>   an administrator's step on an enterprise site: gives the
                      model that context, so that others can start an agent
  --reset <model>     gives the model the site's own limits again",
        in_prompt: false,
    },
    CommandHelp {
        name: "list",
        purpose: "the models on this machine",
        usage: &["list"],
        explanation: "\
MEMORY is what a model takes when it is loaded with the site's settings.",
        in_prompt: true,
    },
    CommandHelp {
        name: "show",
        purpose: "what one model is",
        usage: &["show <model>"],
        explanation: "Its kind, family, size, quantization, context length and who signed it.",
        in_prompt: true,
    },
    CommandHelp {
        name: "ps",
        purpose: "the models loaded now",
        usage: &["ps"],
        explanation: "\
With the memory each takes, how long it has been idle and how many requests it
is answering.",
        in_prompt: true,
    },
    CommandHelp {
        name: "rm",
        purpose: "remove models from this machine",
        usage: &["rm <model>..."],
        explanation: "\
Removes every stored version of each model, unloading it first. A model that is
answering a request is refused.",
        in_prompt: true,
    },
    CommandHelp {
        name: "load",
        purpose: "load a model before its first message",
        usage: &["load <model>"],
        explanation: "\
Loads a model that is on this machine, as its first message would, and starts a
personal site's service first. A model that is not here is not downloaded:
anet pull brings it.",
        in_prompt: true,
    },
    CommandHelp {
        name: "stop",
        purpose: "unload a model, or stop the service",
        usage: &["stop <model>", "stop"],
        explanation: "\
With a model, frees its memory; the next message loads it again. Alone, stops a
personal site's service once the requests in progress are answered; the next
command that needs it starts it again. A system service is stopped with the
operating system's service manager.",
        in_prompt: true,
    },
    CommandHelp {
        name: "status",
        purpose: "the service, its memory and what is loaded",
        usage: &["status"],
        explanation: "It does not start a service that is not running.",
        in_prompt: true,
    },
    CommandHelp {
        name: "rerank",
        purpose: "score documents against a query",
        usage: &["rerank <query> <document>... [--model <reranker>]"],
        explanation: "\
Prints the documents best first. --model is needed only when the site holds
several rerankers.",
        in_prompt: true,
    },
    CommandHelp {
        name: "import",
        purpose: "add a model file you already have",
        usage: &[
            "import <model file> [--name <name>] [--version <n>] [--role explanation|embedding|reranking|micro-chat]\n              [--projector <mmproj gguf>] [--drafter <draft gguf>]",
            "import <signed bundle directory>",
            "import --from-ollama",
            "import <model.tflite|model.micro-trees> --for-board --ports <ports.json> --role <task> [--name <name>] [--version <n>]",
        ],
        explanation: "\
A GGUF file is checked and signed by the service. It takes the file's own name
and the next free version unless told otherwise, and a split model is named by
its first part. A directory is a bundle already signed by a key the site
trusts, and is sent as it is. --from-ollama copies every model of an Ollama
store on this machine. --for-board imports a task's model for a board.",
        in_prompt: true,
    },
    CommandHelp {
        name: "typed",
        purpose: "typed-decision models: import, list, load, unload",
        usage: &[
            "typed import <model directory> --name <name> --version <n> [--description <text>]",
            "typed list",
            "typed load <name>",
            "typed unload <name>",
        ],
        explanation: "\
The directory holds one .onnx graph, its weight files, tokenizer.json,
decision.json and, optionally, calibration.json; the service signs it with the
site key.",
        in_prompt: true,
    },
    CommandHelp {
        name: "board",
        purpose: "the device key a board's firmware is built with",
        usage: &["board key <file>"],
        explanation: "Writes the site's 32-byte device key to <file>.",
        in_prompt: true,
    },
    CommandHelp {
        name: "connect",
        purpose: "let models answer from a folder, a database or a program",
        usage: &[
            "connect <folder or database file> [--name <name>] [--for <who>]... [--may-change]",
            "connect <name> [--read <folder>]... [--for <who>]... -- <program> [arguments]",
        ],
        explanation: "\
Connects a folder of files or a SQLite database file, to read and, unless
you add --may-change, never to change. A model that can call tools then looks things up in it when a question
needs it, and nothing leaves this machine. It does so for `anet` and programs
that use an antinet library; `anet connections --for-apps on` adds other apps.
The connection is named after the folder or file unless --name gives a name.
It is yours alone unless --for names a person, a program or everyone; connecting
the same folder again with --for changes who may use it. Text, code and PDF
files are read; hidden files, links and every other kind are left out. PDFs are
read one after another once the folder is connected, and `anet connections`
shows how far that is. In a checkout a search passes over what
the .gitignore files name, such as build output; a file among them is still read
when a question names it, so the rules keep nothing from a model.

With --may-change a model can prepare a new file or an edit in the folder.
Nothing is changed until you have seen all of it in `anet changes` and said yes,
and `anet undo` takes it back. Databases cannot be changed yet.

What follows -- is a program of this computer that speaks the Model Context
Protocol over its input and output. It runs without the network and reads only
the files and folders named in its command or with --read. Only tools it marks
as reading are used. When the program or its tools change, nothing is asked of
it until `anet approve` shows you the change and you agree.",
        in_prompt: true,
    },
    CommandHelp {
        name: "connections",
        purpose: "the folders, databases and programs models answer from",
        usage: &["connections", "connections --for-apps <on|off>"],
        explanation: "\
Lists each connection, who may use it and whether it can be read now.
  --for-apps on   let the apps at http://127.0.0.1:11434 get answers from them
                  too. Programs in a sandbox or a container count as yours
                  there and could then ask about those files
  --for-apps off  keep them to `anet` and to programs that use an antinet
                  library, as on a new site",
        in_prompt: true,
    },
    CommandHelp {
        name: "disconnect",
        purpose: "stop models answering from a connection",
        usage: &["disconnect <name>"],
        explanation: "\
Forgets the connection and ends its program. The folder, database or program
itself stays as it is.",
        in_prompt: true,
    },
    CommandHelp {
        name: "changes",
        purpose: "see what a model wants to change, and decide",
        usage: &["changes"],
        explanation: "\
Shows each change that waits for you, whole, and asks whether to make it. Only y
or yes makes it; Enter declines it, and Ctrl-C leaves it for later. A change
that nobody decides on ends after 7 days. Without a terminal it only lists what
waits.",
        in_prompt: true,
    },
    CommandHelp {
        name: "undo",
        purpose: "take back a change you said yes to",
        usage: &["undo [number]"],
        explanation: "\
Lists the changes that were made; with a number it shows what taking that one
back would do, and asks. A change can be taken back for 30 days, while nothing
else has been written to the same file since.",
        in_prompt: true,
    },
    CommandHelp {
        name: "approve",
        purpose: "agree to a connected program that has changed",
        usage: &["approve <name> [--yes]"],
        explanation: "\
Starts the program, shows what is different from what you approved before, and
asks whether models may use it as it is now. --yes agrees without asking.",
        in_prompt: true,
    },
    CommandHelp {
        name: "editor",
        purpose: "open an address of this machine for code editors",
        usage: &["editor [model] [--port <port>] [--new-key]", "editor --off"],
        explanation: "\
Opens an address that answers programs of this computer which show its key,
and prints both, with what to enter in Continue, Zed, Tabby, Twinny, minuet and
llama.vscode for the model named, or for the one here that completes code. The
programs must also run as your account. Only the owner of a personal site can
open it, and it stays open when the service starts again.
  --port <port>   where on 127.0.0.1 it is, instead of 11435
  --new-key       make a new key; the one before stops working at once
  --off           close the address and forget its key",
        in_prompt: false,
    },
    CommandHelp {
        name: "person",
        purpose: "the people of an enterprise site",
        usage: &[
            "person add <name> [role]... --as <administrator>",
            "person role <name> <role>... --as <administrator>",
            "person list --as <administrator>",
            "person remove <name> --as <administrator>",
        ],
        explanation: "\
A role is one of three, and a person added without one is an operator:
  operator   chats, asks for decisions and acts on them
  engineer   also adds, loads and replaces models, but does not act on decisions
  admin      everything, people and settings included
`role` replaces the roles a person has, and several may be given. A site that
separates duties can use Observer, Supervisor, ConfigureAdmin and SecurityAdmin
as well.",
        in_prompt: true,
    },
    CommandHelp {
        name: "program",
        purpose: "the programs that may use an enterprise site",
        usage: &[
            "program add <name> [--account <computer account>] --as <administrator>",
            "program list --as <administrator>",
            "program remove <name> --as <administrator>",
        ],
        explanation: "\
A program is known by the computer account it runs as, yours unless --account
names another, so it needs no key or password. It may load models, chat,
embed and ask for decisions. The account must be able to open the service's socket, which for an
installed service on Linux means being in the group anet. Programs on other
machines, and programs that sign in with a key, are added with anet-access.",
        in_prompt: true,
    },
    CommandHelp {
        name: "setup",
        purpose: "set up a site",
        usage: &[
            "setup [--home <dir>]",
            "setup --enterprise [--admin <name>] [--home <dir>]",
        ],
        explanation: "\
A personal site needs no name or password: you sign in as your computer
account. anet pull and anet chat set one up on their own.
With --enterprise, the site has people with passwords and roles. It creates the
first administrator, who can do everything, or turns a personal site into an
enterprise one and keeps its models, and prints once the two keys the site's
auditor needs. anet person and anet program add everyone else.
The home is --home, else $ANET_HOME, else anet/site in the platform's data
folder, or ~/.anet where an older site already is.",
        in_prompt: true,
    },
    CommandHelp {
        name: "serve",
        purpose: "run the service in this terminal",
        usage: &[
            "serve [--home <dir> | --store <dir> --access <dir> --log-dir <dir> --site-key-file <file> [--records <dir>]]\n             [--vendor-keys <public key file>=<roles>]... [--socket <path>] [--socket-group <group>]\n             [--memory-mib <n>] [--threads <n>] [--worker <anet-worker file> [--worker-cgroup <dir>]]\n             [--listen <ip:port> --tls-certificate <pem chain> --tls-key <pem key> [--tls-client-authority <pem>] [--console <dir>]]\n             [--typed-runner <anet-typed file>] [--npu-card-worker <anet-npu-card file> --npu-card-cgroup <dir>]\n             [--lm-worker <anet-lm-worker file> --lm-cgroup <dir>]\n             [--npu-lm-worker <anet-npu-lm-worker file> --npu-lm-cgroup <dir>]\n             [--board-port <serial port>]",
        ],
        explanation: "\
Serves the site in the home until Ctrl-C or anet stop.
  --memory-mib              hold the models to this much memory, instead of a share
                            of the machine's, or of a container's limit where that
                            is lower (three quarters on a personal site, half on
                            any other)
  --threads                 the threads models may use, instead of all cores but
                            one; with a single core a personal site takes it, and
                            any other site needs --threads 1 to share it
  --vendor-keys             trust a vendor's key for the roles after `=`: role
                            names, prefixes such as detector-*, or * for all
  --socket-group            let one group's members open the socket (Unix)
  --worker, --worker-cgroup run language models in a worker process, capped under
                            a cgroup directory the site delegated (Linux)
  --listen, --tls-...       serve other machines over TLS, with the console
  --typed-runner            run typed-decision models with that executable
  --npu-card-worker         run models compiled for an NPU card (Linux)
  --lm-worker               run language models in OpenVINO IR on the site's
                            device setting: cpu, gpu or npu (Linux)
  --npu-lm-worker           run language models in the AMD NPU format (Linux)
  --board-port              the serial port of a board
With the folders given one by one, --records names the decision records;
without it the service holds no decision loop.",
        in_prompt: false,
    },
    CommandHelp {
        name: "service",
        purpose: "install or remove the system service",
        usage: &[
            "service install [--admin <name>] [--memory-mib <n>] [--threads <n>]\n              [--with-host-helper [--host-network nmcli|netplan --host-interface <name>...]\n               [--host-time] [--host-reboot] [--host-output <pin>...]]",
            "service uninstall",
        ],
        explanation: "\
Run as root (Administrator on Windows) from an unpacked signed release. It
installs that release, creates the account anet, sets up an enterprise site in
/var/lib/anet (%ProgramData%\\anet) and starts the service with its memory and
threads capped, at half the machine's memory, or half of a container's limit where
that is lower, unless --memory-mib says otherwise. It takes all cores but one; with
a single core it gives way to other software on Linux and needs --threads 1 on Windows.
Uninstalling keeps the site.",
        in_prompt: true,
    },
    CommandHelp {
        name: "update",
        purpose: "install a newer release, or go back one",
        usage: &["update <release folder>", "update rollback"],
        explanation: "\
The new release is checked against the release key. If it does not start, the
old one is put back.",
        in_prompt: true,
    },
    CommandHelp {
        name: "audit",
        purpose: "a personal site's auditor keys",
        usage: &["audit keys"],
        explanation: "Prints the two logs' initial keys, which anet-audit verify needs.",
        in_prompt: true,
    },
    CommandHelp {
        name: "version",
        purpose: "this build and its release key",
        usage: &["version"],
        explanation: "anet --version answers the same.",
        in_prompt: true,
    },
    CommandHelp {
        name: "help",
        purpose: "help on a command",
        usage: &["help", "help <command>", "help --all"],
        explanation: "anet <command> --help answers the same as anet help <command>.",
        in_prompt: false,
    },
];

/// The commands that ask no service, whose help leaves out its options.
const WITHOUT_SERVICE: [&str; 7] = [
    "setup", "serve", "service", "update", "audit", "version", "help",
];

/// Words people type for a command that has another name here.
const OTHER_WORDS: [(&str, &str); 10] = [
    ("ls", "list"),
    ("models", "list"),
    ("remove", "rm"),
    ("delete", "rm"),
    ("uninstall", "service"),
    ("download", "pull"),
    ("install", "pull"),
    ("unload", "stop"),
    ("info", "show"),
    ("start", "serve"),
];

pub fn command(name: &str) -> Option<&'static CommandHelp> {
    COMMANDS.iter().find(|command| command.name == name)
}

/// The names of the commands that run in the prompt.
pub fn prompt_commands() -> impl Iterator<Item = &'static str> {
    COMMANDS
        .iter()
        .filter(|command| command.in_prompt)
        .map(|command| command.name)
}

/// `anet help <command>`.
pub fn command_text(command: &CommandHelp) -> String {
    let mut text = usage_lines(command);
    let mut purpose = command.purpose.chars();
    if let Some(first) = purpose.next() {
        // Writing into a String cannot fail.
        let _ = write!(text, "\n{}{}.\n", first.to_uppercase(), purpose.as_str());
    }
    text.push_str(command.explanation);
    text.push('\n');
    if !WITHOUT_SERVICE.contains(&command.name) {
        text.push('\n');
        text.push_str(SITE_OPTIONS);
        text.push('\n');
    }
    text
}

fn usage_lines(command: &CommandHelp) -> String {
    let mut text = String::from("usage:\n");
    for usage in command.usage {
        text.push_str("  anet ");
        text.push_str(usage);
        text.push('\n');
    }
    text
}

/// `anet help --all`.
pub fn every_command_text() -> String {
    let mut text = String::from("usage:\n");
    let offered = COMMANDS
        .iter()
        .filter(|command| command.name != "code" || crate::code::is_offered());
    for command in offered {
        for usage in command.usage {
            text.push_str("  anet ");
            text.push_str(usage);
            text.push('\n');
        }
    }
    text.push_str("\nanet help <command> explains one command.\n\n");
    text.push_str(SITE_OPTIONS);
    text.push('\n');
    text
}

/// What is said of a word that names no command (CMD-4).
pub fn unknown_command(word: &str) -> String {
    match closest_command(word) {
        Some(close) => format!("there is no command {word:?}; did you mean `anet {close}`?"),
        None => format!("there is no command {word:?}"),
    }
}

fn closest_command(word: &str) -> Option<&'static str> {
    let word = word.to_ascii_lowercase();
    if let Some((_, meant)) = OTHER_WORDS.iter().find(|(other, _)| *other == word) {
        return Some(meant);
    }
    COMMANDS
        .iter()
        .map(|command| (edits_between(&word, command.name), command.name))
        .filter(|(edits, name)| *edits <= 2 && *edits < name.len().min(word.len()))
        .min_by_key(|(edits, _)| *edits)
        .map(|(_, name)| name)
}

/// The single-character edits between two words, a swap of neighbours
/// counting as one, since that is how most words are mistyped.
fn edits_between(from: &str, to: &str) -> usize {
    let from: Vec<char> = from.chars().collect();
    let to: Vec<char> = to.chars().collect();
    let mut table = vec![vec![0usize; to.len() + 1]; from.len() + 1];
    for (index, row) in table.iter_mut().enumerate() {
        row[0] = index;
    }
    for (index, cell) in table[0].iter_mut().enumerate() {
        *cell = index;
    }
    for i in 1..=from.len() {
        for j in 1..=to.len() {
            let substituted = table[i - 1][j - 1] + usize::from(from[i - 1] != to[j - 1]);
            let mut edits = substituted
                .min(table[i - 1][j] + 1)
                .min(table[i][j - 1] + 1);
            let swapped = i > 1 && j > 1 && from[i - 1] == to[j - 2] && from[i - 2] == to[j - 1];
            if swapped {
                edits = edits.min(table[i - 2][j - 2] + 1);
            }
            table[i][j] = edits;
        }
    }
    table[from.len()][to.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mistyped_command_is_answered_with_the_one_meant() {
        for (typed, meant) in [
            ("lst", "list"),
            ("ls", "list"),
            ("pul", "pull"),
            ("chta", "chat"),
            ("stauts", "status"),
            ("delete", "rm"),
            ("RM", "rm"),
        ] {
            assert_eq!(closest_command(typed), Some(meant), "{typed}");
        }
        for typed in ["quantise", "xx", ""] {
            assert_eq!(closest_command(typed), None, "{typed}");
        }
        assert_eq!(
            unknown_command("lst"),
            "there is no command \"lst\"; did you mean `anet list`?"
        );
    }

    #[test]
    fn every_command_is_named_once_and_explained() {
        for (index, command) in COMMANDS.iter().enumerate() {
            assert!(
                COMMANDS[index + 1..]
                    .iter()
                    .all(|other| other.name != command.name),
                "{}",
                command.name
            );
            let text = command_text(command);
            assert!(
                text.starts_with(&format!("usage:\n  anet {}", command.name)),
                "{text}"
            );
            assert!(!command.explanation.is_empty(), "{}", command.name);
            let is_listed = every_command_text().contains(command.usage[0]);
            assert!(is_listed, "{}", command.name);
        }
        for name in WITHOUT_SERVICE {
            assert!(command(name).is_some(), "{name}");
        }
        for (_, meant) in OTHER_WORDS {
            assert!(command(meant).is_some(), "{meant}");
        }
    }
}

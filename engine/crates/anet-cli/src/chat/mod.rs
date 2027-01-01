//! `anet chat <model>`, also `anet run <model>` (specs/0147, specs/0153):
//! one message from the command line or a pipe, or a conversation in the
//! terminal under the Antinet mark; and a bare `anet`, which opens the same
//! prompt and runs every command there.

mod added_connections;
pub(crate) mod commands;
mod conversation;
pub(crate) mod formatted;
mod input;
mod interrupts;
mod line;
mod printer;
mod session;
mod sources;
mod turn;

use crate::changes::is_at_a_terminal;
use crate::output::stdout_error;
use crate::screen::Output;
use crate::service_control::{connect_to_service, ensure_site};
use crate::{CliError, Options, pull};
use antinet::{Client, ConnectionNotOffered, Evidence};
use conversation::Conversation;
pub use interrupts::Interrupts;
use session::{Opening, Session};
use std::collections::BTreeSet;
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use turn::Reply;

pub use input::{PipedMessageError, TerminalInput, TypedLine};
pub use turn::keeps_the_connection;

enum Asking {
    /// `anet chat <model> <prompt>`.
    Prompt(String),
    /// A message piped on stdin (TCH-14).
    Piped(String),
    /// stdin is a terminal and no prompt was given (TCH-6).
    Conversation,
}

pub async fn chat(arguments: &[String]) -> Result<(), CliError> {
    chat_with(Options::parse(arguments)?).await
}

/// The conversation the screen opens for a person who gave it the
/// password once: the sign-in uses that password and asks for none
/// (specs/0199, TSC-40).
pub(crate) async fn chat_as(
    arguments: &[String],
    password: Option<std::sync::Arc<zeroize::Zeroizing<String>>>,
) -> Result<(), CliError> {
    let mut options = Options::parse(arguments)?;
    options.password_given = password;
    chat_with(options).await
}

async fn chat_with(options: Options) -> Result<(), CliError> {
    let (model_text, asking) = match options.positional.as_slice() {
        // The prompt that takes every command and chooses a model at the
        // first message (TCH-18; specs/0199, TSC-1).
        [] if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() => {
            return prompt().await;
        }
        [] => {
            return Err(CliError::Usage(
                "anet chat needs a model, such as qwen3:4b".to_string(),
            ));
        }
        [model] if std::io::stdin().is_terminal() => (model.clone(), Asking::Conversation),
        [model] => {
            // Read before any site, service or model is touched, so an empty
            // or oversized pipe costs nothing (TCH-14).
            let message = tokio::task::block_in_place(|| {
                input::read_piped_message(std::io::stdin().lock(), input::MAX_PIPED_BYTES)
            })?;
            (model.clone(), Asking::Piped(message))
        }
        [model, prompt] if prompt.trim().is_empty() => {
            return Err(CliError::Usage(format!("the prompt for {model} is empty")));
        }
        [model, prompt] => (model.clone(), Asking::Prompt(prompt.clone())),
        _ => {
            return Err(CliError::Usage(
                "anet chat takes a model and at most one prompt; put a prompt of several words in quotes"
                    .to_string(),
            ));
        }
    };
    ensure_site(&options).await?;
    let mut client = connect_to_service(&options).await?;
    // From here Ctrl-C belongs to the chat; before, it ends the command as
    // it always has, while a password may be read with echo off.
    let mut interrupts = Interrupts::listen().map_err(terminal_error("listen for Ctrl-C on"))?;
    let model = tokio::select! {
        biased;
        interrupted = interrupts.next() => {
            interrupted.map_err(terminal_error("listen for Ctrl-C on"))?;
            return Err(CliError::Interrupted);
        }
        model = pull::model_for_run(&mut client, &options, &model_text) => model?,
    };
    let served_by_a_board = served_by_a_board(&mut client, &model).await?;
    let mut session = Session {
        options: &options,
        client: Some(client),
        model: Some(model.clone()),
        served_by_a_board,
        cache_asked_for: None,
        conversation: Conversation::new(options.system.clone()),
        interrupts,
        output: Output::of_stdout(),
        site_ready: true,
        last_answer: None,
    };
    match asking {
        Asking::Prompt(message) | Asking::Piped(message) => {
            one_message(&mut session, &model, &message).await
        }
        Asking::Conversation => session.converse(Opening::Chat).await,
    }
}

/// A bare `anet` on a terminal: the screen, then the prompt, with nothing
/// touched until a message or a command needs it (TCH-18, TCH-22).
pub async fn prompt() -> Result<(), CliError> {
    let options = Options::parse(&[])?;
    let interrupts = Interrupts::listen().map_err(terminal_error("listen for Ctrl-C on"))?;
    let mut session = Session {
        options: &options,
        client: None,
        model: None,
        served_by_a_board: false,
        cache_asked_for: None,
        conversation: Conversation::new(None),
        interrupts,
        output: Output::of_stdout(),
        site_ready: false,
        last_answer: None,
    };
    session.converse(Opening::Prompt).await
}

/// One message and its answer, then the command ends (TCH-14, TCH-15).
async fn one_message(
    session: &mut Session<'_>,
    model: &str,
    message: &str,
) -> Result<(), CliError> {
    match session
        .ask(model, message, printer::INDENT_OF_ONE_ANSWER)
        .await?
    {
        Reply::Finished {
            answer,
            cut,
            reasoned,
            evidence,
            not_offered,
        } => {
            session.say_notes(&answer, cut, reasoned);
            session.say_cache_notice(model).await;
            say_sources(&evidence)?;
            say_not_offered(&not_offered)?;
            if changes_to_decide_on(&evidence).is_empty() {
                return Ok(());
            }
            let mut input = TerminalInput::start().map_err(terminal_error("read"))?;
            session.decide_on_changes(&evidence, &mut input).await
        }
        Reply::Stopped { .. } => Err(CliError::Interrupted),
        Reply::Failed(error) => Err(error),
    }
}

/// The changes an answer prepared, where the person can be asked about them
/// here.
fn changes_to_decide_on(evidence: &[Evidence]) -> Vec<u64> {
    if !is_at_a_terminal() {
        return Vec::new();
    }
    let numbers = evidence
        .iter()
        .filter_map(|call| call.change.as_ref()?.number);
    numbers.collect::<BTreeSet<u64>>().into_iter().collect()
}

/// The sources of an answer read from the site's connections, under it.
fn say_sources(evidence: &[Evidence]) -> Result<(), CliError> {
    match sources::sources_text(evidence) {
        Some(text) => write_out(&format!("\n{text}")),
        None => Ok(()),
    }
}

/// One line under an answer that could not read a connection, which says
/// which and why (specs/0201, WIC-4).
fn say_not_offered(not_offered: &[ConnectionNotOffered]) -> Result<(), CliError> {
    match sources::not_offered_text(not_offered) {
        Some(line) => write_out(&format!("\n{line}\n")),
        None => Ok(()),
    }
}

/// A model a board serves keeps its own conversation (specs/0073, DGW-6).
async fn served_by_a_board(client: &mut Client, model: &str) -> Result<bool, CliError> {
    let models = client.models().await?;
    Ok(models
        .iter()
        .any(|entry| entry["id"] == model && entry["role"] == "micro-chat"))
}

/// `text` dimmed, when escapes are allowed.
fn dim(text: &str, styled: bool) -> String {
    if styled {
        format!("\x1b[2m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

fn write_out(text: &str) -> Result<(), CliError> {
    let mut stdout = std::io::stdout().lock();
    stdout
        .write_all(text.as_bytes())
        .and_then(|()| stdout.flush())
        .map_err(stdout_error)
}

pub fn terminal_error(action: &'static str) -> impl FnOnce(std::io::Error) -> CliError {
    move |source| CliError::Io {
        action,
        path: PathBuf::from("the terminal"),
        source,
    }
}

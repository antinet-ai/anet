//! `anet chat <model>`, also `anet run <model>` (specs/0147, specs/0153):
//! one message from the command line or a pipe, or a conversation in the
//! terminal under the Antinet mark.

mod conversation;
mod input;
mod interrupts;
mod printer;

use crate::screen::{self, LiveLine, Output, ScreenFacts};
use crate::{CliError, Options, connect, pull};
use anet_client::{AnetError, ChatRequest, Client};
use conversation::{Command, Conversation};
use input::{TerminalInput, TypedLine};
use interrupts::Interrupts;
use printer::ReplyPrinter;
use std::io::{IsTerminal, Write};
use std::path::PathBuf;

pub use input::PipedMessageError;

const LIVE_LINE_LABEL: &str = "Working";

enum Asking {
    /// `anet chat <model> <prompt>`.
    Prompt(String),
    /// A message piped on stdin (TCH-14).
    Piped(String),
    /// stdin is a terminal and no prompt was given (TCH-6).
    Conversation,
}

pub async fn chat(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let (model_text, asking) = match options.positional.as_slice() {
        [] => return Err(CliError::Usage("the model name is required".to_string())),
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
    pull::ensure_ready(&options)?;
    let mut client = connect(&options).await?;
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
        model,
        served_by_a_board,
        conversation: Conversation::new(options.system.clone()),
        interrupts,
        output: Output::of_stdout(),
    };
    match asking {
        Asking::Prompt(message) | Asking::Piped(message) => session.one_message(&message).await,
        Asking::Conversation => session.converse().await,
    }
}

/// How one request ended.
enum Reply {
    Finished {
        answer: String,
        /// The model stopped at `max_tokens`, not by itself.
        cut: bool,
        reasoned: bool,
    },
    /// Ctrl-C: what had been shown so far.
    Stopped {
        answer: String,
    },
    Failed(CliError),
}

struct Session<'options> {
    options: &'options Options,
    /// `None` once a stopped or broken stream has ended the connection; the
    /// next request opens a new one.
    client: Option<Client>,
    model: String,
    /// A board finishes a stopped reply on its own and keeps it, so the
    /// conversation shown here can no longer continue the board's.
    served_by_a_board: bool,
    conversation: Conversation,
    interrupts: Interrupts,
    output: Output,
}

impl Session<'_> {
    /// One message and its answer, then the command ends (TCH-14, TCH-15).
    async fn one_message(&mut self, message: &str) -> Result<(), CliError> {
        match self.ask(message).await? {
            Reply::Finished {
                answer,
                cut,
                reasoned,
            } => {
                self.say_notes(&answer, cut, reasoned);
                Ok(())
            }
            Reply::Stopped { .. } => Err(CliError::Interrupted),
            Reply::Failed(error) => Err(error),
        }
    }

    /// The conversation: a prompt, a line, then a command or a turn, until
    /// `/bye` or the end of input (TCH-6, TCH-10 to TCH-13).
    async fn converse(&mut self) -> Result<(), CliError> {
        let facts = ScreenFacts {
            version: env!("CARGO_PKG_VERSION"),
            machine: screen::machine_line(),
        };
        let columns = self.output.terminal.then(screen::stdout_columns).flatten();
        let mut stdout = std::io::stdout().lock();
        screen::write_chat_header(
            &mut stdout,
            &facts,
            &self.model,
            columns,
            self.output.styled,
        )
        .map_err(stdout_error)?;
        drop(stdout);
        let mut input = TerminalInput::start().map_err(terminal_error("read"))?;
        let prompt = if self.output.styled {
            "\x1b[1m›\x1b[0m "
        } else {
            "› "
        };
        loop {
            write_out(prompt)?;
            let line = tokio::select! {
                biased;
                interrupted = self.interrupts.next() => {
                    interrupted.map_err(terminal_error("listen for Ctrl-C on"))?;
                    write_out(&format!("\n{}\n", conversation::how_to_end()))?;
                    continue;
                }
                line = input.next_line() => line.map_err(terminal_error("read"))?,
            };
            let text = match line {
                TypedLine::Ended => return write_out("\n"),
                TypedLine::TooLong => {
                    eprintln!(
                        "anet: that line is over {} MiB and was not sent; pipe long text through stdin instead",
                        input::MAX_LINE_BYTES >> 20
                    );
                    continue;
                }
                TypedLine::NotText => {
                    eprintln!("anet: that line is not UTF-8 text and was not sent");
                    continue;
                }
                TypedLine::Text(text) => text,
            };
            match conversation::parse_line(&text) {
                Command::Empty => {}
                Command::Bye => return Ok(()),
                Command::Help => write_out(&conversation::help_text())?,
                Command::Clear => {
                    self.conversation.clear();
                    write_out("Conversation cleared.\n")?;
                }
                Command::System(prompt) => {
                    self.conversation.set_system(prompt);
                    write_out(if prompt.is_empty() {
                        "System prompt removed.\n"
                    } else {
                        "System prompt set.\n"
                    })?;
                }
                Command::Unknown(word) => write_out(&format!(
                    "Unknown command {}; /help lists the commands.\n",
                    screen::printable(word)
                ))?,
                Command::Say(message) => self.turn(message).await?,
            }
        }
    }

    /// One message of the conversation. Only a broken terminal ends the
    /// chat; a failed request is said and the conversation goes on.
    async fn turn(&mut self, message: &str) -> Result<(), CliError> {
        match self.ask(message).await? {
            Reply::Finished {
                answer,
                cut,
                reasoned,
            } => {
                self.say_notes(&answer, cut, reasoned);
                self.conversation.keep(message, answer);
            }
            Reply::Stopped { answer } => {
                if self.served_by_a_board {
                    self.conversation.clear();
                    eprintln!(
                        "anet: the board finishes a stopped reply on its own, so the next message starts a new conversation"
                    );
                } else {
                    self.conversation.keep(message, answer);
                }
                self.interrupts
                    .forget_pending()
                    .await
                    .map_err(terminal_error("listen for Ctrl-C on"))?;
                // The stopped stream took the connection with it; open the
                // next one now, so a password is asked for here and not in
                // the middle of the next message.
                if self.options.person.is_some() {
                    eprintln!("anet: stopping the reply ended the session; log in again to go on");
                }
                match connect(self.options).await {
                    Ok(client) => self.client = Some(client),
                    Err(error) => eprintln!("anet: {error}"),
                }
            }
            Reply::Failed(error) => eprintln!("anet: {error}"),
        }
        write_out("\n")
    }

    /// The request for `message` with the conversation so far, its answer
    /// streamed to stdout. The conversation itself is left to the caller.
    async fn ask(&mut self, message: &str) -> Result<Reply, CliError> {
        let mut client = match self.client.take() {
            Some(client) => client,
            None => match connect(self.options).await {
                Ok(client) => client,
                Err(error) => return Ok(Reply::Failed(error)),
            },
        };
        let mut request = ChatRequest::new(&self.model, self.conversation.messages_with(message));
        request.max_tokens = self.options.max_tokens;
        request.chat_template_kwargs =
            Some([("enable_thinking".to_string(), self.options.think)].into());
        let live = if self.output.styled {
            Some(LiveLine::start(std::io::stdout(), LIVE_LINE_LABEL).map_err(stdout_error)?)
        } else {
            None
        };
        let mut printer =
            ReplyPrinter::new(std::io::stdout(), self.output, self.options.think, live);
        let reply = stream_reply(&mut client, &request, &mut printer, &mut self.interrupts).await;
        printer.finish().map_err(stdout_error)?;
        let reply = reply?;
        let connection_lost = match &reply {
            Reply::Stopped { .. } => true,
            Reply::Failed(CliError::Client(error)) => !keeps_the_connection(error),
            Reply::Failed(_) => true,
            Reply::Finished { .. } => false,
        };
        if !connection_lost {
            self.client = Some(client);
        }
        Ok(reply)
    }

    /// Why a finished reply may look wrong: cut at its token limit, or
    /// nothing but reasoning.
    fn say_notes(&self, answer: &str, cut: bool, reasoned: bool) {
        if cut {
            eprintln!("anet: the reply stopped at its token limit; --max-tokens raises it");
        }
        if answer.is_empty() {
            if reasoned && !self.options.think {
                eprintln!("anet: the reply held only reasoning, which is hidden; --think shows it");
            } else if !reasoned {
                eprintln!("anet: the model gave an empty reply");
            }
        }
    }
}

/// A model a board serves keeps its own conversation (specs/0073, DGW-6).
async fn served_by_a_board(client: &mut Client, model: &str) -> Result<bool, CliError> {
    let models = client.models().await?;
    Ok(models
        .iter()
        .any(|entry| entry["id"] == model && entry["role"] == "micro-chat"))
}

/// A refusal is answered in full and leaves the connection usable; any
/// other failure may have ended it.
fn keeps_the_connection(error: &AnetError) -> bool {
    matches!(error, AnetError::Refused { .. } | AnetError::Request(_))
}

/// The answer as it streams, until it ends, fails or Ctrl-C stops it.
/// Dropping the stream on Ctrl-C closes the request, and the service stops
/// generating for a caller that has gone.
async fn stream_reply<W: Write, L: Write + Send + 'static>(
    client: &mut Client,
    request: &ChatRequest,
    printer: &mut ReplyPrinter<W, L>,
    interrupts: &mut Interrupts,
) -> Result<Reply, CliError> {
    let mut stream = tokio::select! {
        biased;
        interrupted = interrupts.next() => {
            interrupted.map_err(terminal_error("listen for Ctrl-C on"))?;
            return Ok(Reply::Stopped { answer: String::new() });
        }
        stream = client.chat_stream(request) => match stream {
            Ok(stream) => stream,
            Err(error) => return Ok(Reply::Failed(error.into())),
        },
    };
    let mut answer = String::new();
    let mut cut = false;
    let mut reasoned = false;
    loop {
        let chunk = tokio::select! {
            biased;
            interrupted = interrupts.next() => {
                interrupted.map_err(terminal_error("listen for Ctrl-C on"))?;
                return Ok(Reply::Stopped { answer });
            }
            chunk = stream.next() => chunk,
        };
        let chunk = match chunk {
            None => {
                return Ok(Reply::Finished {
                    answer,
                    cut,
                    reasoned,
                });
            }
            Some(Err(error)) => return Ok(Reply::Failed(error.into())),
            Some(Ok(chunk)) => chunk,
        };
        for choice in chunk.choices {
            if let Some(reasoning) = choice.delta.reasoning_content {
                reasoned |= !reasoning.is_empty();
                printer.reasoning(&reasoning).map_err(stdout_error)?;
            }
            if let Some(content) = choice.delta.content {
                printer.answer(&content).map_err(stdout_error)?;
                answer.push_str(&content);
            }
            if choice.finish_reason.as_deref() == Some("length") {
                cut = true;
            }
        }
    }
}

fn write_out(text: &str) -> Result<(), CliError> {
    let mut stdout = std::io::stdout().lock();
    stdout
        .write_all(text.as_bytes())
        .and_then(|()| stdout.flush())
        .map_err(stdout_error)
}

fn stdout_error(source: std::io::Error) -> CliError {
    CliError::Io {
        action: "write to",
        path: PathBuf::from("stdout"),
        source,
    }
}

fn terminal_error(action: &'static str) -> impl FnOnce(std::io::Error) -> CliError {
    move |source| CliError::Io {
        action,
        path: PathBuf::from("the terminal"),
        source,
    }
}

//! One message and its streamed answer (TCH-7 to TCH-10, TCH-13, TCH-16).

use super::formatted::Look;
use super::input::TerminalInput;
use super::interrupts::Interrupts;
use super::printer::{INDENT_IN_A_CONVERSATION, ReplyPrinter, UNKNOWN_SIZE};
use super::session::Session;
use super::{
    changes_to_decide_on, say_not_offered, say_sources, stdout_error, terminal_error, write_out,
};
use crate::CliError;
use crate::change_question::AtTerminal;
use crate::changes::decide_on;
use crate::models::cache_notice;
use crate::screen::{self, Accent, LiveLine};
use antinet::{AntinetError, ChatRequest, Client, ConnectionNotOffered, Evidence};
use std::io::Write;

const LIVE_LINE_LABEL: &str = "Working";

/// How one request ended.
pub(super) enum Reply {
    Finished {
        answer: String,
        /// The model stopped at `max_tokens`, not by itself.
        cut: bool,
        reasoned: bool,
        evidence: Vec<Evidence>,
        /// The connections the answer could not read (specs/0201, WIC-4).
        not_offered: Vec<ConnectionNotOffered>,
    },
    /// Ctrl-C: what had been shown so far.
    Stopped {
        answer: String,
    },
    Failed(CliError),
}

impl Session<'_> {
    /// One message of the conversation to `model`. Only a broken terminal
    /// ends the chat; a failed request is said and the conversation goes on.
    pub(super) async fn turn(
        &mut self,
        model: &str,
        message: &str,
        input: &mut TerminalInput,
    ) -> Result<(), CliError> {
        // One empty line between the message and its answer (TSC-25).
        write_out("\n")?;
        match self.ask(model, message, INDENT_IN_A_CONVERSATION).await? {
            Reply::Finished {
                answer,
                cut,
                reasoned,
                evidence,
                not_offered,
            } => {
                self.say_notes(&answer, cut, reasoned);
                self.say_cache_notice(model).await;
                say_sources(&evidence)?;
                say_not_offered(&not_offered)?;
                self.last_answer = Some(answer.clone());
                self.conversation.keep(message, answer);
                self.decide_on_changes(&evidence, input).await?;
            }
            Reply::Stopped { answer } => {
                self.last_answer = Some(answer.clone());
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
                    let next = if self.options.password_given.is_some() {
                        "signing in again"
                    } else {
                        "log in again to go on"
                    };
                    eprintln!("anet: stopping the reply ended the session; {next}");
                }
                match self.take_client().await {
                    Ok(client) => self.client = Some(client),
                    Err(error) => eprintln!("anet: {error}"),
                }
            }
            Reply::Failed(error) => eprintln!("anet: {error}"),
        }
        write_out("\n\n")
    }

    /// Asks about each change the answer prepared, right below it (specs/0177,
    /// CHG-14). A failure is said, and the conversation goes on.
    pub(super) async fn decide_on_changes(
        &mut self,
        evidence: &[Evidence],
        input: &mut TerminalInput,
    ) -> Result<(), CliError> {
        let numbers = changes_to_decide_on(evidence);
        if numbers.is_empty() {
            return Ok(());
        }
        write_out("\n")?;
        let mut client = match self.take_client().await {
            Ok(client) => client,
            Err(error) => {
                eprintln!("anet: {error}");
                return Ok(());
            }
        };
        let mut person = AtTerminal {
            input,
            interrupts: &mut self.interrupts,
        };
        match decide_on(&mut client, &mut person, &numbers).await {
            Ok(()) => self.client = Some(client),
            Err(error @ CliError::Client(_)) => eprintln!("anet: {error}"),
            Err(error) => return Err(error),
        }
        Ok(())
    }

    /// The request for `message` with the conversation so far, its answer
    /// streamed to stdout. The conversation itself is left to the caller.
    pub(super) async fn ask(
        &mut self,
        model: &str,
        message: &str,
        indent: usize,
    ) -> Result<Reply, CliError> {
        let mut client = match self.take_client().await {
            Ok(client) => client,
            Err(error) => return Ok(Reply::Failed(error)),
        };
        let mut request = ChatRequest::new(model, self.conversation.messages_with(message));
        request.max_tokens = self.options.max_tokens;
        request.chat_template_kwargs =
            Some([("enable_thinking".to_string(), self.options.think)].into());
        let live = if self.output.styled {
            Some(
                LiveLine::start(std::io::stdout(), LIVE_LINE_LABEL, indent)
                    .map_err(stdout_error)?,
            )
        } else {
            None
        };
        let look = Look {
            styled: self.output.styled,
            accent: Accent::of_environment(),
        };
        let mut printer = ReplyPrinter::new(
            std::io::stdout(),
            self.output,
            look,
            indent,
            self.options.think,
            live,
            || screen::stdout_size().unwrap_or(UNKNOWN_SIZE),
        );
        let reply = stream_reply(&mut client, &request, &mut printer, &mut self.interrupts).await;
        printer.finish().map_err(stdout_error)?;
        let reply = reply?;
        let connection_lost = match &reply {
            Reply::Stopped { .. } => true,
            Reply::Failed(error) => !keeps_the_connection(error),
            Reply::Finished { .. } => false,
        };
        if !connection_lost {
            self.client = Some(client);
        }
        Ok(reply)
    }

    /// That the model was loaded with its cache in eight bits, once for a
    /// model after its first answer, when it is loaded (specs/0173, KVC-11).
    pub(super) async fn say_cache_notice(&mut self, model: &str) {
        if self.cache_asked_for.as_deref() == Some(model) {
            return;
        }
        let Some(client) = &mut self.client else {
            return;
        };
        match client.models().await {
            Ok(models) => {
                self.cache_asked_for = Some(model.to_string());
                if let Some(notice) = cache_notice(models.iter().find(|entry| entry["id"] == model))
                {
                    eprintln!("anet: {notice}");
                }
            }
            Err(error) => {
                let error = CliError::from(error);
                eprintln!("anet: {error}");
                if !keeps_the_connection(&error) {
                    self.client = None;
                }
            }
        }
    }

    /// Why a finished reply may look wrong: cut at its token limit, or
    /// nothing but reasoning.
    pub(super) fn say_notes(&self, answer: &str, cut: bool, reasoned: bool) {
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

/// A refusal, or an error found before anything was sent, leaves the
/// connection usable; any other failure may have ended it.
pub fn keeps_the_connection(error: &CliError) -> bool {
    matches!(
        error,
        CliError::Client(AntinetError::Refused { .. } | AntinetError::Request(_))
            | CliError::Usage(_)
            | CliError::Failed(_)
    )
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
    let mut evidence = Vec::new();
    let mut not_offered = Vec::new();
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
                    evidence,
                    not_offered,
                });
            }
            Some(Err(error)) => return Ok(Reply::Failed(error.into())),
            Some(Ok(chunk)) => chunk,
        };
        evidence.extend(chunk.evidence);
        not_offered.extend(chunk.connections_not_offered);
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

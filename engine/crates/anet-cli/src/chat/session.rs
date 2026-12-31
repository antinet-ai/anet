//! The prompt under the logo (TCH-6, TCH-18 to TCH-24): a line is read,
//! then sent as a message, run as a chat command, or run as an `anet`
//! command, until `/bye` or the end of input.

use super::commands::{self, ModelChoice};
use super::conversation::Conversation;
use super::formatted::{RESET, Style, escape_for};
use super::input::{self, TerminalInput, TypedLine};
use super::interrupts::Interrupts;
use super::line::{self, Command};
use super::turn::keeps_the_connection;
use super::{dim, stdout_error, terminal_error, write_out};
use crate::screen::{self, Accent, Output, ScreenFacts};
use crate::service_control::ensure_site;
use crate::{CliError, Options, connect, pull};
use antinet::Client;

/// The screen a conversation opens with.
pub(super) enum Opening {
    /// `anet chat <model>`: the model's name beside the logo.
    Chat,
    /// A bare `anet`: the first commands beside the logo (TCH-19).
    Prompt,
}

pub(super) struct Session<'options> {
    pub(super) options: &'options Options,
    /// `None` once a stopped or broken stream has ended the connection, and
    /// in a bare `anet` until something needs the service; the next request
    /// opens one.
    pub(super) client: Option<Client>,
    /// `None` in a bare `anet` until a model is chosen (TCH-20).
    pub(super) model: Option<String>,
    /// A board finishes a stopped reply on its own and keeps it, so the
    /// conversation shown here can no longer continue the board's (TCH-16).
    pub(super) served_by_a_board: bool,
    /// The model whose cache the person was told of, or needed no word on
    /// (specs/0173, KVC-11).
    pub(super) cache_asked_for: Option<String>,
    pub(super) conversation: Conversation,
    pub(super) interrupts: Interrupts,
    pub(super) output: Output,
    /// The site was found or made and its service started (specs/0147,
    /// TWI-1). A bare `anet` does that only when a message or a command
    /// first needs the service, so its screen never waits (TCH-22).
    pub(super) site_ready: bool,
    /// The last answer as the service sent it, for `/raw` (specs/0199,
    /// TSC-31); a stopped answer as far as it came.
    pub(super) last_answer: Option<String>,
}

impl Session<'_> {
    pub(super) async fn converse(&mut self, opening: Opening) -> Result<(), CliError> {
        let accent = Accent::of_environment();
        let columns = self.output.terminal.then(screen::stdout_columns).flatten();
        let mut stdout = std::io::stdout().lock();
        let opened = match (&opening, &self.model) {
            (Opening::Chat, Some(model)) => {
                screen::write_chat_header(&mut stdout, model, columns, self.output.styled, accent)
            }
            _ => {
                let facts = ScreenFacts {
                    machine: screen::machine_line(),
                };
                screen::write_prompt_screen(&mut stdout, &facts, columns, self.output.styled)
            }
        };
        opened.map_err(stdout_error)?;
        drop(stdout);
        let mut input = TerminalInput::start().map_err(terminal_error("read"))?;
        // The mark in the accent, then bold left on: the terminal itself
        // echoes what is typed, so the message stands in bold (TSC-25).
        let prompt = if self.output.styled {
            let mark = escape_for(
                Style {
                    bold: true,
                    accent: true,
                    ..Style::PLAIN
                },
                accent,
            );
            let bold = escape_for(Style::BOLD, accent);
            format!("  {mark}›{RESET} {bold}")
        } else {
            "  › ".to_string()
        };
        let end_of_typing = if self.output.styled { RESET } else { "" };
        loop {
            write_out(&prompt)?;
            let typed = tokio::select! {
                biased;
                interrupted = self.interrupts.next() => {
                    interrupted.map_err(terminal_error("listen for Ctrl-C on"))?;
                    write_out(&format!("{end_of_typing}\n{}\n", line::how_to_end()))?;
                    continue;
                }
                typed = input.next_line() => typed.map_err(terminal_error("read"))?,
            };
            write_out(end_of_typing)?;
            let text = match typed {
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
            match line::parse_line(&text) {
                Command::Empty => {}
                Command::Bye => return Ok(()),
                Command::Help => write_out(&line::help_text())?,
                Command::Raw => match &self.last_answer {
                    Some(answer) => {
                        write_out(&format!("{}\n", screen::printable(answer).trim_end()))?
                    }
                    None => write_out("No answer yet.\n")?,
                },
                Command::Clear => {
                    self.last_answer = None;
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
                Command::Model(name) => self.switch_model(name).await?,
                Command::Models => self.list_models().await?,
                Command::Serve(options) => self.serve(options).await?,
                Command::Run(arguments) => {
                    commands::run_anet_command(&arguments, self.options, &mut self.interrupts)
                        .await?
                }
                Command::Invalid(why) => eprintln!("anet: {why}"),
                Command::Unknown(word) => write_out(&format!(
                    "Unknown command {}; /help lists the commands.\n",
                    screen::printable(word)
                ))?,
                Command::Say(message) => {
                    if let Some(model) = self.model_for_message().await? {
                        self.turn(&model, message, &mut input).await?;
                    }
                }
            }
        }
    }

    /// The open connection, or a new one; in a bare `anet` the first one
    /// finds or makes the site and starts its service first (TCH-22).
    pub(super) async fn take_client(&mut self) -> Result<Client, CliError> {
        if let Some(client) = self.client.take() {
            return Ok(client);
        }
        if !self.site_ready {
            ensure_site(self.options).await?;
            self.site_ready = true;
        }
        connect(self.options).await
    }

    /// The chosen model, or the one chosen now and named in a dimmed line
    /// (TCH-20); `None`, with the reason said, when none can be.
    async fn model_for_message(&mut self) -> Result<Option<String>, CliError> {
        if let Some(model) = &self.model {
            return Ok(Some(model.clone()));
        }
        let mut client = match self.take_client().await {
            Ok(client) => client,
            Err(error) => {
                eprintln!("anet: {error}");
                return Ok(None);
            }
        };
        let looked_up = match client.status().await {
            Ok(status) => client.models().await.map(|models| (status, models)),
            Err(error) => Err(error),
        };
        let (status, models) = match looked_up {
            Ok(found) => found,
            Err(error) => {
                eprintln!("anet: {error}");
                return Ok(None);
            }
        };
        self.client = Some(client);
        match commands::choose_model(&status, &models) {
            ModelChoice::Chosen(model) => {
                self.served_by_a_board = models
                    .iter()
                    .any(|entry| entry["id"] == model.as_str() && entry["role"] == "micro-chat");
                write_out(&format!(
                    "{}\n",
                    dim(&screen::printable(&model), self.output.styled)
                ))?;
                self.model = Some(model.clone());
                Ok(Some(model))
            }
            ModelChoice::Several(names) => {
                write_out(&format!(
                    "Several chat models are here; choose one with /model <name>: {}.\n",
                    screen::printable(&names.join(", "))
                ))?;
                Ok(None)
            }
            ModelChoice::None => {
                write_out(
                    "No chat model is on this machine yet; /model qwen3:4b downloads one and chats with it.\n",
                )?;
                Ok(None)
            }
        }
    }

    /// `/model <name>`: resolved, pulled if missing, and chosen, with a new
    /// conversation that keeps the system prompt (TCH-21).
    async fn switch_model(&mut self, name: &str) -> Result<(), CliError> {
        if name.is_empty() || name.split_whitespace().count() > 1 {
            return write_out("Name one model: /model qwen3:4b\n");
        }
        let mut client = match self.take_client().await {
            Ok(client) => client,
            Err(error) => {
                eprintln!("anet: {error}");
                return Ok(());
            }
        };
        let resolved = tokio::select! {
            biased;
            interrupted = self.interrupts.next() => {
                interrupted.map_err(terminal_error("listen for Ctrl-C on"))?;
                None
            }
            resolved = pull::model_for_run(&mut client, self.options, name) => Some(resolved),
        };
        let model = match resolved {
            None => {
                // A pull cut off mid-transfer may leave the connection
                // unusable, so the next request opens a new one.
                eprintln!("\nanet: stopped");
                return self
                    .interrupts
                    .forget_pending()
                    .await
                    .map_err(terminal_error("listen for Ctrl-C on"));
            }
            Some(Err(error)) => {
                if keeps_the_connection(&error) {
                    self.client = Some(client);
                }
                eprintln!("anet: {error}");
                return Ok(());
            }
            Some(Ok(model)) => model,
        };
        let models = match client.models().await {
            Ok(models) => models,
            Err(error) => {
                eprintln!("anet: {error}");
                return Ok(());
            }
        };
        self.client = Some(client);
        self.served_by_a_board = models
            .iter()
            .any(|entry| entry["id"] == model.as_str() && entry["role"] == "micro-chat");
        self.conversation.clear();
        write_out(&format!(
            "Now chatting with {}.\n",
            screen::printable(&model)
        ))?;
        self.model = Some(model);
        Ok(())
    }

    /// `/models`: the store's chat models, the chosen one marked (TCH-21).
    async fn list_models(&mut self) -> Result<(), CliError> {
        let mut client = match self.take_client().await {
            Ok(client) => client,
            Err(error) => {
                eprintln!("anet: {error}");
                return Ok(());
            }
        };
        let models = client.models().await;
        self.client = Some(client);
        let names = match models {
            Ok(models) => commands::chat_model_names(&models),
            Err(error) => {
                eprintln!("anet: {error}");
                return Ok(());
            }
        };
        if names.is_empty() {
            return write_out(
                "No chat model is on this machine yet; /model qwen3:4b downloads one and chats with it.\n",
            );
        }
        let mut listed = String::new();
        for name in names {
            let chosen = self.model.as_deref() == Some(name.as_str());
            listed.push_str(&format!("  {}", screen::printable(&name)));
            if chosen {
                listed.push_str(&format!("  {}", dim("chatting", self.output.styled)));
            }
            listed.push('\n');
        }
        write_out(&listed)
    }

    /// `/serve`: the personal site's service runs and where it answers is
    /// said; a service with options holds a terminal of its own (TCH-24).
    async fn serve(&mut self, options: &str) -> Result<(), CliError> {
        if !options.is_empty() {
            return write_out(&format!(
                "A service with options runs until it is stopped; start it in a terminal of its own: anet serve {}\n",
                screen::printable(options)
            ));
        }
        match commands::serve_in_background(self.options).await {
            Ok(said) => {
                self.site_ready = true;
                write_out(&format!("{said}\n"))
            }
            Err(error) => {
                eprintln!("anet: {error}");
                Ok(())
            }
        }
    }
}

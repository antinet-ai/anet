//! `anet changes` and `anet undo` (specs/0177, CHG-14, CHG-25), and the same question right after
//! an answer in `anet run`.

use crate::change_question::{Answers, AtTerminal, Decision, show_and_ask};
use crate::chat::{Interrupts, TerminalInput, keeps_the_connection, terminal_error};
use crate::models::table;
use crate::output::print_line;
use crate::screen::printable;
use crate::service_control::ensure_own_service;
use crate::{CliError, Options, connect};
use anet_client::Client;
use chrono::{DateTime, Local};
use serde_json::Value;
use std::io::IsTerminal;

const WAITING: &str = "waiting";
const MADE: &str = "made";
const MADE_LONG_AGO: &str = "made_long_ago";
const MADE_IN_PART: &str = "made_in_part";
const UNFINISHED: &str = "unfinished";
const NO_TERMINAL: &str = "this needs your yes, and there is no terminal to ask in";

pub async fn changes(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    if !options.positional.is_empty() {
        return Err(CliError::Usage(
            "anet changes takes no number; it shows each waiting change in turn".to_string(),
        ));
    }
    ensure_own_service(&options).await?;
    let mut service = connect(&options).await?;
    let listed = service.changes().await?;
    for number in listed["damaged"].as_array().into_iter().flatten() {
        eprintln!("anet: stored change {number} does not open; it was damaged or altered");
    }
    let all = changes_in(&listed)?;
    for change in all.iter().filter(|change| change.state == MADE_IN_PART) {
        print_line(format!(
            "change {0} was made only in part; `anet undo {0}` shows it",
            change.number
        ))?;
    }
    for change in all.iter().filter(|change| change.state == UNFINISHED) {
        print_line(format!(
            "change {} to {} stopped half way; anet finishes it or takes it back as soon as it \
             can reach the place again",
            change.number, change.connection
        ))?;
    }
    let waiting: Vec<&ListedChange> = all
        .iter()
        .filter(|change| change.state == WAITING)
        .collect();
    if waiting.is_empty() {
        return print_line("no changes wait for your yes");
    }
    if !is_at_a_terminal() {
        return print_line(rows_of(&waiting, "PREPARED"));
    }
    let mut input = TerminalInput::start().map_err(terminal_error("read"))?;
    let mut interrupts = Interrupts::listen().map_err(terminal_error("listen for Ctrl-C on"))?;
    let mut person = AtTerminal {
        input: &mut input,
        interrupts: &mut interrupts,
    };
    let numbers: Vec<u64> = waiting.iter().map(|change| change.number).collect();
    decide_on(&mut service, &mut person, &numbers).await
}

/// Shows each of these waiting changes and does with it what the person says.
pub async fn decide_on(
    service: &mut Client,
    person: &mut impl Answers,
    numbers: &[u64],
) -> Result<(), CliError> {
    for (place, &number) in numbers.iter().enumerate() {
        if place > 0 {
            print_line("")?;
        }
        // A yes to an earlier one can have ended this one meanwhile.
        let shown = match service.change(number).await {
            Ok(shown) => shown,
            Err(error) => {
                say_or_stop(error.into())?;
                continue;
            }
        };
        let digest = text_in(&shown, "digest")?;
        let text = text_in(&shown, "text")?;
        let decided = match show_and_ask(person, text, "Make this change?").await? {
            Decision::Yes => service
                .approve_change(number, digest)
                .await
                .map(|_| format!("made change {number}; `anet undo {number}` takes it back")),
            Decision::No => service
                .decline_change(number, digest)
                .await
                .map(|_| format!("declined change {number}; nothing was changed")),
            Decision::Later => Ok(format!(
                "change {number} still waits; `anet changes` shows it again"
            )),
            Decision::Left => {
                return print_line(
                    "nothing more was decided; `anet changes` shows what still waits",
                );
            }
        };
        match decided {
            Ok(said) => print_line(said)?,
            Err(error) => say_or_stop(error.into())?,
        }
    }
    Ok(())
}

/// A refusal concerns one change only; anything else ends the command.
fn say_or_stop(error: CliError) -> Result<(), CliError> {
    if !keeps_the_connection(&error) {
        return Err(error);
    }
    eprintln!("anet: {}", printable(&error.to_string()));
    Ok(())
}

pub async fn undo(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let number = match options.positional.as_slice() {
        [] => None,
        [number] => Some(number.parse::<u64>().map_err(|_| {
            CliError::Usage(format!(
                "{number} is not the number of a change; `anet undo` lists those that were made"
            ))
        })?),
        _ => {
            return Err(CliError::Usage(
                "anet undo takes the number of one change; `anet undo` lists them".to_string(),
            ));
        }
    };
    ensure_own_service(&options).await?;
    let mut service = connect(&options).await?;
    match number {
        None => list_made(&mut service).await,
        Some(number) => take_back(&mut service, number).await,
    }
}

async fn list_made(service: &mut Client) -> Result<(), CliError> {
    let all = changes_in(&service.changes().await?)?;
    let made: Vec<&ListedChange> = all
        .iter()
        .filter(|change| [MADE, MADE_LONG_AGO, MADE_IN_PART].contains(&change.state.as_str()))
        .collect();
    if made.is_empty() {
        return print_line("no change was made that could be taken back");
    }
    print_line(rows_of(&made, "MADE"))
}

async fn take_back(service: &mut Client, number: u64) -> Result<(), CliError> {
    let shown = service.change_undo(number).await?;
    let text = text_in(&shown, "text")?;
    if shown["state"] == MADE_IN_PART {
        return print_line(printable(text));
    }
    if !is_at_a_terminal() {
        print_line(printable(text))?;
        return Err(CliError::Failed(NO_TERMINAL.to_string()));
    }
    let mut input = TerminalInput::start().map_err(terminal_error("read"))?;
    let mut interrupts = Interrupts::listen().map_err(terminal_error("listen for Ctrl-C on"))?;
    let mut person = AtTerminal {
        input: &mut input,
        interrupts: &mut interrupts,
    };
    match show_and_ask(&mut person, text, "Take this change back?").await? {
        Decision::Yes => {
            let digest = text_in(&shown, "digest")?;
            service.undo_change(number, digest).await?;
            print_line(format!("took change {number} back"))
        }
        Decision::No | Decision::Later | Decision::Left => {
            print_line(format!("change {number} stays as it was made"))
        }
    }
}

/// Whether a person can both see a change here and answer.
pub fn is_at_a_terminal() -> bool {
    std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

struct ListedChange {
    number: u64,
    connection: String,
    state: String,
    count: u64,
    at: DateTime<Local>,
}

fn changes_in(listed: &Value) -> Result<Vec<ListedChange>, CliError> {
    listed["data"]
        .as_array()
        .ok_or_else(|| unreadable("data"))?
        .iter()
        .map(|change| {
            let at = change["since"]
                .as_str()
                .or(change["prepared_at"].as_str())
                .and_then(|at| at.parse::<DateTime<Local>>().ok())
                .ok_or_else(|| unreadable("prepared_at"))?;
            Ok(ListedChange {
                number: change["number"]
                    .as_u64()
                    .ok_or_else(|| unreadable("number"))?,
                connection: printable(text_in(change, "connection")?).into_owned(),
                state: text_in(change, "state")?.to_string(),
                count: change["count"]
                    .as_u64()
                    .ok_or_else(|| unreadable("count"))?,
                at,
            })
        })
        .collect()
}

fn text_in<'answer>(answer: &'answer Value, field: &'static str) -> Result<&'answer str, CliError> {
    answer[field].as_str().ok_or_else(|| unreadable(field))
}

fn unreadable(field: &str) -> CliError {
    CliError::Failed(format!(
        "the service's answer about the changes has no readable {field}"
    ))
}

fn rows_of(changes: &[&ListedChange], time: &str) -> String {
    let rows: Vec<Vec<String>> = changes
        .iter()
        .map(|change| {
            let state = match change.state.as_str() {
                WAITING => "waits for your yes",
                MADE => "can be taken back",
                MADE_IN_PART => "made only in part",
                _ => "too long ago to take back",
            };
            vec![
                change.number.to_string(),
                change.connection.clone(),
                change.count.to_string(),
                change.at.format("%Y-%m-%d %H:%M").to_string(),
                state.to_string(),
            ]
        })
        .collect();
    table(&["NUMBER", "CONNECTION", "FILES", time, "STATE"], &rows)
}

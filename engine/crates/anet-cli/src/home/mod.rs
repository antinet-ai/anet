//! The screen a bare `anet` opens on a terminal (specs/0199): the machine,
//! every model here, what is loaded and what it takes, and what is
//! downloading, kept current, with every first action behind a key the
//! screen names. The conversation stays on the terminal's main screen and
//! is opened from here.

mod actions;
mod answers;
mod link;
mod pulls;
pub mod state;
mod terminal;
pub mod view;

use crate::chat::terminal_error;
use crate::screen::{self, Accent};
use crate::{CliError, Options};
use actions::{Actions, Session};
use state::{Event, Request, State, update};
use std::io::IsTerminal;
use terminal::{KeyReader, Screen};
use tokio::sync::mpsc::unbounded_channel;
use view::Paint;

pub use pulls::PROGRESS_STEPS_VARIABLE;

/// `anet` with no command, or with `--as <person>` alone on an enterprise
/// site (TSC-1, TSC-16). The password is asked for once, before the screen
/// takes the terminal.
pub async fn run(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    if !options.positional.is_empty() {
        return Err(CliError::Usage(
            "anet opens its screen with no command; `anet help` lists the commands".to_string(),
        ));
    }
    let password = match &options.person {
        Some(person) => {
            let password = anet_access::terminal::read_password(&format!("Password of {person}"))?;
            Some(zeroize::Zeroizing::new(password.as_str().to_string()))
        }
        None => None,
    };
    let session = Session::new(options, password);
    let paint = Paint {
        accent: Accent::of_environment(),
        colours: std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty()),
    };
    let on_terminal = terminal_error("draw on");
    let mut shown = Screen::enter().map_err(on_terminal)?;
    let outcome = show(&mut shown, &session, paint).await;
    let left = shown.leave().map_err(terminal_error("restore"));
    outcome.and(left)
}

/// Whether a bare `anet` opens the screen: both ends are a terminal.
pub fn is_at_a_terminal() -> bool {
    std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

async fn show(shown: &mut Screen, session: &Session, paint: Paint) -> Result<(), CliError> {
    let drawing = |error| terminal_error("draw on")(error);
    let (columns, rows) = shown.size().map_err(drawing)?;
    let mut state = State::new(
        screen::machine_line(),
        answers::catalog_models()?,
        columns,
        rows,
    );
    // Where the machine's memory cannot be read the catalog says that it
    // does not know what fits, and a pull then gives the reason.
    state.first_site_budget_bytes = crate::budget::memory_mib(None, true)
        .ok()
        .map(|mib| mib << 20);
    state.signed_in_as = session.options().person.clone();
    // The first frame comes from what the CLI knows by itself, before any
    // connection is made (TSC-2).
    shown.draw(&state, paint).map_err(drawing)?;
    #[cfg(debug_assertions)]
    if std::env::var_os("ANET_SCREEN_PANICS_AFTER_ITS_FIRST_FRAME").is_some() {
        panic!("the screen was asked to panic, to show that the terminal is given back");
    }

    let (events, mut arriving) = unbounded_channel::<Event>();
    let keys = KeyReader::start(events.clone()).map_err(terminal_error("read keys from"))?;
    let actions = Actions::start(session.clone(), events.clone());
    let mut ending = EndingSignals::listen().map_err(terminal_error("listen for signals on"))?;
    loop {
        let event = tokio::select! {
            biased;
            () = ending.next() => break,
            event = arriving.recv() => match event {
                Some(event) => event,
                None => break,
            },
        };
        let before = state.clone();
        let mut leaves = false;
        for request in update(&mut state, event) {
            match request {
                Request::Leave => leaves = true,
                Request::Chat(model) => {
                    // The signals of the conversation are its own.
                    drop(ending);
                    keys.pause();
                    shown.leave().map_err(terminal_error("restore"))?;
                    actions.pause_the_clock(true);
                    let chatted =
                        crate::chat::chat_as(&chat_arguments(session, &model), session.password())
                            .await;
                    actions.pause_the_clock(false);
                    state.seconds_without_a_key = 0;
                    if let Err(error) = chatted {
                        eprintln!("anet: {}", screen::printable(&error.to_string()));
                    }
                    shown.enter_again().map_err(drawing)?;
                    keys.resume();
                    ending =
                        EndingSignals::listen().map_err(terminal_error("listen for signals on"))?;
                    let (columns, rows) = shown.size().map_err(drawing)?;
                    state.columns = columns;
                    state.rows = rows;
                    shown.draw(&state, paint).map_err(drawing)?;
                    actions.send(Request::ListModels);
                }
                other => actions.send(other),
            }
        }
        if leaves {
            break;
        }
        // Nothing is written while what is shown stays the same (TSC-5).
        if state != before {
            shown.draw(&state, paint).map_err(drawing)?;
        }
    }
    actions.stop_every_pull();
    Ok(())
}

/// The conversation of specs/0153 for `model`, as the person who holds the
/// screen (TSC-10).
fn chat_arguments(session: &Session, model: &str) -> Vec<String> {
    let mut arguments = vec![model.to_string()];
    if let Some(person) = &session.options().person {
        arguments.extend(["--as".to_string(), person.clone()]);
    }
    arguments
}

/// The signals that end the process: the screen leaves on any of them, so
/// that the terminal is given back (TSC-18).
struct EndingSignals {
    #[cfg(unix)]
    signals: [tokio::signal::unix::Signal; 3],
}

impl EndingSignals {
    #[cfg(unix)]
    fn listen() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self {
            signals: [
                signal(SignalKind::interrupt())?,
                signal(SignalKind::terminate())?,
                signal(SignalKind::hangup())?,
            ],
        })
    }

    #[cfg(unix)]
    async fn next(&mut self) {
        let [interrupt, terminate, hangup] = &mut self.signals;
        tokio::select! {
            _ = interrupt.recv() => {}
            _ = terminate.recv() => {}
            _ = hangup.recv() => {}
        }
    }

    #[cfg(not(unix))]
    fn listen() -> std::io::Result<Self> {
        Ok(Self {})
    }

    #[cfg(not(unix))]
    async fn next(&mut self) {
        std::future::pending::<()>().await;
    }
}

//! A pull started from the screen (specs/0199, TSC-12): `anet pull` as a
//! process of its own, so that the pull has every check of the command
//! (specs/0147, 0178), goes on while the person moves through the screen,
//! and is stopped as Ctrl-C stops it there, keeping what arrived.

use super::actions::ended;
use super::state::{Event, Verb};
use crate::CliError;
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::process::Stdio;
use std::sync::{Arc, Mutex, PoisonError};
use tokio::sync::mpsc::UnboundedSender;

/// The switch that has `anet pull` write a line at each percent when the
/// screen runs it; see `screen::DownloadProgress`.
pub const PROGRESS_STEPS_VARIABLE: &str = "ANET_PROGRESS_STEPS";
const PERCENT_STEPS: &str = "100";

/// The pulls that run, by model, with the process of each.
#[derive(Clone, Default)]
pub struct RunningPulls(Arc<Mutex<HashMap<String, u32>>>);

impl RunningPulls {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, u32>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn stop(&self, model: &str) {
        if let Some(process) = self.lock().get(model) {
            interrupt(*process);
        }
    }

    /// Nothing is left running behind the screen.
    pub fn stop_all(&self) {
        for process in self.lock().values() {
            interrupt(*process);
        }
    }
}

/// What Ctrl-C sends. A process that has ended already needs no signal, so
/// a failure to send one is nothing to report.
#[cfg(unix)]
fn interrupt(process: u32) {
    let process = i32::try_from(process)
        .ok()
        .and_then(rustix::process::Pid::from_raw);
    if let Some(process) = process {
        let _ = rustix::process::kill_process(process, rustix::process::Signal::INT);
    }
}

/// Pulls from the screen are owed with the Windows release (TODO.md).
#[cfg(not(unix))]
fn interrupt(_process: u32) {}

/// Runs `anet pull <model>` as a process of its own and turns its progress
/// lines into the bar. The process is waited for on a thread that may
/// block, since the engine's packages keep the asynchronous runtime from
/// starting programs (`deny.toml`).
pub async fn run(model: String, events: UnboundedSender<Event>, pulls: RunningPulls) {
    let (pulled, heard, running) = (model.clone(), events.clone(), pulls.clone());
    let outcome =
        tokio::task::spawn_blocking(move || pull_in_a_process(&pulled, &heard, &running)).await;
    pulls.lock().remove(&model);
    let activity = match outcome {
        Ok(Ok(PullEnd::Stored)) => ended(Verb::Pull, &model, Ok(String::new())),
        Ok(Ok(PullEnd::Stopped)) => ended(Verb::StopPulling, &model, Ok(String::new())),
        Ok(Ok(PullEnd::Failed(reason))) => ended(Verb::Pull, &model, Err(CliError::Failed(reason))),
        Ok(Err(error)) => ended(Verb::Pull, &model, Err(error)),
        Err(error) => ended(
            Verb::Pull,
            &model,
            Err(CliError::Failed(format!(
                "the pull's thread failed: {error}"
            ))),
        ),
    };
    // The screen may be gone by now.
    let _ = events.send(Event::PullEnded { model, activity });
}

enum PullEnd {
    Stored,
    /// Ended by the interrupt the screen sent.
    Stopped,
    Failed(String),
}

/// The status `anet` ends with after Ctrl-C.
const INTERRUPTED_STATUS: i32 = 130;

fn pull_in_a_process(
    model: &str,
    events: &UnboundedSender<Event>,
    pulls: &RunningPulls,
) -> Result<PullEnd, CliError> {
    let failed = |action: &'static str| {
        move |source: std::io::Error| CliError::Io {
            action,
            path: std::path::PathBuf::from("anet pull"),
            source,
        }
    };
    let program = std::env::current_exe().map_err(failed("find the program of"))?;
    let mut child = std::process::Command::new(program)
        .args(["pull", model])
        .env(PROGRESS_STEPS_VARIABLE, PERCENT_STEPS)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(failed("start"))?;
    pulls.lock().insert(model.to_string(), child.id());
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| CliError::Failed("the pull's messages could not be read".to_string()))?;
    let mut last_message = String::new();
    for line in BufReader::new(stderr).lines() {
        let line = line.map_err(failed("read from"))?;
        match percent_in(&line) {
            Some(percent) => {
                // The screen may be gone; the pull is then stopped by it.
                let _ = events.send(Event::PullAdvanced {
                    model: model.to_string(),
                    percent,
                });
            }
            None => last_message = line,
        }
    }
    let status = child.wait().map_err(failed("wait for"))?;
    Ok(match status.code() {
        Some(0) => PullEnd::Stored,
        Some(INTERRUPTED_STATUS) | None => PullEnd::Stopped,
        Some(_) => PullEnd::Failed(
            last_message
                .strip_prefix("anet: ")
                .unwrap_or(&last_message)
                .to_string(),
        ),
    })
}

/// The percent of a progress line of `anet pull`:
/// `anet: pulling qwen3-4b   42%  1.0 GB / 2.5 GB`.
fn percent_in(line: &str) -> Option<u8> {
    let after_name = line.strip_prefix("anet: pulling ")?;
    let (before_percent, _) = after_name.split_once('%')?;
    before_percent.rsplit(' ').next()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_progress_line_gives_its_percent_and_any_other_line_none() {
        assert_eq!(
            percent_in("anet: pulling qwen3-4b   42%  1.0 GB / 2.5 GB"),
            Some(42)
        );
        assert_eq!(percent_in("anet: pulling m  100%  1 MB / 1 MB"), Some(100));
        assert_eq!(percent_in("anet: pulled qwen3-4b v1 (explanation)"), None);
        assert_eq!(
            percent_in("anet: the model does not fit: 50% too large"),
            None
        );
    }
}

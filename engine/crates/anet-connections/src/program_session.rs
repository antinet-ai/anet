//! A connected program while it runs (specs/0170, CNX-8, CNX-15): the processes that keep it, its
//! pipes and its private folder.

use crate::call::{CallError, CallLimits, CallResult, StopSignal};
use crate::connected_program::ProgramCap;
use crate::database_process::HelperProgram;
use crate::program_confinement::{ProgramStart, missing_here, needs_older_signal_rule};
use crate::program_dialogue::Dialogue;
use crate::program_files::readable_places;
use crate::program_keeper::{SOMETHING_SURVIVED, arguments_to_keep, new_lifeline};
use anet_trust::{ConnectedProgram, ProgramTool};
use serde_json::Value;
use std::fmt::Display;
use std::fs::Permissions;
use std::future::Future;
use std::io::{ErrorKind, PipeWriter, Write};
use std::mem::ManuallyDrop;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::PermissionsExt;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::net::unix::pipe;
use tokio::runtime::Runtime;

const MAX_LAST_WORDS_BYTES: usize = 4096;
const TIME_FOR_LAST_WORDS: Duration = Duration::from_millis(100);
/// The keeper itself gives up after ten seconds.
const TIME_TO_END: Duration = Duration::from_secs(15);

/// A program that runs. Dropping it ends the program and everything it
/// started.
pub(crate) struct ProgramSession {
    dialogue: Dialogue,
    runtime: OwnRuntime,
    keeper: RunningKeeper,
    last_words: LastWords,
}

impl ProgramSession {
    pub(crate) fn start(
        keeper: &HelperProgram,
        cap: Option<&ProgramCap>,
        program: &ConnectedProgram,
        stop: &StopSignal,
    ) -> Result<Self, StartFailure> {
        if let Some(missing) = missing_here() {
            return Err(CallError::CannotConfine(format!("it lacks {missing}")).into());
        }
        let refuses_every_signal = needs_older_signal_rule();
        if refuses_every_signal {
            tracing::warn!(
                "this system cannot keep signals inside a connected program's rules (Linux has \
                 that since 6.12), so the program is refused every signal, to its own children too"
            );
        }
        let scratch = tempfile::Builder::new()
            .prefix("anet-program-")
            .permissions(Permissions::from_mode(0o700))
            .tempdir()
            .map_err(|error| not_started(error.kind()))?;
        let (keepers_end, lifeline) = new_lifeline().map_err(not_started)?;
        let start = ProgramStart {
            command: program.command.clone(),
            readable: readable_places(&program.command, &program.readable).map_err(not_started)?,
            scratch: scratch.path().canonicalize().map_err(not_started)?,
            lifeline: keepers_end.as_raw_fd(),
            refuses_every_signal,
        };
        let mut command = match cap {
            Some(cap) => cap.command(&keeper.executable),
            None => Command::new(&keeper.executable),
        };
        let mut keeper = command
            .args(&keeper.arguments)
            .args(arguments_to_keep(&start).map_err(not_started)?)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(not_started)?;
        drop(keepers_end);
        let ends = (
            keeper.stdin.take(),
            keeper.stdout.take(),
            keeper.stderr.take(),
        );
        let keeper = RunningKeeper {
            process: keeper,
            lifeline: Some(lifeline),
            _scratch: scratch,
        };
        let (Some(input), Some(output), Some(errors)) = ends else {
            return Err(not_started("it has no input or output").into());
        };
        let runtime = OwnRuntime::new().map_err(not_started)?;
        let last_words = LastWords::default();
        let dialogue = {
            let _inside = runtime.0.enter();
            let input = pipe::Sender::from_owned_fd(OwnedFd::from(input)).map_err(not_started)?;
            let output =
                pipe::Receiver::from_owned_fd(OwnedFd::from(output)).map_err(not_started)?;
            let errors =
                pipe::Receiver::from_owned_fd(OwnedFd::from(errors)).map_err(not_started)?;
            runtime.0.spawn(last_words.clone().listen(errors));
            runtime.run(Dialogue::open(output, input, stop))
        };
        match dialogue {
            Ok(dialogue) => Ok(Self {
                dialogue,
                runtime,
                keeper,
                last_words,
            }),
            Err(error) => {
                // What the program wrote may still be on its way.
                runtime.run(async { tokio::time::sleep(TIME_FOR_LAST_WORDS).await });
                Err(StartFailure {
                    error,
                    last_words: last_words.last_line(),
                })
            }
        }
    }

    pub(crate) fn tools(&self, stop: &StopSignal) -> Result<Vec<ProgramTool>, CallError> {
        self.runtime.run(self.dialogue.tools(stop))
    }

    pub(crate) fn call(
        &self,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<CallResult, CallError> {
        self.runtime
            .run(self.dialogue.call(tool, arguments, limits))
    }

    /// Whether the program said, since this was last asked, that its tools
    /// are different ones.
    pub(crate) fn says_tools_changed(&self) -> bool {
        self.runtime.run(self.dialogue.says_tools_changed())
    }

    /// Has `says_tools_changed` say so again, for a change that could not be
    /// looked at.
    pub(crate) fn note_tools_changed(&self) {
        self.dialogue.note_tools_changed();
    }

    /// Whether the program can still be asked.
    pub(crate) fn has_ended(&mut self) -> bool {
        self.dialogue.has_ended() || !matches!(self.keeper.process.try_wait(), Ok(None))
    }

    pub(crate) fn last_words(&self) -> Option<String> {
        self.last_words.last_line()
    }
}

/// Why a program could not be started, and the last line it wrote for a
/// person to read, which is for its owner and for no model or log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartFailure {
    pub error: CallError,
    pub last_words: Option<String>,
}

impl From<CallError> for StartFailure {
    fn from(error: CallError) -> Self {
        Self {
            error,
            last_words: None,
        }
    }
}

fn not_started(reason: impl Display) -> CallError {
    CallError::ProgramNotStarted(reason.to_string())
}

/// The runtime of one program, which runs only while the program is asked.
struct OwnRuntime(ManuallyDrop<Runtime>);

impl OwnRuntime {
    fn new() -> std::io::Result<Self> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        Ok(Self(ManuallyDrop::new(runtime)))
    }

    /// The protocol's library logs whole messages, which hold what was asked
    /// and answered. Nothing it does here reaches a log.
    fn run<Outcome>(&self, work: impl Future<Output = Outcome>) -> Outcome {
        tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), || {
            self.0.block_on(work)
        })
    }
}

impl Drop for OwnRuntime {
    /// A service may drop its last program on a thread that runs futures,
    /// where a runtime's own drop panics.
    fn drop(&mut self) {
        // SAFETY: nothing uses the runtime after this.
        unsafe { ManuallyDrop::take(&mut self.0) }.shutdown_background();
    }
}

/// The keeper and the program's private folder, which goes last.
struct RunningKeeper {
    process: Child,
    /// Closes when the engine ends, however it does.
    lifeline: Option<PipeWriter>,
    _scratch: tempfile::TempDir,
}

impl Drop for RunningKeeper {
    /// Tells the keeper to end the program and waits until it has.
    fn drop(&mut self) {
        if let Some(mut lifeline) = self.lifeline.take()
            // A process of the engine's that was started at the same moment can hold the
            // lifeline open too, so its end alone would not always be seen.
            && let Err(error) = lifeline.write_all(b".")
            && error.kind() != ErrorKind::BrokenPipe
        {
            tracing::error!(%error, "a connected program's keeper could not be told to end it");
        }
        let deadline = Instant::now() + TIME_TO_END;
        loop {
            match self.process.try_wait() {
                Ok(Some(status)) => {
                    if status.code() == Some(i32::from(SOMETHING_SURVIVED)) {
                        tracing::error!("something a connected program started would not end");
                    }
                    return;
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Ok(None) => {
                    tracing::error!("the process that keeps a connected program did not end");
                    if let Err(error) = self.process.kill().and_then(|()| self.process.wait()) {
                        tracing::error!(%error, "it could not be ended either");
                    }
                    return;
                }
                Err(error) => {
                    tracing::error!(%error, "a connected program's end could not be awaited");
                    return;
                }
            }
        }
    }
}

/// The end of what a program wrote to its error output.
#[derive(Clone, Default)]
struct LastWords(Arc<Mutex<Vec<u8>>>);

impl LastWords {
    async fn listen(self, mut errors: impl AsyncRead + Unpin) {
        let mut piece = [0_u8; 1024];
        // Once the pipe fails or ends there is nothing more to hear.
        while let Ok(length @ 1..) = errors.read(&mut piece).await {
            let mut heard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            heard.extend_from_slice(&piece[..length]);
            let surplus = heard.len().saturating_sub(MAX_LAST_WORDS_BYTES);
            heard.drain(..surplus);
        }
    }

    fn last_line(&self) -> Option<String> {
        let heard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        String::from_utf8_lossy(&heard)
            .lines()
            .map(str::trim)
            .rfind(|line| !line.is_empty())
            .map(ToString::to_string)
    }
}

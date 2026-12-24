//! The programs a site is connected to (specs/0170, CNX-7, CNX-9, CNX-15): started on the first
//! call, held to what their owner approved, started once more when they die, and ended when
//! nothing has asked them for a while.

use crate::call::{CallError, CallLimits, CallResult, ConnectedTool, ProgramDeaths, StopSignal};
use crate::database_process::HelperProgram;
use crate::program_files::digests_of;
use crate::program_session::{ProgramSession, StartFailure};
use anet_trust::{ApprovedProgram, ConnectedProgram, Sha256Digest};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError, Weak};
use std::time::{Duration, Instant};

const IDLE_TIME: Duration = Duration::from_secs(5 * 60);
const TIME_BETWEEN_TRIES: Duration = Duration::from_millis(10);

/// The most one program may use, where a user's own service manager can hold
/// it to that. The installed service is capped as a whole, its programs with
/// it.
#[derive(Debug, Clone)]
pub struct ProgramCap {
    pub memory_bytes: u64,
    pub cpu_percent: u32,
}

impl ProgramCap {
    /// The command that starts `executable` in a control group of its own.
    /// The manager's command becomes the executable, so the caller's child
    /// is still the executable's process.
    pub(crate) fn command(&self, executable: &Path) -> Command {
        let mut command = Command::new("systemd-run");
        command
            .args(["--user", "--scope", "--quiet", "--collect"])
            .arg(format!("--property=MemoryMax={}", self.memory_bytes))
            .arg("--property=MemorySwapMax=0")
            .arg(format!("--property=CPUQuota={}%", self.cpu_percent))
            .arg("--")
            .arg(executable);
        command
    }

    /// Whether this account's service manager takes such a request now.
    pub fn is_possible(&self) -> bool {
        cfg!(target_os = "linux")
            && self
                .command(Path::new("/bin/true"))
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|status| status.success())
    }
}

/// Every program of a site, each running at most once.
#[derive(Debug)]
pub struct ConnectedPrograms {
    keeper: HelperProgram,
    cap: Option<ProgramCap>,
    idle_time: Duration,
    slots: Mutex<BTreeMap<Sha256Digest, Arc<ProgramSlot>>>,
}

impl ConnectedPrograms {
    /// `keeper` is the executable that calls `run_program_keeper`.
    pub fn new(keeper: HelperProgram, cap: Option<ProgramCap>) -> Self {
        Self {
            keeper,
            cap,
            idle_time: IDLE_TIME,
            slots: Mutex::default(),
        }
    }

    pub fn with_idle_time(self, idle_time: Duration) -> Self {
        Self { idle_time, ..self }
    }

    /// Starts a program once and answers what there is to approve of it. The
    /// files are read before the start, so that what ran is what is shown.
    pub fn look_at(
        &self,
        command: Vec<String>,
        readable: Vec<PathBuf>,
        stop: &StopSignal,
    ) -> Result<ConnectedProgram, StartFailure> {
        let files = digests_of(&command, stop).map_err(failed)?;
        let mut program = ConnectedProgram {
            command,
            readable,
            approved: ApprovedProgram {
                files,
                tools: Vec::new(),
            },
        };
        let session = ProgramSession::start(&self.keeper, self.cap.as_ref(), &program, stop)?;
        program.approved.tools = session.tools(stop).map_err(|error| StartFailure {
            error,
            last_words: session.last_words(),
        })?;
        Ok(program)
    }

    /// The program as it was approved. The same approval always gives the
    /// same running program.
    pub fn open(&self, program: &ConnectedProgram) -> Arc<ProgramSlot> {
        let digest = program.fingerprint();
        let mut slots = locked(&self.slots);
        let slot = slots.entry(digest).or_insert_with(|| {
            Arc::new(ProgramSlot {
                keeper: self.keeper.clone(),
                cap: self.cap.clone(),
                idle_time: self.idle_time,
                digest,
                program: program.clone(),
                running: Mutex::default(),
                is_idle_watched: AtomicBool::new(false),
                has_changed: AtomicBool::new(false),
                is_retired: Arc::default(),
            })
        });
        Arc::clone(slot)
    }

    /// Ends the program if it runs and forgets what was found out about it,
    /// because its owner has just approved it as it is or it is connected no more.
    pub fn forget(&self, program: &ConnectedProgram) {
        let earlier = locked(&self.slots).remove(&program.fingerprint());
        if let Some(earlier) = earlier {
            earlier.retire();
        }
    }

    /// Ends every program that is not one of `connected`: it was
    /// disconnected, or approved anew.
    pub fn keep_only<'programs>(
        &self,
        connected: impl IntoIterator<Item = &'programs ConnectedProgram>,
    ) {
        let connected: Vec<Sha256Digest> = connected
            .into_iter()
            .map(ConnectedProgram::fingerprint)
            .collect();
        let gone: Vec<Arc<ProgramSlot>> = {
            let mut slots = locked(&self.slots);
            let digests: Vec<Sha256Digest> = slots
                .keys()
                .filter(|digest| !connected.contains(digest))
                .copied()
                .collect();
            digests
                .iter()
                .filter_map(|digest| slots.remove(digest))
                .collect()
        };
        // Ending a program takes a moment, in which the others stay reachable.
        for slot in gone {
            slot.retire();
        }
    }
}

fn failed(error: CallError) -> StartFailure {
    StartFailure {
        error,
        last_words: None,
    }
}

fn locked<Held>(mutex: &Mutex<Held>) -> MutexGuard<'_, Held> {
    // What these locks guard is whole after every step.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One connected program, running or not.
pub struct ProgramSlot {
    keeper: HelperProgram,
    cap: Option<ProgramCap>,
    idle_time: Duration,
    digest: Sha256Digest,
    program: ConnectedProgram,
    running: Mutex<Option<Running>>,
    /// Whether a thread waits to end the program once it is idle. Changed
    /// only by who holds `running`.
    is_idle_watched: AtomicBool,
    /// Whether something was seen to be different from what was approved.
    has_changed: AtomicBool,
    /// Set once the program is connected no more or was approved anew, which
    /// ends its running call and lets no other begin.
    is_retired: Arc<AtomicBool>,
}

struct Running {
    session: ProgramSession,
    last_asked: Instant,
}

impl std::fmt::Debug for ProgramSlot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProgramSlot")
            .field("digest", &self.digest)
            .finish_non_exhaustive()
    }
}

impl ProgramSlot {
    pub fn program(&self) -> &ConnectedProgram {
        &self.program
    }

    /// Ends the program and its running call, and waits until it has ended.
    fn retire(&self) {
        self.is_retired.store(true, Ordering::Relaxed);
        *locked(&self.running) = None;
    }

    /// Whether it was found not to be what was approved. The program is then
    /// not started and no tool of it is called.
    pub fn has_changed(&self) -> bool {
        self.has_changed.load(Ordering::Relaxed)
    }

    pub fn tools(&self) -> Vec<ConnectedTool> {
        if self.has_changed() {
            return Vec::new();
        }
        self.program
            .approved
            .tools
            .iter()
            .filter(|tool| tool.says_it_only_reads)
            .map(|tool| ConnectedTool {
                name: tool.name.clone(),
                description: tool.description.clone(),
                parameters: tool.parameters.clone(),
            })
            .collect()
    }

    /// Whether the files the command names are still what was approved.
    pub fn check_files(&self, stop: &StopSignal) -> Result<(), CallError> {
        if self.has_changed() {
            return Err(CallError::ProgramChanged);
        }
        let now = digests_of(&self.program.command, stop)?;
        self.hold_to_approval(now == self.program.approved.files)
    }

    fn check_tools(&self, session: &ProgramSession, stop: &StopSignal) -> Result<(), CallError> {
        let now = session.tools(stop)?;
        self.hold_to_approval(now == self.program.approved.tools)
    }

    fn hold_to_approval(&self, is_as_approved: bool) -> Result<(), CallError> {
        if is_as_approved {
            return Ok(());
        }
        self.has_changed.store(true, Ordering::Relaxed);
        Err(CallError::ProgramChanged)
    }

    /// Starts the program where it does not run, which checks its files and
    /// its tools.
    pub(crate) fn check(self: &Arc<Self>, stop: &StopSignal) -> Result<(), CallError> {
        let stop = &stop.or_retired(&self.is_retired);
        let mut running = self.wait_for_turn(stop)?;
        self.running_session(&mut running, stop, &ProgramDeaths::default())
            .map(drop)
    }

    pub(crate) fn call(
        self: &Arc<Self>,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<CallResult, CallError> {
        if self.has_changed() {
            return Err(CallError::ProgramChanged);
        }
        if !self.tools().iter().any(|offered| offered.name == tool) {
            return Err(CallError::UnknownTool);
        }
        let limits = &CallLimits {
            stop: limits.stop.or_retired(&self.is_retired),
            ..limits.clone()
        };
        let mut running = self.wait_for_turn(&limits.stop)?;
        loop {
            limits.stop.check()?;
            if !limits.deaths.may_start(&self.digest) {
                *running = None;
                return Err(CallError::ProgramEnded);
            }
            let session = self.running_session(&mut running, &limits.stop, &limits.deaths);
            let has_started = session.is_ok();
            let outcome = session.and_then(|session| self.ask(session, tool, arguments, limits));
            if !has_started || matches!(outcome, Err(CallError::ProgramEnded)) {
                *running = None;
                limits.deaths.note(self.digest);
            }
            match &outcome {
                // A call only reads, so it can be made again.
                Err(CallError::ProgramEnded) => continue,
                // The program goes on with a call that nobody waits for, and cannot be told
                // reliably to leave it.
                Err(
                    CallError::TimedOut
                    | CallError::Stopped
                    | CallError::Disconnected
                    | CallError::ProgramChanged,
                ) => {
                    *running = None;
                }
                Ok(_) | Err(_) => {}
            }
            if let Some(running) = running.as_mut() {
                running.last_asked = Instant::now();
            }
            return outcome;
        }
    }

    /// Makes one call. A change of tools that the program announces before or
    /// with its answer keeps that answer from the model.
    fn ask(
        &self,
        session: &ProgramSession,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<CallResult, CallError> {
        self.check_announced_change(session, &limits.stop)?;
        let answer = session.call(tool, arguments, limits);
        let can_go_on = !matches!(
            answer,
            Err(CallError::ProgramEnded
                | CallError::TimedOut
                | CallError::Stopped
                | CallError::Disconnected)
        );
        if can_go_on {
            self.check_announced_change(session, &limits.stop)?;
        }
        answer
    }

    /// Compares the tools where the program said that they changed. Until
    /// they could be compared, the program is asked nothing else.
    fn check_announced_change(
        &self,
        session: &ProgramSession,
        stop: &StopSignal,
    ) -> Result<(), CallError> {
        if !session.says_tools_changed() {
            return Ok(());
        }
        self.check_tools(session, stop)
            .inspect_err(|_| session.note_tools_changed())
    }

    /// One call at a time is made to a program. A caller whose time is up
    /// does not wait for its turn.
    fn wait_for_turn(
        &self,
        stop: &StopSignal,
    ) -> Result<MutexGuard<'_, Option<Running>>, CallError> {
        loop {
            stop.check()?;
            match self.running.try_lock() {
                Ok(running) => return Ok(running),
                Err(TryLockError::Poisoned(poisoned)) => return Ok(poisoned.into_inner()),
                Err(TryLockError::WouldBlock) => std::thread::sleep(TIME_BETWEEN_TRIES),
            }
        }
    }

    fn running_session<'running>(
        self: &Arc<Self>,
        running: &'running mut Option<Running>,
        stop: &StopSignal,
        deaths: &ProgramDeaths,
    ) -> Result<&'running ProgramSession, CallError> {
        if running
            .as_mut()
            .is_some_and(|running| running.session.has_ended())
        {
            *running = None;
            deaths.note(self.digest);
            if !deaths.may_start(&self.digest) {
                return Err(CallError::ProgramEnded);
            }
        }
        if running.is_none() {
            self.check_files(stop)?;
            let session =
                ProgramSession::start(&self.keeper, self.cap.as_ref(), &self.program, stop)
                    .map_err(|failure| failure.error)?;
            self.check_tools(&session, stop)?;
            *running = Some(Running {
                session,
                last_asked: Instant::now(),
            });
            self.end_when_idle()?;
        }
        running
            .as_ref()
            .map(|running| &running.session)
            .ok_or(CallError::ProgramEnded)
    }

    /// Ends the program once nothing has asked it for the idle time. A
    /// program that was started again is watched by the thread it had.
    fn end_when_idle(self: &Arc<Self>) -> Result<(), CallError> {
        if self.is_idle_watched.swap(true, Ordering::Relaxed) {
            return Ok(());
        }
        let slot = Arc::downgrade(self);
        let idle_time = self.idle_time;
        std::thread::Builder::new()
            .name("anet idle program".to_string())
            .spawn(move || {
                let mut wait = idle_time;
                while !wait.is_zero() {
                    std::thread::sleep(wait);
                    wait = Weak::upgrade(&slot).map_or(Duration::ZERO, |slot| slot.end_if_idle());
                }
            })
            .map(drop)
            .map_err(|error| {
                self.is_idle_watched.store(false, Ordering::Relaxed);
                CallError::ProgramNotStarted(error.to_string())
            })
    }

    /// How long the program may still stay, which is nothing where it has
    /// ended.
    fn end_if_idle(&self) -> Duration {
        let mut running = locked(&self.running);
        let left = running.as_ref().map_or(Duration::ZERO, |running| {
            self.idle_time.saturating_sub(running.last_asked.elapsed())
        });
        if left.is_zero() {
            *running = None;
            self.is_idle_watched.store(false, Ordering::Relaxed);
        }
        left
    }
}

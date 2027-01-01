//! Measures what a model takes in a process of its own (specs/0191, MSR-8):
//! the service's program started again with one task, which reads a question
//! on its input, writes the answer and ends. A header the runtime does not
//! survive costs that process and nothing else.

use std::ffi::{OsStr, OsString};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, ExitCode, Stdio};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use anet_explain::EngineBudget;
use anet_explain::measure::{
    MeasureError, Measurement, Measurer, ProjectorMemory, ProjectorQuestion, ProjectorRefusal,
    Question, WeightsPlace, is_for_a_stored_model, measure, read_projector_answer, wire,
    write_projector_question,
};

/// The argument by which `anet` is started for this task and no other.
pub const MEASURE_COMMAND: &str = "measure-model";
/// The argument by which `anet` is started to set one projector up from its
/// header beside its model's (specs/0203, PRJ-2).
pub const PROJECTOR_COMMAND: &str = "measure-projector";

const LONGEST_RUN: Duration = Duration::from_secs(30);
/// How long a measurement waits for memory that others hold in passing.
const PATIENCE: Duration = Duration::from_secs(30);
/// The most one process may hold. The largest seen is 299 MiB.
const MOST_BYTES: u64 = 512 << 20;
/// The most address space one process may set aside. The runtime does so for
/// the largest graph a model could have and then writes to a small part of it,
/// so what the process holds is watched beside this.
#[cfg(any(target_os = "linux", target_os = "android"))]
const MOST_SET_ASIDE_BYTES: u64 = 8 * MOST_BYTES;
/// With less than this nothing is tried.
const LEAST_BYTES: u64 = 128 << 20;
const MOST_AT_ONCE: usize = 4;
/// How long a process may run although what it holds cannot be read.
#[cfg(not(windows))]
const UNWATCHED: Duration = Duration::from_millis(250);
const LOOK_EVERY: Duration = Duration::from_millis(5);
/// More than any answer: a context takes some hundred bytes of it.
const MOST_ANSWER_BYTES: u64 = 4 << 20;
const MOST_COMPLAINT_BYTES: u64 = 64 << 10;

/// What a program needs of its surroundings to start and to find the driver
/// of a card. Nothing else of the service's reaches it.
const KEPT_VARIABLES: &[&str] = &[
    "LD_LIBRARY_PATH",
    "SystemRoot",
    "windir",
    "PATH",
    // Which cards there are and in which order. A card has to have the same
    // number there as here.
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "ANET_VK_VISIBLE_DEVICES",
    "VK_DRIVER_FILES",
    "VK_ICD_FILENAMES",
];

/// The limits of one run, which a test may set lower.
#[derive(Clone, Copy, Debug)]
pub struct MeasuringLimits {
    pub longest_run: Duration,
    pub most_bytes: u64,
    /// How long a run waits for room in the budget.
    pub patience: Duration,
}

impl Default for MeasuringLimits {
    fn default() -> Self {
        Self {
            longest_run: LONGEST_RUN,
            most_bytes: MOST_BYTES,
            patience: PATIENCE,
        }
    }
}

/// Starts a process for each question, whose memory comes out of the
/// engine's budget while it runs (MSR-9).
pub struct MeasuringProcess {
    executable: PathBuf,
    arguments: Vec<OsString>,
    budget: Arc<EngineBudget>,
    limits: MeasuringLimits,
    running: Mutex<usize>,
    one_ended: Condvar,
}

impl MeasuringProcess {
    pub fn new(executable: PathBuf, arguments: Vec<OsString>, budget: Arc<EngineBudget>) -> Self {
        Self {
            executable,
            arguments,
            budget,
            limits: MeasuringLimits::default(),
            running: Mutex::new(0),
            one_ended: Condvar::new(),
        }
    }

    pub fn with_limits(self, limits: MeasuringLimits) -> Self {
        Self { limits, ..self }
    }

    fn take_a_turn(&self) -> Turn<'_> {
        let mut running = self.running.lock().unwrap_or_else(PoisonError::into_inner);
        while *running >= MOST_AT_ONCE {
            running = self
                .one_ended
                .wait(running)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *running += 1;
        Turn(self)
    }

    /// Starts the program for `task`, which is the argument it was given for
    /// measuring a model unless it is a projector's.
    fn start(&self, task: Task) -> std::io::Result<Child> {
        let kept = KEPT_VARIABLES
            .iter()
            .filter_map(|name| std::env::var_os(name).map(|value| (name, value)));
        // Starting the driver of a card can take many times as long as the
        // measurement.
        let processor_only = (task != Task::ModelOnACard).then_some(("ANET_PROCESSOR_ONLY", "1"));
        let arguments = self.arguments.iter().map(|argument| match task {
            Task::Projector if argument == MEASURE_COMMAND => OsStr::new(PROJECTOR_COMMAND),
            _ => argument.as_os_str(),
        });
        Command::new(&self.executable)
            .args(arguments)
            .env_clear()
            .envs(kept)
            .envs(processor_only)
            // The runtime starts a debugger where it stops itself.
            .env("ANET_NO_BACKTRACE", "1")
            .current_dir(std::env::temp_dir())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
    }
}

/// What a process is started for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Task {
    Model,
    ModelOnACard,
    /// A projector is opened on the processor wherever its model lies.
    Projector,
}

/// One of the few processes that may run at once.
struct Turn<'process>(&'process MeasuringProcess);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *self
            .0
            .running
            .lock()
            .unwrap_or_else(PoisonError::into_inner) -= 1;
        self.0.one_ended.notify_one();
    }
}

/// Ends the process when it is dropped, whatever it was doing.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        // Neither fails for a process that has ended by itself.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Measurer for MeasuringProcess {
    fn measure(&self, question: &Question) -> Result<Measurement, MeasureError> {
        let on_a_card = matches!(question.model.place, WeightsPlace::Gpu { .. });
        self.in_its_turn("Measuring a model", |most_bytes| {
            if on_a_card && is_for_a_stored_model() {
                // The driver runs in this process already, and takes up to 20
                // seconds to start in another one (specs/0191, MSR-8).
                return measure(question);
            }
            let task = if on_a_card {
                Task::ModelOnACard
            } else {
                Task::Model
            };
            let ask = |input: &mut ChildStdin| wire::write_question(input, question);
            let (answer, cause) = self.run(task, ask, most_bytes)?;
            wire::read_answer(&answer).map_err(|error| match (error, cause) {
                // Where the system holds the process to its limit, the
                // runtime takes that for a fault of the model.
                (MeasureError::Refused { .. }, Some(reason)) if is_want_of_memory(&reason) => {
                    MeasureError::HeldTooMuch(most_bytes)
                }
                (MeasureError::Refused { which, .. }, Some(reason)) => {
                    MeasureError::Refused { which, reason }
                }
                (error, _) => error,
            })
        })
    }

    fn set_up_projector(
        &self,
        question: &ProjectorQuestion,
    ) -> Result<Result<ProjectorMemory, ProjectorRefusal>, MeasureError> {
        self.in_its_turn("Judging a projector", |most_bytes| {
            let ask = |input: &mut ChildStdin| write_projector_question(input, question);
            let (answer, _) = self.run(Task::Projector, ask, most_bytes)?;
            match read_projector_answer(&answer).map_err(MeasureError::Ended)? {
                Err(ProjectorRefusal::Projector(reason)) if is_want_of_memory(&reason) => {
                    Err(MeasureError::HeldTooMuch(most_bytes))
                }
                answer => Ok(answer),
            }
        })
    }

    fn wait_for_room(&self, bytes: u64, longest: Duration) -> bool {
        self.budget.wait_for_room(bytes, longest)
    }
}

fn is_want_of_memory(reason: &str) -> bool {
    reason.contains("bad_alloc")
}

impl MeasuringProcess {
    /// Runs `ask` with the most it may hold, as one of the few at once and
    /// with its memory out of the engine's budget (MSR-9).
    fn in_its_turn<T>(
        &self,
        purpose: &'static str,
        ask: impl FnOnce(u64) -> Result<T, MeasureError>,
    ) -> Result<T, MeasureError> {
        let _turn = self.take_a_turn();
        let wanted_bytes = self.limits.most_bytes.min(self.budget.memory_bytes());
        // Most models take far less than the most one may hold.
        let most_bytes = wanted_bytes.min(self.budget.free_bytes().max(LEAST_BYTES));
        let _memory = self
            .budget
            .reserve_in_passing(most_bytes, purpose, self.limits.patience)
            .map_err(|refusal| MeasureError::NoRoom {
                needed_bytes: wanted_bytes,
                reason: refusal.to_string(),
            })?;
        ask(most_bytes).map_err(|error| match error {
            // It may also have ended itself for want of memory.
            MeasureError::HeldTooMuch(_) | MeasureError::Ended(_) if most_bytes < wanted_bytes => {
                MeasureError::NoRoom {
                    needed_bytes: wanted_bytes,
                    reason: format!("{most_bytes} bytes were not enough"),
                }
            }
            error => error,
        })
    }

    /// What the process for `task` wrote, and the first thing it complained
    /// of.
    fn run(
        &self,
        task: Task,
        ask: impl FnOnce(&mut ChildStdin) -> std::io::Result<()> + Send,
        most_bytes: u64,
    ) -> Result<(Vec<u8>, Option<String>), MeasureError> {
        let failed = |error: std::io::Error| MeasureError::Process(error.to_string());
        let mut process = Running(self.start(task).map_err(failed)?);
        #[cfg(windows)]
        let _cap = crate::worker::cap::apply(&process.0, most_bytes, None, None, "anet-measure")
            .map_err(|error| MeasureError::Process(error.to_string()))?;
        let mut input = process.0.stdin.take().ok_or_else(no_pipe)?;
        let mut output = process.0.stdout.take().ok_or_else(no_pipe)?;
        let mut complaints = process.0.stderr.take().ok_or_else(no_pipe)?;
        std::thread::scope(|scope| {
            // A process that ended early closes its input, and what it then
            // says or does not say is the answer.
            scope.spawn(move || {
                let _ = ask(&mut input);
            });
            let answer = scope.spawn(move || read_up_to(&mut output, MOST_ANSWER_BYTES));
            let complaints = scope.spawn(move || read_up_to(&mut complaints, MOST_COMPLAINT_BYTES));
            let ended = watch(&mut process.0, self.limits.longest_run, most_bytes);
            if ended.is_err() {
                // Closes the pipes the other threads wait on.
                let _ = process.0.kill();
            }
            let answer = answer.join().unwrap_or_default();
            let complaints = complaints.join().unwrap_or_default();
            let cause = first_complaint(&complaints);
            let status = ended?;
            if !status.success() {
                return Err(MeasureError::Ended(match cause {
                    Some(cause) => format!("{status}: {cause}"),
                    None => status.to_string(),
                }));
            }
            Ok((answer, cause))
        })
    }
}

fn no_pipe() -> MeasureError {
    MeasureError::Process("it was started without its pipes".to_string())
}

fn read_up_to(pipe: &mut impl Read, most_bytes: u64) -> Vec<u8> {
    let mut read = Vec::new();
    // A pipe that breaks ends the text where it broke.
    let _ = pipe.take(most_bytes).read_to_end(&mut read);
    // The rest is taken too, or the process would wait to write it.
    let _ = std::io::copy(pipe, &mut std::io::sink());
    read
}

/// The first thing the process said, which is the cause of what came after
/// it, without the part of the runtime that said it and without what a
/// terminal would act on.
fn first_complaint(text: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(text);
    let lines = || text.lines().map(str::trim).filter(|line| !line.is_empty());
    // What the runtime stops itself on says more than what it told before.
    let line = lines()
        .find(|line| line.contains("ANET_ASSERT("))
        .or_else(|| lines().next())?;
    let said = line
        .split_once(" module=")
        .map_or(line, |(said, _)| said)
        .trim_start_matches("error loading model: ");
    // Where the runtime stops itself it names its own source file first.
    let said = said
        .find("ANET_ASSERT(")
        .map_or(said, |start| &said[start..]);
    Some(said.chars().filter(|letter| !letter.is_control()).collect())
}

/// Waits for the process to end, and says why it may not go on where it
/// takes too long or holds too much.
fn watch(
    process: &mut Child,
    longest_run: Duration,
    most_bytes: u64,
) -> Result<std::process::ExitStatus, MeasureError> {
    let started = Instant::now();
    #[cfg(not(windows))]
    let mut unwatched_since: Option<Instant> = None;
    loop {
        match process.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) => {}
            Err(error) => return Err(MeasureError::Process(error.to_string())),
        }
        if started.elapsed() >= longest_run {
            return Err(MeasureError::TookTooLong(longest_run.as_secs()));
        }
        // On Windows a job holds it to its limit.
        #[cfg(not(windows))]
        match anet_host::private_memory_bytes_of(process.id()) {
            Ok(held) if held > most_bytes => return Err(MeasureError::HeldTooMuch(most_bytes)),
            Ok(_) => {}
            // It may have ended since, which the next look at it tells.
            Err(_) if unwatched_since.is_none() => unwatched_since = Some(Instant::now()),
            Err(error) if unwatched_since.is_some_and(|since| since.elapsed() > UNWATCHED) => {
                return Err(MeasureError::Process(format!(
                    "what it holds cannot be read: {error}"
                )));
            }
            Err(_) => {}
        }
        #[cfg(windows)]
        let _ = most_bytes;
        std::thread::sleep(LOOK_EVERY);
    }
}

/// Only what goes wrong, for the reason of a refusal.
fn say_only_what_goes_wrong() {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::ERROR)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_level(false)
        .with_target(false)
        .without_time()
        .init();
    anet_explain::send_runtime_logs_to_tracing();
}

fn ended(answered: std::io::Result<()>) -> ExitCode {
    match answered {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(std::io::stderr(), "{error}");
            ExitCode::FAILURE
        }
    }
}

/// The task of setting a projector up, in the process that was started for
/// it. The projector is set up on the processor, so the process is held to
/// the same limits as one that measures a model there.
pub fn run_projector_process() -> ExitCode {
    say_only_what_goes_wrong();
    let question = anet_explain::measure::read_projector_question(&mut std::io::stdin().lock());
    ended(question.and_then(|question| {
        #[cfg(unix)]
        end_after_the_longest_run()?;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        hold_to_the_limit()?;
        anet_explain::measure::write_projector_answer(&mut std::io::stdout().lock(), &question)
    }))
}

/// The task itself, in the process that was started for it.
pub fn run_measuring_process() -> ExitCode {
    say_only_what_goes_wrong();
    let answered = wire::read_question(&mut std::io::stdin().lock()).and_then(|question| {
        #[cfg(unix)]
        end_after_the_longest_run()?;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if matches!(question.model.place, WeightsPlace::Cpu { .. }) {
            hold_to_the_limit()?;
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _: WeightsPlace = question.model.place;
        wire::write_answer(&mut std::io::stdout().lock(), &question)
    });
    ended(answered)
}

/// Has the kernel end this process even where the service that would do so
/// is gone.
#[cfg(unix)]
fn end_after_the_longest_run() -> std::io::Result<()> {
    set_limit(libc::RLIMIT_CPU, LONGEST_RUN.as_secs())
}

/// The C library of Linux names the resources by a type of their own.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
type Resource = libc::__rlimit_resource_t;
#[cfg(all(unix, not(all(target_os = "linux", target_env = "gnu"))))]
type Resource = libc::c_int;

#[cfg(unix)]
fn set_limit(resource: Resource, most: libc::rlim_t) -> std::io::Result<()> {
    let limit = libc::rlimit {
        rlim_cur: most,
        rlim_max: most,
    };
    // SAFETY: the structure lives for the call, which only reads it.
    if unsafe { libc::setrlimit(resource, &limit) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Has the kernel refuse this process far more than any model needs. The
/// driver of a card sets aside more than that, so a process that asks one is
/// only watched.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn hold_to_the_limit() -> std::io::Result<()> {
    set_limit(libc::RLIMIT_DATA, MOST_SET_ASIDE_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cause_is_the_first_complaint_without_who_made_it() {
        let said = b"\nerror loading model: unknown model architecture: 'x' module=\"a::b\"\n\
            failed to load model module=\"a::c\"\n";
        assert_eq!(
            first_complaint(said).unwrap(),
            "unknown model architecture: 'x'"
        );
        assert_eq!(
            first_complaint(b"/build/a.cpp:12: ANET_ASSERT(x > 0) failed\n").unwrap(),
            "ANET_ASSERT(x > 0) failed"
        );
        assert_eq!(
            first_complaint(b"loader: model name: x\n/a.c:1: ANET_ASSERT(y) failed\n").unwrap(),
            "ANET_ASSERT(y) failed"
        );
        assert_eq!(first_complaint(b"\x1b[2Jgone\n").unwrap(), "[2Jgone");
        assert_eq!(first_complaint(b"\n \n"), None);
    }
}

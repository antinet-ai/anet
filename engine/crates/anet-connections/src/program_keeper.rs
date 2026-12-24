//! The process between the engine and a connected program (specs/0170, CNX-8, CNX-15). It starts
//! the program under the rules, and when the program ends or the engine is gone it ends all that
//! the program started, wherever that has moved to. Nothing is left behind even when the engine
//! ends without a word, because the keeper sees a pipe close that the engine alone holds.

use crate::program_confinement::ProgramStart;
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::io::{FdFlags, fcntl_setfd};
use rustix::process::{
    Pid, Signal, WaitOptions, kill_process, kill_process_group, setsid, waitpid,
};
#[cfg(target_os = "linux")]
use rustix::thread::{CapabilitySet, CapabilitySets, set_capabilities};
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, PipeReader, PipeWriter};
use std::os::fd::{BorrowedFd, RawFd};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

const KEEP: &str = "keep";
#[cfg(target_os = "linux")]
const START: &str = "start";
/// How the keeper ends where a process it had to end would not go.
pub(crate) const SOMETHING_SURVIVED: u8 = 86;
const TIME_BETWEEN_LOOKS: Timespec = Timespec {
    tv_sec: 0,
    tv_nsec: 50_000_000,
};
const TIME_TO_END_EVERYTHING: Duration = Duration::from_secs(10);

/// How many ended children the keeper takes note of before it looks at the
/// lifeline again, so that a program cannot keep it busy with them.
const MOST_CHILDREN_AT_A_LOOK: usize = 64;

/// The arguments that make this crate's helper executable keep a program.
pub(crate) fn arguments_to_keep(start: &ProgramStart) -> serde_json::Result<[OsString; 2]> {
    // A service manager that caps the program may put a variable's value in place of its name.
    let start = serde_json::to_string(start)?.replace('$', "\\u0024");
    Ok([KEEP.into(), start.into()])
}

/// The pipe that tells a keeper, once the engine writes to it or it closes,
/// that the engine wants the program ended or is gone. The keeper's end is inherited by what is started while it is
/// held, so it is dropped once the keeper runs.
pub(crate) fn new_lifeline() -> io::Result<(PipeReader, PipeWriter)> {
    let (keepers, engines) = io::pipe()?;
    fcntl_setfd(&keepers, FdFlags::empty())?;
    Ok((keepers, engines))
}

/// What the helper executable does for a connected program. The last two
/// arguments of the process say which part it plays and for what program;
/// those before them, if any, led it here.
pub fn run_program_keeper() -> ExitCode {
    match play_part() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("anet could not run the program: {error}");
            ExitCode::FAILURE
        }
    }
}

fn play_part() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    let [leading @ .., part, start] = arguments.as_slice() else {
        return Err("it was started without its two arguments".into());
    };
    let start: ProgramStart =
        serde_json::from_str(start.to_str().ok_or("its arguments are not text")?)?;
    match part.to_str() {
        Some(KEEP) => {
            // Another program's end of a pipe may have come along, which must not stay open here.
            close_all_but(&[start.lifeline])?;
            keep(&start, leading)
        }
        #[cfg(target_os = "linux")]
        Some(START) => {
            close_all_but(&[])?;
            Err(become_program(&start))
        }
        _ => Err("its first argument names no part it can play".into()),
    }
}

/// Closes every open file but the three standard ones and `kept`.
fn close_all_but(kept: &[RawFd]) -> io::Result<()> {
    let mut open: Vec<RawFd> = Vec::new();
    for entry in std::fs::read_dir("/dev/fd")? {
        let name = entry?.file_name();
        let number = name.to_str().and_then(|name| name.parse().ok());
        open.extend(
            number.filter(|number: &RawFd| *number > libc::STDERR_FILENO && !kept.contains(number)),
        );
    }
    for number in open {
        // SAFETY: this process has just started and uses none of these files. The call fails on
        // a number that was closed meanwhile, as that of the listing itself is.
        if unsafe { libc::close(number) } < 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::EBADF) {
                return Err(error);
            }
        }
    }
    Ok(())
}

fn keep(
    start: &ProgramStart,
    leading: &[OsString],
) -> Result<ExitCode, Box<dyn std::error::Error>> {
    // SAFETY: the number was given for this, and nothing closes it while this process runs.
    let lifeline = unsafe { BorrowedFd::borrow_raw(start.lifeline) };
    fcntl_setfd(lifeline, FdFlags::CLOEXEC)?;
    setsid()?;
    let mut family = Family::prepare(start)?;
    let mut command = family.command(start, leading)?;
    command
        .env_clear()
        .current_dir(&start.scratch)
        .process_group(0);
    for (name, value) in environment(start) {
        command.env(name, value);
    }
    let nothing = File::options().read(true).write(true).open("/dev/null")?;
    let program = command.spawn()?;
    drop(command);
    let program = Pid::from_child(&program);
    let watched = watch(program, lifeline, &nothing);
    // Whatever went wrong while it was watched, it is ended.
    let is_all_ended = end_everything(program, &mut family)?;
    watched?;
    Ok(if is_all_ended {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(SOMETHING_SURVIVED)
    })
}

/// Returns once the program has ended or the engine wants it to.
fn watch(program: Pid, lifeline: BorrowedFd<'_>, nothing: &File) -> io::Result<()> {
    // Only the program holds the pipes now, so the engine sees when it closes them.
    rustix::stdio::dup2_stdin(nothing)?;
    rustix::stdio::dup2_stdout(nothing)?;
    loop {
        if ended_child(Some(program))?.is_some() {
            return Ok(());
        }
        let time_to_wait = if take_note_of_ended_children(program)? {
            TIME_BETWEEN_LOOKS
        } else {
            Timespec::default()
        };
        if engine_has_left(lifeline, time_to_wait)? {
            return Ok(());
        }
    }
}

/// Says whether there is nothing left that could be ended.
fn end_everything(program: Pid, family: &mut Family) -> io::Result<bool> {
    let ended = end_group(program);
    let deadline = Instant::now() + TIME_TO_END_EVERYTHING;
    while family.end_members(program)? {
        if Instant::now() > deadline {
            return Ok(false);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    ended.map(|()| true)
}

/// Waits a moment and says whether the engine closed its end of the lifeline
/// or wrote to it. The program's own pipes would not do: a program can open
/// one of them a second time, and then it never closes.
fn engine_has_left(lifeline: BorrowedFd<'_>, time_to_wait: Timespec) -> io::Result<bool> {
    // macOS reports a closed pipe only to a caller that asks for it, although no system should
    // need to be asked.
    let mut ends = [PollFd::new(&lifeline, PollFlags::IN | PollFlags::HUP)];
    match poll(&mut ends, Some(&time_to_wait)) {
        Ok(_) => Ok(!ends[0].revents().is_empty()),
        Err(rustix::io::Errno::INTR) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

/// Lets the system forget children that ended, and says whether those were
/// all. The system keeps the program's own number, which is also its
/// group's, until its group has been ended.
fn take_note_of_ended_children(program: Pid) -> io::Result<bool> {
    for _ in 0..MOST_CHILDREN_AT_A_LOOK {
        match ended_child(None)? {
            None => return Ok(true),
            Some(child) if child == program => return Ok(false),
            Some(child) => {
                waitpid(Some(child), WaitOptions::NOHANG)?;
            }
        }
    }
    Ok(false)
}

/// The child `wanted`, or any without one, where it ended and was not taken
/// note of yet.
fn ended_child(wanted: Option<Pid>) -> io::Result<Option<Pid>> {
    let (which, number) = match wanted {
        Some(child) => (libc::P_PID, child.as_raw_nonzero().get().unsigned_abs()),
        None => (libc::P_ALL, 0),
    };
    // SAFETY: a value of this type may be all zeros, and the call writes no more than one.
    let (answer, child) = unsafe {
        let mut child: libc::siginfo_t = std::mem::zeroed();
        let only_look = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
        let answer = libc::waitid(which, number, &mut child, only_look);
        (answer, child.si_pid())
    };
    if answer < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(Pid::from_raw(child))
}

/// Ends the program and all that stayed in its group in one step, so that
/// nothing can be started meanwhile. Linux lets nothing leave the group.
fn end_group(program: Pid) -> io::Result<()> {
    match kill_process_group(program, Signal::KILL) {
        Ok(()) | Err(rustix::io::Errno::SRCH) => Ok(()),
        // What macOS answers when all of the group have ended already.
        Err(rustix::io::Errno::PERM) if cfg!(target_os = "macos") => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn end(process: Pid) -> io::Result<()> {
    match kill_process(process, Signal::KILL) {
        // It has ended already.
        Ok(()) | Err(rustix::io::Errno::SRCH) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Everything a program sees of the engine's surroundings.
fn environment(start: &ProgramStart) -> Vec<(&'static str, OsString)> {
    #[cfg(target_os = "macos")]
    const SYSTEM_PATH: &str = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";
    #[cfg(target_os = "linux")]
    const SYSTEM_PATH: &str = "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";
    let mut path = OsString::new();
    let own_folder = start.command.first().map(Path::new).and_then(Path::parent);
    if let Some(folder) = own_folder {
        path.push(folder);
        path.push(":");
    }
    path.push(SYSTEM_PATH);
    let scratch = |name| (name, start.scratch.as_os_str().to_owned());
    vec![
        scratch("HOME"),
        scratch("TMPDIR"),
        ("PATH", path),
        ("LANG", OsStr::new("C.UTF-8").to_owned()),
    ]
}

#[cfg(target_os = "linux")]
struct Family;

#[cfg(target_os = "linux")]
impl Family {
    /// Makes this process the parent of everything the program leaves
    /// behind.
    fn prepare(_start: &ProgramStart) -> io::Result<Self> {
        rustix::process::set_child_subreaper(Some(rustix::process::getpid()))?;
        Ok(Self)
    }

    /// The starter, which confines itself and then becomes the program.
    fn command(
        &self,
        start: &ProgramStart,
        leading: &[OsString],
    ) -> Result<Command, Box<dyn std::error::Error>> {
        // This names the running executable even after an update replaced its file.
        let mut command = Command::new("/proc/self/exe");
        command
            .args(leading)
            .arg(START)
            .arg(serde_json::to_string(start)?);
        Ok(command)
    }

    /// Ends every child. What a child leaves becomes a child of this process
    /// in turn, so nothing is left once there is none.
    fn end_members(&mut self, _program: Pid) -> io::Result<bool> {
        let own = std::process::id();
        for entry in std::fs::read_dir("/proc")? {
            let name = entry?.file_name();
            let Some(process) = name.to_str().and_then(|name| name.parse::<i32>().ok()) else {
                continue;
            };
            if parent_of(process) == Some(own)
                && let Some(process) = Pid::from_raw(process)
            {
                end(process)?;
            }
        }
        loop {
            match rustix::process::wait(WaitOptions::NOHANG) {
                Ok(Some(_)) | Err(rustix::io::Errno::INTR) => {}
                Ok(None) => return Ok(true),
                Err(rustix::io::Errno::CHILD) => return Ok(false),
                Err(error) => return Err(error.into()),
            }
        }
    }
}

/// `None` for a process that has ended meanwhile.
#[cfg(target_os = "linux")]
fn parent_of(process: i32) -> Option<u32> {
    let status = std::fs::read_to_string(format!("/proc/{process}/stat")).ok()?;
    // The name before it is the program's own choice and may hold anything.
    let after_name = &status[status.rfind(')')? + 1..];
    after_name.split_whitespace().nth(1)?.parse().ok()
}

#[cfg(target_os = "linux")]
fn become_program(start: &ProgramStart) -> Box<dyn std::error::Error> {
    let [program, arguments @ ..] = start.command.as_slice() else {
        return "there is no program to start".into();
    };
    // Where memory is short, the program goes first and its keeper stays to clean up.
    if let Err(error) = std::fs::write("/proc/self/oom_score_adj", "1000") {
        return error.into();
    }
    if let Err(error) = rustix::process::set_parent_process_death_signal(Some(Signal::KILL)) {
        return error.into();
    }
    // Where the engine runs as root, the program would hold rights that no rule below limits.
    let none = CapabilitySets {
        effective: CapabilitySet::empty(),
        permitted: CapabilitySet::empty(),
        inheritable: CapabilitySet::empty(),
    };
    if let Err(error) = set_capabilities(None, none) {
        return error.into();
    }
    if let Err(error) = crate::program_confinement::confine_this_process(start) {
        return error;
    }
    Command::new(program).args(arguments).exec().into()
}

#[cfg(target_os = "macos")]
struct Family {
    mark: String,
    strangers: crate::program_confinement::Strangers,
}

#[cfg(target_os = "macos")]
impl Family {
    /// Names the rules after this process, so that no other keeper that runs
    /// has the same mark.
    fn prepare(_start: &ProgramStart) -> io::Result<Self> {
        Ok(Self {
            mark: format!("anet.program.{}", std::process::id()),
            strangers: crate::program_confinement::Strangers::new(),
        })
    }

    fn command(
        &self,
        start: &ProgramStart,
        _leading: &[OsString],
    ) -> Result<Command, Box<dyn std::error::Error>> {
        Ok(crate::program_confinement::confined_command(
            start, &self.mark,
        )?)
    }

    fn end_members(&mut self, program: Pid) -> io::Result<bool> {
        // It carries the mark only once the system has confined it, so it is waited for by name.
        let program_remains = matches!(waitpid(Some(program), WaitOptions::NOHANG), Ok(None));
        let found =
            crate::program_confinement::end_processes_marked(&self.mark, &mut self.strangers)?;
        Ok(program_remains || found)
    }
}

#[cfg(test)]
#[path = "program_keeper_tests.rs"]
mod tests;

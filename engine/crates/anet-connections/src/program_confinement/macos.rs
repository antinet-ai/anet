//! The rules a program is started under on macOS, and how all it started is found again
//! (specs/0170, CNX-8, CNX-15).

use super::ProgramStart;
use crate::program_keeper::end;
use rustix::process::Pid;
use std::collections::BTreeSet;
use std::ffi::{CString, OsString};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const SYSTEM_PROGRAM: &str = "/usr/bin/sandbox-exec";

/// Folders every program may read, where they exist: the system's, and those
/// that package managers fill for the whole machine.
const SYSTEM_PLACES: [&str; 30] = [
    "/bin",
    "/sbin",
    "/usr/bin",
    "/usr/lib",
    "/usr/libexec",
    "/usr/sbin",
    "/usr/share",
    "/usr/local/bin",
    "/usr/local/lib",
    "/usr/local/opt",
    "/usr/local/Cellar",
    "/usr/local/Frameworks",
    "/opt/homebrew/bin",
    "/opt/homebrew/lib",
    "/opt/homebrew/opt",
    "/opt/homebrew/share",
    "/opt/homebrew/Cellar",
    "/opt/homebrew/Frameworks",
    "/opt/homebrew/etc/openssl@3/openssl.cnf",
    "/usr/local/etc/openssl@3/openssl.cnf",
    "/nix/store",
    "/System/Library",
    "/System/Volumes/Preboot/Cryptexes",
    "/Library/Apple",
    "/Library/Developer/CommandLineTools",
    "/Library/Frameworks",
    "/private/etc/localtime",
    "/private/etc/ssl/openssl.cnf",
    "/private/var/db/timezone",
    "/private/var/select",
];

pub(crate) fn missing_here() -> Option<&'static str> {
    (!Path::new(SYSTEM_PROGRAM).exists()).then_some("the system's sandbox command")
}

pub(crate) fn needs_older_signal_rule() -> bool {
    false
}

/// The command that starts the program under the system's rules, and the
/// mark by which all it starts is found again.
pub(crate) fn confined_command(start: &ProgramStart, mark: &str) -> io::Result<Command> {
    let mut profile = String::from(include_str!("program_profile.sb"));
    let mut command = Command::new(SYSTEM_PROGRAM);
    command
        .arg("-D")
        .arg(parameter("MARK", Path::new(mark)))
        .arg("-D")
        .arg(parameter("SCRATCH", &start.scratch));
    let system = SYSTEM_PLACES.iter().map(PathBuf::from);
    let mut above = BTreeSet::new();
    for (index, place) in system
        .chain(start.readable.iter().cloned())
        .chain([start.scratch.clone()])
        .enumerate()
    {
        above.extend(place.ancestors().skip(1).map(Path::to_path_buf));
        if place == start.scratch || !place.exists() {
            continue;
        }
        let name = format!("PLACE_{index}");
        profile.push_str(&format!(
            "(allow file-read* process-exec* (subpath (param \"{name}\")))\n"
        ));
        command.arg("-D").arg(parameter(&name, &place));
    }
    // A program finds a file by asking about every folder above it.
    for (index, folder) in above.into_iter().enumerate() {
        let name = format!("ABOVE_{index}");
        profile.push_str(&format!(
            "(allow file-read-metadata (literal (param \"{name}\")))\n"
        ));
        command.arg("-D").arg(parameter(&name, &folder));
    }
    command.arg("-p").arg(profile).args(&start.command);
    Ok(command)
}

fn parameter(name: &str, value: &Path) -> OsString {
    let mut parameter = OsString::from(name);
    parameter.push("=");
    parameter.push(value);
    parameter
}

/// Processes that were seen not to be a program's. Without them, a look at
/// all processes takes only as long as those that are new.
pub(crate) struct Strangers {
    processes: BTreeSet<i32>,
    since: Instant,
    /// Those that had ended when they were looked at the last time and that
    /// the system had not forgotten yet.
    ended: BTreeSet<i32>,
}

impl Strangers {
    /// A process's number can come to be another's, so none is taken for a
    /// stranger for long.
    const REMEMBERED_FOR: Duration = Duration::from_millis(100);

    pub(crate) fn new() -> Self {
        Self {
            processes: BTreeSet::new(),
            since: Instant::now(),
            ended: BTreeSet::new(),
        }
    }

    fn forget_old(&mut self) {
        if self.since.elapsed() > Self::REMEMBERED_FOR {
            self.processes.clear();
            self.since = Instant::now();
        }
    }
}

/// Ends every process of this account that runs under the rules `mark`
/// names, and says whether there may be more. A process cannot leave them,
/// whatever group or parent it moves to. One that ended before it was looked
/// at may have been the program's and have started another that is not in the
/// list, so the next look decides.
pub(crate) fn end_processes_marked(mark: &str, strangers: &mut Strangers) -> io::Result<bool> {
    let mark = CString::new(mark)?;
    let another = CString::new("anet.program.of-nobody")?;
    strangers.forget_old();
    let mut may_be_more = false;
    let mut ended = BTreeSet::new();
    for process in all_processes()? {
        if strangers.processes.contains(&process) {
            continue;
        }
        // Asked again at the end, since a process can come under rules of its own meanwhile.
        let is_member = may_look_up(process, &mark)
            && !may_look_up(process, &another)
            && may_look_up(process, &mark);
        if is_member && let Some(process) = Pid::from_raw(process) {
            // At once, before it can start another and be gone.
            end(process)?;
            may_be_more = true;
        } else if is_running(process) {
            strangers.processes.insert(process);
        } else {
            may_be_more |= !strangers.ended.contains(&process);
            ended.insert(process);
        }
    }
    strangers.ended = ended;
    Ok(may_be_more)
}

/// Whether the process has not ended yet.
fn is_running(process: i32) -> bool {
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    // SAFETY: a value of this type may be all zeros, and the call writes no more than its size.
    let written = unsafe {
        let mut answer: libc::proc_bsdinfo = std::mem::zeroed();
        libc::proc_pidinfo(
            process,
            libc::PROC_PIDTBSDINFO,
            0,
            std::ptr::from_mut(&mut answer).cast(),
            size,
        )
    };
    written == size
}

fn all_processes() -> io::Result<Vec<i32>> {
    /// Room for processes that start between the two calls.
    const ROOM: usize = 256;
    // SAFETY: without a buffer the call only answers how many there are.
    let count = unsafe { libc::proc_listallpids(std::ptr::null_mut(), 0) };
    let mut processes =
        vec![0_i32; usize::try_from(count).map_err(|_| io::Error::last_os_error())? + ROOM];
    let bytes =
        i32::try_from(std::mem::size_of_val(processes.as_slice())).map_err(io::Error::other)?;
    // SAFETY: the buffer is as long as the call is told.
    let count = unsafe { libc::proc_listallpids(processes.as_mut_ptr().cast(), bytes) };
    processes.truncate(usize::try_from(count).map_err(|_| io::Error::last_os_error())?);
    processes.retain(|&process| process > 0);
    Ok(processes)
}

fn may_look_up(process: i32, service: &CString) -> bool {
    /// The next argument is a service's name, and the question is not to
    /// be reported as an attempt.
    const BY_SERVICE_NAME: libc::c_int = 2 | 0x4000_0000;
    unsafe extern "C" {
        fn sandbox_check(
            process: libc::pid_t,
            operation: *const libc::c_char,
            filter: libc::c_int,
            ...
        ) -> libc::c_int;
    }
    // SAFETY: both texts end in a zero byte and outlive the call.
    let answer = unsafe {
        sandbox_check(
            process,
            c"mach-lookup".as_ptr(),
            BY_SERVICE_NAME,
            service.as_ptr(),
        )
    };
    answer == 0
}

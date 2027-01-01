//! What a process that reads a connection may still do (specs/0170, CNX-8 and CNX-10): read the
//! files it is given, and nothing that reaches a socket, another process or another file.
//!
//! On macOS the system confines the process from its start, so the service sets the rules. On Linux
//! the process sets them on itself before it opens anything. Windows has no rules yet.

use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(target_os = "linux")]
pub(crate) use linux::confine_this_process;
#[cfg(all(test, target_os = "linux"))]
use linux::{F_SETOWN_EX, F_SETSIG, refuse_calls};

/// On these systems the rules are already in force when the process starts,
/// or there are none.
#[cfg(not(target_os = "linux"))]
pub(crate) fn confine_this_process(_readable_files: &[PathBuf]) -> io::Result<()> {
    Ok(())
}

/// Whether this system can keep a reader process from every file and socket
/// (specs/0200, FIL-9).
pub(crate) const CONFINES_A_READER: bool = cfg!(any(target_os = "linux", target_os = "macos"));

/// Takes every file and socket out of this process's reach, and says whether
/// the system did so. On macOS the system has done it before the process
/// started.
#[cfg(target_os = "linux")]
pub(crate) fn confine_a_reader_without_files() -> bool {
    linux::confine_without_files()
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn confine_a_reader_without_files() -> bool {
    CONFINES_A_READER
}

/// The command that starts `executable` with no more than `readable_files`
/// within its reach.
#[cfg(target_os = "macos")]
pub(crate) fn command_that_reads_only(
    executable: &Path,
    arguments: &[OsString],
    readable_files: &[PathBuf],
) -> io::Result<Command> {
    const SYSTEM_PROGRAM: &str = "/usr/bin/sandbox-exec";
    let executable = executable.canonicalize()?;
    let mut profile = String::from(include_str!("reader_profile.sb"));
    let mut command = Command::new(SYSTEM_PROGRAM);
    command.arg("-D").arg(parameter("PROGRAM", &executable));
    for (index, file) in readable_files.iter().enumerate() {
        let name = format!("FILE_{index}");
        profile.push_str(&format!(
            "(allow file-read* (literal (param \"{name}\")))\n"
        ));
        command.arg("-D").arg(parameter(&name, file));
    }
    command
        .arg("-p")
        .arg(profile)
        .arg(executable)
        .args(arguments);
    Ok(command)
}

#[cfg(target_os = "macos")]
fn parameter(name: &str, path: &Path) -> OsString {
    let mut parameter = OsString::from(name);
    parameter.push("=");
    parameter.push(path);
    parameter
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn command_that_reads_only(
    executable: &Path,
    arguments: &[OsString],
    _readable_files: &[PathBuf],
) -> io::Result<Command> {
    let mut command = Command::new(executable);
    command.args(arguments);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    Ok(command)
}

#[cfg(target_os = "linux")]
pub(crate) mod linux {
    use landlock::{
        ABI, Access, AccessFs, AccessNet, CompatLevel, Compatible, PathBeneath, PathFd, Ruleset,
        RulesetAttr, RulesetCreatedAttr, RulesetStatus, Scope,
    };
    use seccompiler::{
        BackendError, BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition,
        SeccompFilter, SeccompRule, TargetArch,
    };
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::io::ErrorKind;
    use std::path::PathBuf;

    /// The newest rules this was written for. An older system enforces those
    /// it knows.
    const NEWEST_RULES: ABI = ABI::V6;

    /// The calls that open a socket, start, signal or reach another program,
    /// or do so without asking for it by name. Signals are here although the
    /// file rules cover them, because systems before 6.12 leave that out.
    const REFUSED_CALLS: [i64; 18] = [
        libc::SYS_socket,
        libc::SYS_socketpair,
        libc::SYS_io_uring_setup,
        libc::SYS_io_uring_enter,
        libc::SYS_io_uring_register,
        libc::SYS_ptrace,
        libc::SYS_process_vm_readv,
        libc::SYS_process_vm_writev,
        libc::SYS_pidfd_getfd,
        libc::SYS_pidfd_send_signal,
        libc::SYS_kill,
        libc::SYS_tkill,
        libc::SYS_tgkill,
        libc::SYS_rt_sigqueueinfo,
        libc::SYS_rt_tgsigqueueinfo,
        libc::SYS_request_key,
        libc::SYS_execve,
        libc::SYS_execveat,
    ];

    /// The calls that change what is written about a file, its mode, owner,
    /// times and attributes, or that report what happens to it. The file
    /// rules cover none of them, wherever the file is.
    pub(crate) const CALLS_PAST_THE_FILE_RULES: &[i64] = &[
        libc::SYS_fchmod,
        libc::SYS_fchmodat,
        SYS_FCHMODAT2,
        libc::SYS_fchown,
        libc::SYS_fchownat,
        libc::SYS_utimensat,
        libc::SYS_setxattr,
        libc::SYS_lsetxattr,
        libc::SYS_fsetxattr,
        libc::SYS_removexattr,
        libc::SYS_lremovexattr,
        libc::SYS_fremovexattr,
        libc::SYS_inotify_init1,
        libc::SYS_inotify_add_watch,
        libc::SYS_fanotify_init,
        libc::SYS_fanotify_mark,
        SYS_SETXATTRAT,
        SYS_REMOVEXATTRAT,
        SYS_FILE_SETATTR,
        #[cfg(target_arch = "x86_64")]
        libc::SYS_chmod,
        #[cfg(target_arch = "x86_64")]
        libc::SYS_chown,
        #[cfg(target_arch = "x86_64")]
        libc::SYS_lchown,
        #[cfg(target_arch = "x86_64")]
        libc::SYS_utime,
        #[cfg(target_arch = "x86_64")]
        libc::SYS_utimes,
        #[cfg(target_arch = "x86_64")]
        libc::SYS_futimesat,
        #[cfg(target_arch = "x86_64")]
        libc::SYS_inotify_init,
    ];
    /// Calls and requests that the libc crate does not name everywhere.
    const SYS_FCHMODAT2: i64 = 452;
    const SYS_SETXATTRAT: i64 = 463;
    const SYS_REMOVEXATTRAT: i64 = 466;
    const SYS_FILE_SETATTR: i64 = 469;
    /// The requests by which `ioctl` changes a file's attributes, which a
    /// file opened for reading takes too.
    const ATTRIBUTE_REQUESTS: [u64; 4] = [0x4008_6602, 0x4004_6602, 0x4008_7602, 0x401c_5820];

    /// Commands of `fcntl` that the libc crate does not name.
    pub(crate) const F_SETSIG: i32 = 10;
    pub(crate) const F_SETOWN_EX: i32 = 15;
    /// What makes the system signal any process when something happens to a
    /// file, a pipe of this process's own included.
    const REFUSED_FILE_COMMANDS: [i32; 3] = [libc::F_SETOWN, F_SETOWN_EX, F_SETSIG];

    pub(crate) fn confine_this_process(readable_files: &[PathBuf]) -> Result<(), Box<dyn Error>> {
        limit_files(readable_files)?;
        refuse_calls()
    }

    /// As [`confine_this_process`] with no file, and whether the system has
    /// the file rules at all: a document is not read where it has none.
    pub(crate) fn confine_without_files() -> bool {
        matches!(limit_files(&[]), Ok(true)) && refuse_calls().is_ok()
    }

    /// Whether the system enforces the rules, or some of them.
    fn limit_files(readable_files: &[PathBuf]) -> Result<bool, Box<dyn Error>> {
        let mut rules = Ruleset::default()
            .set_compatibility(CompatLevel::BestEffort)
            .handle_access(AccessFs::from_all(NEWEST_RULES))?
            .handle_access(AccessNet::from_all(NEWEST_RULES))?
            .scope(Scope::from_all(NEWEST_RULES))?
            .create()?;
        for file in readable_files {
            match std::fs::metadata(file) {
                Ok(_) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            }
            rules = rules.add_rule(PathBeneath::new(PathFd::new(file)?, AccessFs::ReadFile))?;
        }
        let status = rules.restrict_self()?;
        Ok(status.ruleset != RulesetStatus::NotEnforced)
    }

    pub(crate) fn refuse_calls() -> Result<(), Box<dyn Error>> {
        refuse(
            &[&REFUSED_CALLS, CALLS_PAST_THE_FILE_RULES].concat(),
            vec![
                (libc::SYS_fcntl, refused_file_commands()?),
                (libc::SYS_ioctl, attribute_requests()?),
            ],
        )
    }

    pub(crate) fn attribute_requests() -> Result<Vec<SeccompRule>, BackendError> {
        const REQUEST_ARGUMENT: u8 = 1;
        ATTRIBUTE_REQUESTS
            .into_iter()
            .map(|request| where_argument(REQUEST_ARGUMENT, SeccompCmpOp::Eq, request))
            .collect()
    }

    /// The conditions under which each of some calls fails.
    pub(crate) type RulesOfCalls = Vec<(i64, Vec<SeccompRule>)>;

    /// Makes `calls` fail always and each of `rules` where one of its
    /// conditions holds, for this process and every one it starts.
    pub(crate) fn refuse(calls: &[i64], rules: RulesOfCalls) -> Result<(), Box<dyn Error>> {
        #[cfg(target_arch = "x86_64")]
        const ARCHITECTURE: TargetArch = TargetArch::x86_64;
        #[cfg(target_arch = "aarch64")]
        const ARCHITECTURE: TargetArch = TargetArch::aarch64;
        // An x86-64 system may also take every call under a second number, and ptrace, execve and
        // a few more under a third.
        #[cfg(target_arch = "x86_64")]
        const SECOND_NUMBER_BIT: i64 = 0x4000_0000;
        #[cfg(target_arch = "x86_64")]
        const THIRD_NUMBERS: [i64; 7] = [520, 521, 524, 536, 539, 540, 545];

        let mut refused: Vec<i64> = calls.to_vec();
        #[cfg(target_arch = "x86_64")]
        {
            refused.extend(THIRD_NUMBERS);
            let second_numbers: Vec<i64> = refused
                .iter()
                .map(|call| call | SECOND_NUMBER_BIT)
                .collect();
            refused.extend(second_numbers);
        }
        let mut refusals: BTreeMap<_, _> =
            refused.into_iter().map(|call| (call, Vec::new())).collect();
        for (call, conditions) in rules {
            #[cfg(target_arch = "x86_64")]
            refusals.insert(call | SECOND_NUMBER_BIT, conditions.clone());
            refusals.insert(call, conditions);
        }
        let filter: BpfProgram = SeccompFilter::new(
            refusals,
            SeccompAction::Allow,
            SeccompAction::Errno(libc::EPERM as u32),
            ARCHITECTURE,
        )?
        .try_into()?;
        seccompiler::apply_filter_all_threads(&filter)?;
        Ok(())
    }

    pub(crate) fn refused_file_commands() -> Result<Vec<SeccompRule>, BackendError> {
        const COMMAND_ARGUMENT: u8 = 1;
        REFUSED_FILE_COMMANDS
            .into_iter()
            .map(|command| where_argument(COMMAND_ARGUMENT, SeccompCmpOp::Eq, command as u64))
            .collect()
    }

    /// Holds where the lower half of one argument compares so to `value`,
    /// which is the whole of an argument the system reads as a number.
    pub(crate) fn where_argument(
        argument: u8,
        comparison: SeccompCmpOp,
        value: u64,
    ) -> Result<SeccompRule, BackendError> {
        SeccompRule::new(vec![SeccompCondition::new(
            argument,
            SeccompCmpArgLen::Dword,
            comparison,
            value,
        )?])
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "confinement_tests.rs"]
mod tests;

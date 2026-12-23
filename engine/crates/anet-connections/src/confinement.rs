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
mod linux {
    use landlock::{
        ABI, Access, AccessFs, AccessNet, CompatLevel, Compatible, PathBeneath, PathFd, Ruleset,
        RulesetAttr, RulesetCreatedAttr, Scope,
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

    fn limit_files(readable_files: &[PathBuf]) -> Result<(), Box<dyn Error>> {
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
        rules.restrict_self()?;
        Ok(())
    }

    pub(crate) fn refuse_calls() -> Result<(), Box<dyn Error>> {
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

        let mut refused: Vec<i64> = REFUSED_CALLS.to_vec();
        #[cfg(target_arch = "x86_64")]
        {
            refused.extend(THIRD_NUMBERS);
            let second_numbers: Vec<i64> = refused
                .iter()
                .map(|call| call | SECOND_NUMBER_BIT)
                .collect();
            refused.extend(second_numbers);
        }
        let mut rules: BTreeMap<_, _> =
            refused.into_iter().map(|call| (call, Vec::new())).collect();
        rules.insert(libc::SYS_fcntl, refused_file_commands()?);
        #[cfg(target_arch = "x86_64")]
        rules.insert(
            libc::SYS_fcntl | SECOND_NUMBER_BIT,
            refused_file_commands()?,
        );
        let filter: BpfProgram = SeccompFilter::new(
            rules,
            SeccompAction::Allow,
            SeccompAction::Errno(libc::EPERM as u32),
            ARCHITECTURE,
        )?
        .try_into()?;
        seccompiler::apply_filter_all_threads(&filter)?;
        Ok(())
    }

    fn refused_file_commands() -> Result<Vec<SeccompRule>, BackendError> {
        const COMMAND_ARGUMENT: u8 = 1;
        REFUSED_FILE_COMMANDS
            .into_iter()
            .map(|command| {
                SeccompRule::new(vec![SeccompCondition::new(
                    COMMAND_ARGUMENT,
                    SeccompCmpArgLen::Dword,
                    SeccompCmpOp::Eq,
                    command as u64,
                )?])
            })
            .collect()
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "confinement_tests.rs"]
mod tests;

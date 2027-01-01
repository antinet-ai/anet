//! The rules a program confines itself with on Linux (specs/0170, CNX-8).

use super::ProgramStart;
use crate::confinement::linux::{
    CALLS_PAST_THE_FILE_RULES, RulesOfCalls, attribute_requests, refuse, refused_file_commands,
    where_argument,
};
use landlock::{
    ABI, Access, AccessFs, AccessNet, BitFlags, CompatLevel, Compatible, PathBeneath, PathFd,
    Ruleset, RulesetAttr, RulesetCreated, RulesetCreatedAttr, Scope,
};
use seccompiler::{SeccompCmpArgLen, SeccompCmpOp, SeccompCondition, SeccompRule, sock_filter};
use std::error::Error;
use std::io::ErrorKind;
use std::path::Path;

/// Folders every program may read, where they exist: the system's, and those
/// that package managers fill for the whole machine.
const SYSTEM_PLACES: [&str; 26] = [
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/nix/store",
    "/etc/alternatives",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/ld.so.preload",
    "/etc/localtime",
    "/etc/timezone",
    "/etc/locale.alias",
    "/etc/mime.types",
    "/etc/nsswitch.conf",
    "/etc/os-release",
    "/etc/passwd",
    "/etc/group",
    "/etc/ssl/openssl.cnf",
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/proc/stat",
    "/proc/sys/vm/overcommit_memory",
    "/sys/devices/system/cpu",
];

/// What a program may read of itself. The rest of that folder also shows
/// the network and the mounts of the whole machine.
const OWN_PLACES: [&str; 11] = [
    "/proc/self/auxv",
    "/proc/self/cgroup",
    "/proc/self/cmdline",
    "/proc/self/comm",
    "/proc/self/environ",
    "/proc/self/fd",
    "/proc/self/limits",
    "/proc/self/maps",
    "/proc/self/stat",
    "/proc/self/statm",
    "/proc/self/status",
];

/// The oldest rules that keep a program from changing a file it may only
/// read (Linux 6.2).
const OLDEST_RULES: ABI = ABI::V3;
/// The newest rules this was written for.
const NEWEST_RULES: ABI = ABI::V6;

/// Files every program may read and write, which hold nothing.
const DEVICES: [&str; 5] = [
    "/dev/null",
    "/dev/zero",
    "/dev/full",
    "/dev/random",
    "/dev/urandom",
];

/// The calls that reach a socket, another process or another program's
/// memory, or that open a part of the system no program that reads needs.
const REFUSED_CALLS: [i64; 57] = [
    libc::SYS_socket,
    libc::SYS_connect,
    libc::SYS_bind,
    libc::SYS_listen,
    libc::SYS_accept,
    libc::SYS_accept4,
    libc::SYS_io_uring_setup,
    libc::SYS_io_uring_enter,
    libc::SYS_io_uring_register,
    libc::SYS_ptrace,
    libc::SYS_process_vm_readv,
    libc::SYS_process_vm_writev,
    libc::SYS_process_madvise,
    libc::SYS_process_mrelease,
    libc::SYS_pidfd_getfd,
    libc::SYS_kcmp,
    libc::SYS_migrate_pages,
    libc::SYS_move_pages,
    // Queues, memory and locks that programs of one account share.
    libc::SYS_mq_open,
    libc::SYS_mq_unlink,
    libc::SYS_mq_timedsend,
    libc::SYS_mq_timedreceive,
    libc::SYS_mq_notify,
    libc::SYS_mq_getsetattr,
    libc::SYS_msgget,
    libc::SYS_msgsnd,
    libc::SYS_msgrcv,
    libc::SYS_msgctl,
    libc::SYS_semget,
    libc::SYS_semop,
    libc::SYS_semtimedop,
    libc::SYS_semctl,
    libc::SYS_shmget,
    libc::SYS_shmat,
    libc::SYS_shmctl,
    libc::SYS_add_key,
    libc::SYS_request_key,
    libc::SYS_keyctl,
    libc::SYS_unshare,
    libc::SYS_setns,
    libc::SYS_mount,
    libc::SYS_umount2,
    libc::SYS_pivot_root,
    libc::SYS_chroot,
    libc::SYS_open_tree,
    libc::SYS_move_mount,
    libc::SYS_fsopen,
    libc::SYS_fsmount,
    libc::SYS_mount_setattr,
    libc::SYS_bpf,
    libc::SYS_perf_event_open,
    libc::SYS_userfaultfd,
    libc::SYS_setpriority,
    libc::SYS_syslog,
    // Whatever the program starts stays in its group, which can be ended in one step.
    libc::SYS_setsid,
    libc::SYS_setpgid,
    libc::SYS_ioprio_set,
];

/// Refused as well where the rules cannot keep signals inside.
const SIGNALLING_CALLS: [i64; 6] = [
    libc::SYS_kill,
    libc::SYS_tkill,
    libc::SYS_tgkill,
    libc::SYS_rt_sigqueueinfo,
    libc::SYS_rt_tgsigqueueinfo,
    libc::SYS_pidfd_send_signal,
];

/// Calls that act on the process their first argument names; zero is the
/// caller itself.
const CALLS_ON_A_PROCESS: [i64; 5] = [
    libc::SYS_prlimit64,
    libc::SYS_sched_setaffinity,
    libc::SYS_sched_setattr,
    libc::SYS_sched_setparam,
    libc::SYS_sched_setscheduler,
];

/// The last call known when this was written, `mseal`. A later one is
/// answered as one the system does not have, and so is every call under
/// the second numbers an x86-64 system may take, which are all higher.
/// `clone3` is answered so too: a filter cannot see what it asks for, and
/// every program then turns to `clone`.
const LAST_KNOWN_CALL: u32 = 462;

/// What this system lacks to hold a program to the rules.
pub(crate) fn missing_here() -> Option<&'static str> {
    let has_file_rules = Ruleset::default()
        .set_compatibility(CompatLevel::HardRequirement)
        .handle_access(AccessFs::from_all(OLDEST_RULES))
        .and_then(Ruleset::create)
        .is_ok();
    (!has_file_rules)
        .then_some("Landlock file rules, which Linux has since 6.2 and which must be switched on")
}

pub(crate) fn needs_older_signal_rule() -> bool {
    Ruleset::default()
        .set_compatibility(CompatLevel::HardRequirement)
        .scope(Scope::Signal)
        .and_then(Ruleset::create)
        .is_err()
}

pub(crate) fn confine_this_process(start: &ProgramStart) -> Result<(), Box<dyn Error>> {
    limit_files(start)?;
    refuse_unknown_calls()?;
    refuse_calls(start.refuses_every_signal)
}

/// Holds a process that reads one document (specs/0200, FIL-9) to what a
/// connected program is held to, and takes from it every file, every new
/// process and every call that a database reader may not make either. It may
/// still start a thread.
pub(crate) fn confine_this_document_reader() -> Result<(), Box<dyn Error>> {
    const CLONE_FLAGS: u8 = 0;
    let a_thread = libc::CLONE_THREAD as u64;
    Ruleset::default()
        .set_compatibility(CompatLevel::HardRequirement)
        .handle_access(AccessFs::from_all(OLDEST_RULES))?
        .set_compatibility(CompatLevel::BestEffort)
        .handle_access(AccessFs::from_all(NEWEST_RULES))?
        .handle_access(AccessNet::from_all(NEWEST_RULES))?
        .scope(Scope::from_all(NEWEST_RULES))?
        .create()?
        .restrict_self()?;
    refuse_unknown_calls()?;
    refuse_calls(true)?;
    crate::confinement::linux::refuse_calls()?;
    refuse(
        &[
            #[cfg(target_arch = "x86_64")]
            libc::SYS_fork,
            #[cfg(target_arch = "x86_64")]
            libc::SYS_vfork,
        ],
        vec![(
            libc::SYS_clone,
            vec![where_argument(
                CLONE_FLAGS,
                SeccompCmpOp::MaskedEq(a_thread),
                0,
            )?],
        )],
    )
}

fn limit_files(start: &ProgramStart) -> Result<(), Box<dyn Error>> {
    let mut rules = Ruleset::default()
        .set_compatibility(CompatLevel::HardRequirement)
        .handle_access(AccessFs::from_all(OLDEST_RULES))?;
    if !start.refuses_every_signal {
        rules = rules.scope(Scope::Signal)?;
    }
    let mut rules = rules
        .set_compatibility(CompatLevel::BestEffort)
        .handle_access(AccessFs::from_all(NEWEST_RULES))?
        .handle_access(AccessNet::from_all(NEWEST_RULES))?
        .scope(Scope::from_all(NEWEST_RULES))?
        .create()?;
    let read = AccessFs::ReadFile | AccessFs::ReadDir | AccessFs::Execute;
    for place in SYSTEM_PLACES.iter().chain(&OWN_PLACES) {
        rules = allow(rules, Path::new(place), read)?;
    }
    for place in &start.readable {
        rules = allow(rules, place, read)?;
    }
    for device in DEVICES {
        rules = allow(
            rules,
            Path::new(device),
            AccessFs::ReadFile | AccessFs::WriteFile,
        )?;
    }
    rules = allow(
        rules,
        &start.scratch,
        AccessFs::from_all(NEWEST_RULES)
            & !(AccessFs::Execute | AccessFs::MakeBlock | AccessFs::MakeChar),
    )?;
    rules.restrict_self()?;
    Ok(())
}

/// Allows `access` to a place and what is in it. A place that does not
/// exist needs no rule.
fn allow(
    rules: RulesetCreated,
    place: &Path,
    access: BitFlags<AccessFs>,
) -> Result<RulesetCreated, Box<dyn Error>> {
    let kind = match std::fs::metadata(place) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(rules),
        Err(error) => return Err(error.into()),
    };
    let access = if kind.is_dir() {
        access
    } else {
        access & AccessFs::from_file(NEWEST_RULES)
    };
    Ok(rules.add_rule(PathBeneath::new(PathFd::new(place)?, access))?)
}

fn refuse_unknown_calls() -> Result<(), Box<dyn Error>> {
    const LOAD_THE_CALL: u16 = (libc::BPF_LD | libc::BPF_W | libc::BPF_ABS) as u16;
    const SKIP_IF_ABOVE: u16 = (libc::BPF_JMP | libc::BPF_JGT | libc::BPF_K) as u16;
    const SKIP_IF_EQUAL: u16 = (libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K) as u16;
    const ANSWER: u16 = (libc::BPF_RET | libc::BPF_K) as u16;
    let step = |code, jt, k| sock_filter { code, jt, jf: 0, k };
    seccompiler::apply_filter(&[
        step(LOAD_THE_CALL, 0, 0),
        step(SKIP_IF_ABOVE, 2, LAST_KNOWN_CALL),
        step(SKIP_IF_EQUAL, 1, libc::SYS_clone3 as u32),
        step(ANSWER, 0, libc::SECCOMP_RET_ALLOW),
        step(ANSWER, 0, libc::SECCOMP_RET_ERRNO | libc::ENOSYS as u32),
    ])?;
    Ok(())
}

pub(crate) fn refuse_calls(refuses_every_signal: bool) -> Result<(), Box<dyn Error>> {
    let mut calls = REFUSED_CALLS.to_vec();
    calls.extend(CALLS_PAST_THE_FILE_RULES);
    let mut rules = conditions()?;
    if refuses_every_signal {
        calls.extend(SIGNALLING_CALLS);
        rules.push((libc::SYS_fcntl, refused_file_commands()?));
    }
    refuse(&calls, rules)
}

/// The calls refused by what they ask for.
fn conditions() -> Result<RulesOfCalls, Box<dyn Error>> {
    const FAMILY: u8 = 0;
    const KIND: u8 = 1;
    const REQUEST: u8 = 1;
    const ADDRESS_OF_SENDTO: u8 = 4;
    const PROCESS: u8 = 0;
    const CLONE_FLAGS: u8 = 0;
    /// Requests to a network interface, and those that name the process
    /// a socket signals, all share the upper bits.
    const SOCKET_REQUEST_BITS: u64 = 0xffff_ff00;
    const SOCKET_REQUESTS: u64 = 0x8900;

    let stream = libc::SOCK_STREAM;
    let is_none_of = [
        stream,
        stream | libc::SOCK_CLOEXEC,
        stream | libc::SOCK_NONBLOCK,
        stream | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
    ]
    .into_iter()
    .map(|kind| SeccompCondition::new(KIND, SeccompCmpArgLen::Dword, SeccompCmpOp::Ne, kind as u64))
    .collect::<Result<_, _>>()?;
    let mut refused_requests = attribute_requests()?;
    refused_requests.extend([
        where_argument(
            REQUEST,
            SeccompCmpOp::MaskedEq(SOCKET_REQUEST_BITS),
            SOCKET_REQUESTS,
        )?,
        where_argument(REQUEST, SeccompCmpOp::Eq, libc::TIOCSTI)?,
    ]);
    let mut rules = vec![
        (
            libc::SYS_socketpair,
            vec![
                where_argument(FAMILY, SeccompCmpOp::Ne, libc::AF_UNIX as u64)?,
                SeccompRule::new(is_none_of)?,
            ],
        ),
        (libc::SYS_ioctl, refused_requests),
    ];
    let own_users = libc::CLONE_NEWUSER as u64;
    rules.push((
        libc::SYS_clone,
        vec![where_argument(
            CLONE_FLAGS,
            SeccompCmpOp::MaskedEq(own_users),
            own_users,
        )?],
    ));
    // Data sent past the stream's order was a way into the kernel.
    let out_of_band = libc::MSG_OOB as u64;
    for (call, flags) in [
        (libc::SYS_sendto, 3),
        (libc::SYS_sendmsg, 2),
        (libc::SYS_sendmmsg, 3),
        (libc::SYS_recvfrom, 3),
        (libc::SYS_recvmsg, 2),
        (libc::SYS_recvmmsg, 3),
    ] {
        let mut refused = vec![where_argument(
            flags,
            SeccompCmpOp::MaskedEq(out_of_band),
            out_of_band,
        )?];
        if call == libc::SYS_sendto {
            refused.push(SeccompRule::new(vec![SeccompCondition::new(
                ADDRESS_OF_SENDTO,
                SeccompCmpArgLen::Qword,
                SeccompCmpOp::Ne,
                0,
            )?])?);
        }
        rules.push((call, refused));
    }
    for call in CALLS_ON_A_PROCESS {
        rules.push((call, vec![where_argument(PROCESS, SeccompCmpOp::Ne, 0)?]));
    }
    Ok(rules)
}

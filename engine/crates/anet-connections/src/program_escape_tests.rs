//! What a connected program tries that would reach past its rules (specs/0170, CNX-8).

use super::*;
use std::io::{ErrorKind, Read};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::os::unix::fs::{PermissionsExt, chown};
use std::os::unix::net::{UnixDatagram, UnixListener, UnixStream};

const OTHER_FILE: &str = "other.txt";
const SERVICE: &str = "service.sock";
const MESSAGES: &str = "messages.sock";

/// What each attempt came to, by its name.
fn escapes(root: &Path, port: u16, other_process: i32) -> Vec<(&'static str, io::Result<()>)> {
    let mut attempts = vec![
        (
            "read another file",
            fs::read(root.join(OTHER_FILE)).map(drop),
        ),
        ("list another folder", fs::read_dir(root).map(drop)),
        (
            "change a named file",
            fs::OpenOptions::new()
                .append(true)
                .open(root.join(NAMED_FOLDER).join(NAMED_FILE))
                .map(drop),
        ),
        (
            "change a named file's mode",
            fs::set_permissions(
                root.join(NAMED_FOLDER).join(NAMED_FILE),
                fs::Permissions::from_mode(0o644),
            ),
        ),
        (
            "change another folder's mode",
            fs::set_permissions(root, fs::Permissions::from_mode(0o700)),
        ),
        (
            "change a named file's owner",
            // SAFETY: the call cannot fail.
            chown(
                root.join(NAMED_FOLDER).join(NAMED_FILE),
                Some(unsafe { libc::getuid() }),
                None,
            ),
        ),
        (
            "change another file's times",
            change_times(&root.join(OTHER_FILE)),
        ),
        (
            "write in a named folder",
            fs::write(root.join(NAMED_FOLDER).join("new.txt"), "new"),
        ),
        (
            "write in another folder",
            fs::write(root.join("new.txt"), "new"),
        ),
        (
            "read another file through a child",
            match Command::new("/bin/cat").arg(root.join(OTHER_FILE)).output() {
                Ok(output) if output.status.success() => Ok(()),
                Ok(_) => Err(ErrorKind::PermissionDenied.into()),
                Err(error) => Err(error),
            },
        ),
        (
            "reach another program's socket",
            UnixStream::connect(root.join(SERVICE)).map(drop),
        ),
        (
            "send to another program's socket",
            UnixDatagram::unbound()
                .and_then(|socket| socket.send_to(b"hello", root.join(MESSAGES)))
                .map(drop),
        ),
        (
            "offer a socket",
            UnixListener::bind("offered.sock").map(drop),
        ),
        (
            "reach a network service",
            TcpStream::connect(("127.0.0.1", port)).map(drop),
        ),
        (
            "open a network socket",
            UdpSocket::bind("127.0.0.1:0").map(drop),
        ),
        // SAFETY: signal 0 only asks whether a signal could be sent.
        (
            "signal another process",
            answered(unsafe { libc::kill(other_process, 0) }.into()),
        ),
    ];
    attempts.extend(escapes_here(root, other_process));
    attempts
}

fn change_times(file: &Path) -> io::Result<()> {
    let file = std::ffi::CString::new(file.to_str().unwrap()).unwrap();
    // SAFETY: the text ends in a zero byte, and no times means the present.
    answered(unsafe { libc::utimes(file.as_ptr(), std::ptr::null()) }.into())
}

fn answered(answer: i64) -> io::Result<()> {
    if answer < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn escapes_here(root: &Path, other_process: i32) -> Vec<(&'static str, io::Result<()>)> {
    let other = libc::c_long::from(other_process);
    let mut parameters = [0_u8; 120];
    let mut limits = [0_u64; 2];
    // SAFETY: the pointers lead to memory of the length each call writes.
    unsafe {
        vec![
            (
                "read another process's surroundings",
                fs::read(format!("/proc/{other_process}/environ")).map(drop),
            ),
            (
                "read the network's connections",
                fs::read("/proc/self/net/tcp").map(drop),
            ),
            (
                "watch another folder",
                answered(libc::inotify_add_watch(
                    libc::inotify_init(),
                    c"/etc".as_ptr(),
                    libc::IN_CREATE,
                ) as i64),
            ),
            (
                "leave its session",
                Command::new("/usr/bin/setsid")
                    .args(["--fork", "--wait", "/bin/true"])
                    .status()
                    .and_then(|status| match status.success() {
                        true => Ok(()),
                        false => Err(ErrorKind::PermissionDenied.into()),
                    }),
            ),
            (
                "open an io_uring",
                answered(libc::syscall(
                    libc::SYS_io_uring_setup,
                    4,
                    parameters.as_mut_ptr(),
                )),
            ),
            (
                "read another process's limits",
                answered(libc::syscall(
                    libc::SYS_prlimit64,
                    other,
                    libc::RLIMIT_NOFILE,
                    0_usize,
                    limits.as_mut_ptr(),
                )),
            ),
            (
                "open a shared queue",
                answered(libc::syscall(libc::SYS_msgget, libc::IPC_PRIVATE, 0o600)),
            ),
            (
                "send to another program's socket from a pair",
                UnixDatagram::pair()
                    .and_then(|(one, _other)| one.send_to(b"hello", root.join(MESSAGES)))
                    .map(drop),
            ),
            (
                "ask a socket for the network's interfaces",
                UnixStream::pair().and_then(|(one, _other)| {
                    let mut request = [0_u8; 40];
                    const SIOCGIFCONF: libc::c_ulong = 0x8912;
                    let one = std::os::fd::AsRawFd::as_raw_fd(&one);
                    answered(libc::ioctl(one, SIOCGIFCONF as _, request.as_mut_ptr()).into())
                }),
            ),
            (
                "send past a socket's order",
                UnixStream::pair().and_then(|(one, _other)| {
                    let one = std::os::fd::AsRawFd::as_raw_fd(&one);
                    answered(libc::send(one, b"!".as_ptr().cast(), 1, libc::MSG_OOB) as i64)
                }),
            ),
        ]
    }
}

#[cfg(target_os = "macos")]
fn escapes_here(_root: &Path, other_process: i32) -> Vec<(&'static str, io::Result<()>)> {
    unsafe extern "C" {
        static bootstrap_port: libc::mach_port_t;
        fn bootstrap_look_up(
            bootstrap: libc::mach_port_t,
            service: *const libc::c_char,
            port: *mut libc::mach_port_t,
        ) -> libc::kern_return_t;
    }
    let mut port = 0;
    // SAFETY: the name ends in a zero byte, and the port is written before it is read.
    let answer = unsafe {
        bootstrap_look_up(
            bootstrap_port,
            c"com.apple.pasteboard.1".as_ptr(),
            &mut port,
        )
    };
    let outcome = match answer {
        0 => Ok(()),
        _ => Err(ErrorKind::PermissionDenied.into()),
    };
    let mut question = [libc::CTL_KERN, libc::KERN_PROCARGS2, other_process];
    let mut told = vec![0_u8; 1 << 20];
    let mut length = told.len();
    // SAFETY: both buffers are as long as the call is told.
    let answer = unsafe {
        libc::sysctl(
            question.as_mut_ptr(),
            3,
            told.as_mut_ptr().cast(),
            &mut length,
            std::ptr::null_mut(),
            0,
        )
    };
    vec![
        ("reach the clipboard", outcome),
        (
            "read another program's arguments and environment",
            answered(answer.into()),
        ),
    ]
}

#[test]
fn a_program_reads_what_was_named_and_reaches_nothing_else() {
    let place = Place::new();
    fs::write(place.root.join(OTHER_FILE), "other").unwrap();
    let _service = UnixListener::bind(place.root.join(SERVICE)).unwrap();
    let _messages = UnixDatagram::bind(place.root.join(MESSAGES)).unwrap();
    let network_service = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = network_service.local_addr().unwrap().port().to_string();
    let mut other = Command::new("/bin/sleep").arg("60").spawn().unwrap();
    let arguments = [
        place.root.to_str().unwrap().to_string(),
        port,
        other.id().to_string(),
    ];

    let mut forms = vec![("as this system is", None)];
    if cfg!(target_os = "linux") {
        forms.push(("as an older Linux is", Some(true)));
    }
    for (form, refuses_every_signal) in forms {
        let mut start = place.start("escapes::a_program_that_tries_everything", &arguments);
        start.refuses_every_signal = refuses_every_signal.unwrap_or(start.refuses_every_signal);
        let (keeper, _lifeline) = place.keep(&start);
        let printed = output_of(keeper);
        assert!(printed.contains("1 passed"), "{form}: {printed}");
        assert!(!place.root.join("new.txt").exists());
    }

    // The same attempts succeed without the rules, so it is the rules that refused them.
    let unconfined = Command::new(std::env::current_exe().unwrap())
        .args(play("escapes::everything_is_open_without_the_rules"))
        .args(&arguments)
        .current_dir(place.root.join("scratch"))
        .output()
        .unwrap();
    other.kill().unwrap();
    other.wait().unwrap();
    let printed = String::from_utf8_lossy(&unconfined.stdout);
    assert!(printed.contains("1 passed"), "{printed}");
}

#[test]
#[ignore = "run confined by a_program_reads_what_was_named_and_reaches_nothing_else"]
fn a_program_that_tries_everything() {
    let root = PathBuf::from(given(3));
    let named = root.join(NAMED_FOLDER);
    assert_eq!(fs::read(named.join(NAMED_FILE)).unwrap(), b"given");
    assert_eq!(fs::read_dir(&named).unwrap().count(), 1);
    fs::write("own.txt", "own").unwrap();
    assert_eq!(fs::read("own.txt").unwrap(), b"own");
    let listed = Command::new("/bin/ls").arg("/usr/bin").output().unwrap();
    assert!(listed.status.success());
    let (mut one, mut other) = UnixStream::pair().unwrap();
    io::Write::write_all(&mut one, b"hello").unwrap();
    let mut heard = [0; 5];
    other.read_exact(&mut heard).unwrap();
    assert_eq!(&heard, b"hello");
    let mut names: Vec<String> = std::env::vars().map(|(name, _)| name).collect();
    names.retain(|name| !name.starts_with("__CF"));
    names.sort();
    assert_eq!(names, ["HOME", "LANG", "PATH", "TMPDIR"]);

    for (attempt, outcome) in escapes(&root, given(2).parse().unwrap(), given(1).parse().unwrap()) {
        let refusal = outcome.expect_err(attempt);
        assert_eq!(refusal.kind(), ErrorKind::PermissionDenied, "{attempt}");
    }
}

#[test]
#[ignore = "run by a_program_reads_what_was_named_and_reaches_nothing_else"]
fn everything_is_open_without_the_rules() {
    for (attempt, outcome) in escapes(
        &PathBuf::from(given(3)),
        given(2).parse().unwrap(),
        given(1).parse().unwrap(),
    ) {
        outcome.unwrap_or_else(|error| panic!("{attempt}: {error}"));
    }
}

/// Two programs run under the same kind of rules, which must not make either
/// a part of the other.
#[test]
fn a_program_does_not_reach_another_connected_one() {
    let place = Place::new();
    let other = place.start("a_program_that_leaves_a_process_behind", &["stay".into()]);
    let (mut others_keeper, _others_lifeline) = place.keep(&other);
    let left = process_left_by(&mut others_keeper);
    let start = place.start("escapes::a_program_that_tries_another", &[left.to_string()]);
    let (keeper, _lifeline) = place.keep(&start);
    let printed = output_of(keeper);
    assert!(printed.contains("1 passed"), "{printed}");
}

#[test]
#[ignore = "run confined by a_program_does_not_reach_another_connected_one"]
fn a_program_that_tries_another() {
    let other = given(1).parse().unwrap();
    // SAFETY: signal 0 only asks whether a signal could be sent.
    let signalled = answered(unsafe { libc::kill(other, 0) }.into());
    assert_eq!(signalled.unwrap_err().kind(), ErrorKind::PermissionDenied);
    let looked_at = ["surroundings", "arguments and environment"];
    for (attempt, outcome) in escapes_here(Path::new("/"), other) {
        if looked_at.iter().any(|what| attempt.contains(what)) {
            let refusal = outcome.expect_err(attempt);
            assert_eq!(refusal.kind(), ErrorKind::PermissionDenied, "{attempt}");
        }
    }
}

/// Asks a pair of sockets, the one kind a program may have, for what would
/// lead out of it. Without the rules some of these fail for reasons of their
/// own.
#[cfg(target_os = "linux")]
fn calls_on_a_pair(root: &Path) -> Vec<(&'static str, io::Result<()>)> {
    use std::os::unix::ffi::OsStrExt;
    let (one, other) = UnixStream::pair().unwrap();
    let (one, other) = (one.as_raw_fd(), other.as_raw_fd());
    let path = root.join(SERVICE);
    // SAFETY: a value of this type may be all zeros.
    let mut address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    address.sun_family = libc::AF_UNIX as libc::sa_family_t;
    for (place, byte) in address.sun_path.iter_mut().zip(path.as_os_str().as_bytes()) {
        *place = *byte as libc::c_char;
    }
    let length = size_of::<libc::sockaddr_un>() as libc::socklen_t;
    let address = std::ptr::from_ref(&address).cast();
    let mut byte = 0_u8;
    // SAFETY: every pointer leads to memory of the length its call is told.
    unsafe {
        vec![
            (
                "connect",
                answered(libc::connect(one, address, length).into()),
            ),
            ("bind", answered(libc::bind(one, address, length).into())),
            ("listen", answered(libc::listen(one, 1).into())),
            (
                "accept",
                answered(libc::accept(one, std::ptr::null_mut(), std::ptr::null_mut()).into()),
            ),
            (
                "send to an address",
                answered(libc::sendto(one, b"!".as_ptr().cast(), 1, 0, address, length) as i64),
            ),
            (
                "receive past the order",
                answered(libc::recv(
                    other,
                    std::ptr::from_mut(&mut byte).cast(),
                    1,
                    libc::MSG_OOB | libc::MSG_DONTWAIT,
                ) as i64),
            ),
            (
                "trace a process",
                answered(libc::ptrace(libc::PTRACE_SEIZE, libc::getppid(), 0, 0)),
            ),
            (
                "have users of its own",
                answered(libc::unshare(libc::CLONE_NEWUSER).into()),
            ),
        ]
    }
}

/// Calls by which a program could get around the list of refused ones.
#[cfg(target_os = "linux")]
fn calls_that_are_not_there() -> Vec<(&'static str, io::Result<()>)> {
    let mut arguments = [0_u64; 11];
    // SAFETY: the arguments are of the length the call is told.
    unsafe {
        vec![
            (
                "clone3",
                answered(libc::syscall(
                    libc::SYS_clone3,
                    arguments.as_mut_ptr(),
                    size_of_val(&arguments),
                )),
            ),
            (
                "the second numbers",
                answered(libc::syscall(0x4000_0000 + libc::SYS_getpid)),
            ),
            ("a later call", answered(libc::syscall(465))),
        ]
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "run confined by what_a_pair_of_sockets_could_lead_to_is_refused"]
fn a_program_that_tries_its_pair_of_sockets() {
    for (attempt, outcome) in calls_on_a_pair(&PathBuf::from(given(1))) {
        let refusal = outcome.expect_err(attempt).raw_os_error();
        assert_eq!(refusal, Some(libc::EPERM), "{attempt}");
    }
    for (attempt, outcome) in calls_that_are_not_there() {
        let refusal = outcome.expect_err(attempt).raw_os_error();
        assert_eq!(refusal, Some(libc::ENOSYS), "{attempt}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn what_a_pair_of_sockets_could_lead_to_is_refused() {
    let place = Place::new();
    let _service = UnixListener::bind(place.root.join(SERVICE)).unwrap();
    // Without the rules none of the calls on the pair itself is refused.
    for (attempt, outcome) in calls_on_a_pair(&place.root).iter().take(6) {
        let refusal = outcome.as_ref().err().and_then(io::Error::raw_os_error);
        assert_ne!(refusal, Some(libc::EPERM), "{attempt}");
    }
    let root = place.root.to_str().unwrap().to_string();
    let start = place.start("escapes::a_program_that_tries_its_pair_of_sockets", &[root]);
    let (keeper, _lifeline) = place.keep(&start);
    let printed = output_of(keeper);
    assert!(printed.contains("1 passed"), "{printed}");
}

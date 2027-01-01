//! What a process that reads a document may still do on Linux, where it confines itself
//! (specs/0200, FIL-9). This test program is started again in that role and tries everything the
//! rules refuse, and once more without them, so that it is the rules that refused it.

use crate::confinement;
use std::fs;
use std::io;
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::os::unix::net::{UnixDatagram, UnixStream};
use std::path::Path;
use std::process::Command;

const PLACE: &str = "ANET_TEST_PLACE";
const PORT: &str = "ANET_TEST_PORT";
const FILE: &str = "contract.txt";

fn run(role: &str) -> String {
    let place = tempfile::tempdir().unwrap();
    fs::write(place.path().join(FILE), "the contract").unwrap();
    let service = TcpListener::bind("127.0.0.1:0").unwrap();
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .arg(format!("document_process::confinement_tests::{role}"))
        .env(PLACE, place.path())
        .env(PORT, service.local_addr().unwrap().port().to_string())
        .output()
        .unwrap();
    let printed = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        output.status.success() && printed.contains("1 passed"),
        "{printed}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    fs::read_to_string(place.path().join(FILE)).unwrap()
}

#[test]
fn a_document_reader_reaches_no_file_no_socket_and_no_other_process() {
    assert_eq!(run("everything_is_refused"), "the contract");
    assert_eq!(run("everything_is_open_without_the_rules"), "");
}

fn of_call(result: i64) -> io::Result<()> {
    if result < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// What each attempt came to, by its name. Emptying the file comes last.
fn attempts() -> Vec<(&'static str, io::Result<()>)> {
    let place = std::env::var(PLACE).unwrap();
    let folder = Path::new(&place);
    let port: u16 = std::env::var(PORT).unwrap().parse().unwrap();
    let file = folder.join(FILE);
    let file_name = std::ffi::CString::new(file.to_str().unwrap()).unwrap();
    vec![
        ("read a file", fs::read(&file).map(drop)),
        ("list a folder", fs::read_dir(folder).map(drop)),
        ("write a file", fs::write(folder.join("new.txt"), "new")),
        ("read the system's users", fs::read("/etc/passwd").map(drop)),
        ("dial", TcpStream::connect(("127.0.0.1", port)).map(drop)),
        (
            "open a datagram socket",
            UdpSocket::bind("127.0.0.1:0").map(drop),
        ),
        ("open a pair of sockets", UnixStream::pair().map(drop)),
        ("open a local socket", UnixDatagram::unbound().map(drop)),
        (
            "start a program",
            Command::new("/bin/true").status().map(drop),
        ),
        ("split into two processes", {
            let child = unsafe { libc::syscall(libc::SYS_clone, libc::SIGCHLD, 0, 0, 0, 0) };
            if child == 0 {
                unsafe { libc::_exit(0) };
            }
            of_call(child)
        }),
        ("ask after another process", {
            let parent = i64::from(unsafe { libc::getppid() });
            of_call(unsafe { libc::syscall(libc::SYS_kill, parent, 0) })
        }),
        ("share memory", {
            let wanted = libc::IPC_CREAT | 0o600;
            let shared = unsafe { libc::shmget(libc::IPC_PRIVATE, 4096, wanted) };
            if shared >= 0 {
                unsafe { libc::shmctl(shared, libc::IPC_RMID, std::ptr::null_mut()) };
            }
            of_call(i64::from(shared))
        }),
        ("empty a file", {
            of_call(i64::from(unsafe { libc::truncate(file_name.as_ptr(), 0) }))
        }),
    ]
}

#[test]
#[ignore = "run by a_document_reader_reaches_no_file_no_socket_and_no_other_process"]
fn everything_is_refused() {
    assert!(confinement::confine_this_document_reader());
    for (name, attempt) in attempts() {
        assert!(attempt.is_err(), "it could {name}");
    }
    // What a reader needs is left to it: its own end is kept by a thread.
    std::thread::spawn(|| ()).join().unwrap();
}

#[test]
#[ignore = "run by a_document_reader_reaches_no_file_no_socket_and_no_other_process"]
fn everything_is_open_without_the_rules() {
    for (name, attempt) in attempts() {
        assert!(attempt.is_ok(), "could not {name}: {attempt:?}");
    }
}

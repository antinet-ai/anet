use super::*;
use std::fs;
use std::io::{BufRead, BufReader};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::process::{Child, Stdio};

const NAMED_FOLDER: &str = "named";
const NAMED_FILE: &str = "given.txt";
const NOTHING_LEFT: Duration = Duration::from_secs(5);

/// The arguments that make this test program run one ignored test, which
/// reads what it needs from the arguments that follow.
fn play(part: &str) -> Vec<OsString> {
    [
        "--exact",
        "--ignored",
        "--nocapture",
        "--test-threads=1",
        &format!("program_keeper::tests::{part}"),
    ]
    .map(OsString::from)
    .to_vec()
}

fn given(index_from_the_end: usize) -> String {
    let arguments: Vec<String> = std::env::args().collect();
    arguments[arguments.len() - index_from_the_end].clone()
}

#[test]
#[ignore = "run as the keeper by the other tests"]
fn keeper() {
    std::process::exit(match play_part() {
        Ok(code) if code == ExitCode::SUCCESS => 0,
        Ok(_) => i32::from(SOMETHING_SURVIVED),
        Err(error) => {
            eprintln!("{error}");
            1
        }
    });
}

struct Place {
    _folder: tempfile::TempDir,
    root: PathBuf,
}

impl Place {
    fn new() -> Self {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path().canonicalize().unwrap();
        fs::create_dir(root.join(NAMED_FOLDER)).unwrap();
        fs::create_dir(root.join("scratch")).unwrap();
        fs::write(root.join(NAMED_FOLDER).join(NAMED_FILE), "given").unwrap();
        Self {
            _folder: folder,
            root,
        }
    }

    fn start(&self, part: &str, arguments: &[String]) -> ProgramStart {
        let program = std::env::current_exe().unwrap().canonicalize().unwrap();
        let command = [program.clone().into()]
            .into_iter()
            .chain(play(part))
            .map(|argument: OsString| argument.into_string().unwrap())
            .chain(arguments.iter().cloned())
            .collect();
        ProgramStart {
            command,
            readable: vec![program, self.root.join(NAMED_FOLDER)],
            scratch: self.root.join("scratch"),
            lifeline: -1,
            refuses_every_signal: crate::program_confinement::needs_older_signal_rule(),
        }
    }

    /// The keeper, and what ends it when it is dropped.
    fn keep(&self, start: &ProgramStart) -> (Child, PipeWriter) {
        let (keepers_end, lifeline) = new_lifeline().unwrap();
        let start = ProgramStart {
            lifeline: keepers_end.as_raw_fd(),
            ..start.clone()
        };
        let keeper = Command::new(std::env::current_exe().unwrap())
            .args(play("keeper"))
            .args(arguments_to_keep(&start).unwrap())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        (keeper, lifeline)
    }
}

fn output_of(keeper: Child) -> String {
    let output = keeper.wait_with_output().unwrap();
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[cfg(target_os = "macos")]
fn leave_the_session() {
    // SAFETY: the call takes nothing.
    assert!(unsafe { libc::setsid() } >= 0);
}

/// Linux refuses it, so what the program starts stays in its group.
#[cfg(target_os = "linux")]
fn leave_the_session() {
    // SAFETY: the calls take nothing they could write to.
    let refused = unsafe { [libc::setsid(), libc::setpgid(0, 0)] };
    assert_eq!(refused, [-1, -1]);
}

/// Leaves a process behind that has moved as far from its parent as it can.
#[test]
#[ignore = "run confined by the tests of what is left"]
fn a_program_that_leaves_a_process_behind() {
    let ending = given(1);
    if ending == "hold its pipes" {
        // Each is opened for the side the engine has, so that none of them ever closes.
        let held: Vec<fs::File> = (0..3)
            .map(|number| {
                fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(format!("/proc/self/fd/{number}"))
                    .unwrap()
            })
            .collect();
        std::mem::forget(held);
    }
    // SAFETY: the child only makes calls that are allowed after a fork.
    match unsafe { libc::fork() } {
        0 => {
            leave_the_session();
            let left = Command::new("/bin/sh")
                .args(["-c", "/bin/sleep 300 & echo left $!"])
                .status();
            // SAFETY: the child ends here, without what the test program would do at its end.
            unsafe { libc::_exit(i32::from(left.is_err())) };
        }
        child => {
            let mut status = 0;
            // SAFETY: the status is written before it is read.
            assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
            assert_eq!(status, 0);
        }
    }
    if ending != "leave" {
        std::thread::sleep(Duration::from_secs(300));
    }
}

/// Starts processes that each start the next one and end, in sessions of
/// their own where that is possible. They give up by themselves after a
/// while, so that a failed test leaves nothing running.
#[test]
#[ignore = "run confined by the tests of what is left"]
fn a_program_that_never_stops_starting_processes() {
    const CHAINS: usize = 8;
    let end = Instant::now() + NOTHING_LEFT * 2;
    for _ in 0..CHAINS {
        // SAFETY: the children only make calls that are allowed after a fork.
        unsafe {
            if libc::fork() == 0 {
                while Instant::now() < end {
                    libc::setsid();
                    if libc::fork() != 0 {
                        libc::_exit(0);
                    }
                }
                libc::_exit(0);
            }
        }
    }
    println!("left 1");
}

/// Hands its keeper children that have ended, as fast as it can, among many
/// that have not, which make each of them slower to find.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "run confined by the tests of what is left"]
fn a_program_that_never_stops_leaving_ended_processes() {
    const SLEEPING: usize = 1500;
    let end = Instant::now() + NOTHING_LEFT * 3;
    // SAFETY: the children only make calls that are allowed after a fork.
    unsafe {
        let child = libc::fork();
        if child == 0 {
            for _ in 0..SLEEPING {
                if libc::fork() == 0 {
                    libc::sleep(NOTHING_LEFT.as_secs() as libc::c_uint * 3);
                    libc::_exit(0);
                }
            }
            libc::_exit(0);
        }
        libc::waitpid(child, std::ptr::null_mut(), 0);
        for _ in 0..8 {
            if libc::fork() == 0 {
                while Instant::now() < end {
                    let child = libc::fork();
                    if child == 0 {
                        libc::fork();
                        libc::_exit(0);
                    }
                    libc::waitpid(child, std::ptr::null_mut(), 0);
                }
                libc::_exit(0);
            }
        }
    }
    println!("left {}", std::process::id());
    std::thread::sleep(NOTHING_LEFT * 3);
}

fn process_left_by(keeper: &mut Child) -> i32 {
    BufReader::new(keeper.stdout.as_mut().unwrap())
        .lines()
        .map(Result::unwrap)
        .find_map(|line| line.split("left ").nth(1)?.trim().parse().ok())
        .unwrap()
}

/// Empty for a process that is gone. One that has ended stays as a `Z` until
/// the system has taken note of it, which is not the keeper's to wait for.
fn state_of(process: i32) -> String {
    let asked = Command::new("/bin/ps")
        .args(["-o", "stat=", "-p", &process.to_string()])
        .output()
        .unwrap();
    String::from_utf8(asked.stdout).unwrap().trim().to_string()
}

fn wait_for_the_end(keeper: &mut Child, ending: &str) {
    let deadline = Instant::now() + NOTHING_LEFT;
    let status = loop {
        if let Some(status) = keeper.try_wait().unwrap() {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "{ending}: the keeper is still there"
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    assert!(status.success(), "{ending}: {status}");
}

#[test]
fn nothing_is_left_when_the_program_ends_or_the_engine_does() {
    let place = Place::new();
    let mut endings = vec!["leave", "stay"];
    if cfg!(target_os = "linux") {
        endings.push("hold its pipes");
    }
    for ending in endings {
        let start = place.start(
            "a_program_that_leaves_a_process_behind",
            &[ending.to_string()],
        );
        let (mut keeper, lifeline) = place.keep(&start);
        let left = process_left_by(&mut keeper);
        if ending != "leave" {
            assert!(!state_of(left).is_empty());
            // What the end of the engine's process does, however it comes.
            keeper.stdin = None;
            keeper.stdout = None;
            keeper.stderr = None;
            drop(lifeline);
        }
        wait_for_the_end(&mut keeper, ending);
        let state = state_of(left);
        assert!(
            state.is_empty() || state.starts_with('Z'),
            "{ending}: {state}"
        );
    }
}

#[test]
fn processes_that_start_the_next_one_and_end_are_all_ended() {
    let place = Place::new();
    let name = place.root.to_str().unwrap().to_string();
    let start = place.start(
        "a_program_that_never_stops_starting_processes",
        std::slice::from_ref(&name),
    );
    let (mut keeper, _lifeline) = place.keep(&start);
    let started = Instant::now();
    wait_for_the_end(&mut keeper, "never stop");
    println!("ended after {:?}", started.elapsed());
    let asked = Command::new("/bin/ps")
        .args(["-axww", "-o", "stat=,args="])
        .output()
        .unwrap();
    let left: Vec<String> = String::from_utf8_lossy(&asked.stdout)
        .lines()
        .filter(|line| line.contains(&name) && !line.starts_with('Z'))
        .map(ToString::to_string)
        .collect();
    assert_eq!(left, [""; 0]);
}

#[cfg(target_os = "linux")]
#[test]
fn a_program_cannot_keep_its_keeper_too_busy_to_end_it() {
    let place = Place::new();
    let start = place.start("a_program_that_never_stops_leaving_ended_processes", &[]);
    let (mut keeper, lifeline) = place.keep(&start);
    let left = process_left_by(&mut keeper);
    std::thread::sleep(Duration::from_millis(500));
    keeper.stdout = None;
    drop(lifeline);
    wait_for_the_end(&mut keeper, "busy");
    let state = state_of(left);
    assert!(state.is_empty() || state.starts_with('Z'), "{state}");
}

#[test]
fn no_part_of_a_command_reads_as_a_variable() {
    let start = Place::new().start("keeper", &["$HOME".to_string()]);
    let [_, told] = arguments_to_keep(&start).unwrap();
    let told = told.into_string().unwrap();
    assert!(!told.contains('$'), "{told}");
    let understood: ProgramStart = serde_json::from_str(&told).unwrap();
    assert_eq!(understood.command, start.command);
}

#[path = "program_escape_tests.rs"]
mod escapes;

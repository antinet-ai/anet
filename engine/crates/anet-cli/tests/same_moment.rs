//! Commands started at the same moment (specs/0206): they share one site and
//! one service, none fails because of another, and one that was killed holds
//! back nobody.

use anet_access::site_key::read_site_key;
use anet_test_support::{PERSON_PASSWORD, private_temp_dir};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

fn start(arguments: &[&str], home: &Path, stdin: Stdio) -> Child {
    Command::new(env!("CARGO_BIN_EXE_anet"))
        .args(arguments)
        .env("ANET_HOME", home)
        .env_remove("ANET_SOCKET")
        .stdin(stdin)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

fn all_at_once(commands: &[&[&str]], home: &Path) -> Vec<Output> {
    let children: Vec<Child> = commands
        .iter()
        .map(|arguments| start(arguments, home, Stdio::null()))
        .collect();
    children
        .into_iter()
        .map(|child| child.wait_with_output().unwrap())
        .collect()
}

fn anet(arguments: &[&str], home: &Path) -> Output {
    all_at_once(&[arguments], home).remove(0)
}

fn errors_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// A home that the system or a person made ready and is still empty.
fn empty_home(home: &Path) {
    anet_trust::store::create_private_folder(home).unwrap();
}

fn assert_nothing_of_a_setup_is_left(workspace: &Path, home: &Path) {
    for folder in [workspace, home] {
        for entry in fs::read_dir(folder).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            let left_behind = name.contains(".setup-") || name == ".start-lock";
            assert!(!left_behind, "{name} is left in {}", folder.display());
        }
    }
}

/// Ends the service whatever a test found, so none outlives the test.
struct StopsService<'a>(&'a Path);

impl Drop for StopsService<'_> {
    fn drop(&mut self) {
        if self.0.join("personal").exists() {
            anet(&["stop"], self.0);
        }
    }
}

/// SAM-1, SAM-3.
#[test]
fn setups_at_the_same_moment_make_one_whole_site() {
    for home_is_there in [false, true] {
        let workspace = private_temp_dir();
        let home = workspace.path().join("site");
        if home_is_there {
            empty_home(&home);
        }
        let outputs = all_at_once(&[["setup"].as_slice(); 4], &home);
        let messages: Vec<String> = outputs.iter().map(errors_of).collect();
        let made = messages
            .iter()
            .filter(|message| message.contains("anet: set up a personal site"))
            .count();
        assert_eq!(made, 1, "{messages:#?}");
        for (output, message) in outputs.iter().zip(&messages) {
            // One that starts only after the site is there is refused, as
            // it is when typed a day later.
            assert!(
                output.status.success() || message.contains("already holds files"),
                "{messages:#?}"
            );
        }
        read_site_key(&home.join("site.key")).unwrap();
        assert_nothing_of_a_setup_is_left(workspace.path(), &home);
    }
}

/// SAM-3, SAM-4, SAM-5, on an account whose folders above the site are
/// missing too.
#[test]
fn commands_at_the_same_moment_share_one_site_and_one_service() {
    let workspace = private_temp_dir();
    let home = workspace.path().join("data").join("anet").join("site");
    let _ends = StopsService(&home);

    // Only a service that answered can say that it has no such model.
    let pulls = all_at_once(&[["pull", "no-such-model"].as_slice(); 3], &home);
    for output in &pulls {
        let message = errors_of(output);
        assert!(
            message.contains("is not in this release's catalog"),
            "{message}"
        );
    }

    assert!(anet(&["stop"], &home).status.success());
    let stopped_then_wanted: [&[&[&str]]; 2] = [
        &[&["list"], &["list"], &["list"]],
        &[&["stop"], &["list"], &["list"]],
    ];
    for commands in stopped_then_wanted {
        for output in all_at_once(commands, &home) {
            assert!(output.status.success(), "{}", errors_of(&output));
        }
    }
    assert!(anet(&["stop"], &home).status.success());
    assert_nothing_of_a_setup_is_left(home.parent().unwrap(), &home);
}

/// SAM-4: a service that ends between a command's look at it and its use is
/// as good as none. The commands start a few milliseconds apart, so some of
/// them meet the stop at each of its steps.
#[test]
fn commands_beside_a_stop_reach_a_service() {
    const ROUNDS: u64 = 4;
    const LISTS_ON_EACH_SIDE: usize = 5;
    let workspace = private_temp_dir();
    let home = workspace.path().join("site");
    let _ends = StopsService(&home);
    assert!(anet(&["setup"], &home).status.success());
    for round in 0..ROUNDS {
        assert!(anet(&["list"], &home).status.success());
        let mut started = Vec::new();
        for command in [["list"]; LISTS_ON_EACH_SIDE]
            .into_iter()
            .chain([["stop"]])
            .chain([["list"]; LISTS_ON_EACH_SIDE])
        {
            started.push(start(&command, &home, Stdio::null()));
            std::thread::sleep(Duration::from_millis(4 * round));
        }
        for child in started {
            let output = child.wait_with_output().unwrap();
            assert!(output.status.success(), "{}", errors_of(&output));
        }
    }
    let log = fs::read_to_string(home.join("service.log")).unwrap();
    assert!(!log.contains("held open by another process"), "{log}");
}

/// SAM-1: a setup of one home does not hold back that of another.
#[test]
fn another_home_s_setup_holds_back_nobody() {
    let workspace = private_temp_dir();
    let held = workspace.path().join(".first.setup-lock");
    let lock = anet_trust::store::create_private_file(&held).unwrap();
    lock.lock().unwrap();
    let output = anet(&["setup"], &workspace.path().join("second"));
    assert!(output.status.success(), "{}", errors_of(&output));
    assert!(held.exists());
}

/// SAM-6: setups killed at moments spread over the time a whole one takes
/// here, each followed by one that must find its way.
#[test]
fn a_setup_that_was_killed_holds_back_nobody() {
    const MOMENTS: u32 = 10;
    let workspace = private_temp_dir();
    let started = Instant::now();
    let whole = anet(&["setup"], &workspace.path().join("site"));
    assert!(whole.status.success(), "{}", errors_of(&whole));
    let one_setup = started.elapsed();
    std::thread::scope(|threads| {
        for home_is_there in [false, true] {
            threads.spawn(move || {
                for moment in 1..=MOMENTS {
                    kill_a_setup_and_set_up_again(home_is_there, one_setup * moment / MOMENTS);
                }
            });
        }
    });
}

fn kill_a_setup_and_set_up_again(home_is_there: bool, after: Duration) {
    let workspace = private_temp_dir();
    let home = workspace.path().join("site");
    if home_is_there {
        empty_home(&home);
    }
    let mut killed = start(&["setup"], &home, Stdio::null());
    std::thread::sleep(after);
    killed.kill().unwrap();
    killed.wait().unwrap();

    let output = anet(&["setup"], &home);
    let message = errors_of(&output);
    assert!(
        output.status.success() || message.contains("already holds files"),
        "killed after {after:?}: {message}"
    );
    assert!(home.join("personal").exists(), "{after:?}: {message}");
    read_site_key(&home.join("site.key")).unwrap();
    assert!(!home.join(".setup-moving").exists());
}

/// SAM-6: a whole site that was only partly moved into a home.
#[test]
fn a_move_that_was_cut_off_is_finished_by_the_next_command() {
    let workspace = private_temp_dir();
    let home = workspace.path().join("site");
    let _ends = StopsService(&home);
    assert!(anet(&["setup"], &home).status.success());
    let moving = home.join(".setup-moving");
    empty_home(&moving);
    for name in ["models", "access", "personal"] {
        fs::rename(home.join(name), moving.join(name)).unwrap();
    }

    let message = errors_of(&anet(&["pull", "no-such-model"], &home));
    assert!(
        message.contains("is not in this release's catalog"),
        "{message}"
    );
    assert_nothing_of_a_setup_is_left(workspace.path(), &home);
}

/// SAM-7, SAM-8: a person who still types a password holds back nobody, and
/// is told how to go on when a site was made meanwhile.
#[test]
fn an_enterprise_setup_that_waits_for_a_password_holds_back_nobody() {
    let workspace = private_temp_dir();
    let home = workspace.path().join("site");
    let arguments = ["setup", "--enterprise", "--admin", "site-admin"];
    let mut typing = start(&arguments, &home, Stdio::piped());
    // Long enough that it has looked at the home and asks for the password.
    std::thread::sleep(Duration::from_secs(1));
    let output = anet(&["setup"], &home);
    assert!(output.status.success(), "{}", errors_of(&output));

    typing
        .stdin
        .take()
        .unwrap()
        .write_all(format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n").as_bytes())
        .unwrap();
    let refused = typing.wait_with_output().unwrap();
    let message = errors_of(&refused);
    assert!(!refused.status.success(), "{message}");
    assert!(
        message.contains("run `anet setup --enterprise` again"),
        "{message}"
    );
    assert_eq!(refused.stdout, b"");
    read_site_key(&home.join("site.key")).unwrap();
}

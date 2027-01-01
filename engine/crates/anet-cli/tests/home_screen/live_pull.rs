//! A pull from the screen, from the real hub into a new personal site
//! (specs/0199, TSC-12). It needs the network and downloads about 1 GB of
//! a model of 2.5 GB, which it stops on the way, so
//! it runs only with `--ignored` and `ANET_TEST_LIVE_PULL=1`.

use crate::terminal::OnATerminal;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

const A_DOWNLOAD: Duration = Duration::from_secs(1800);
/// The catalog's smallest chat model, and one large enough to be stopped
/// on the way.
const SMALL_MODEL: &str = "qwen3:0";
const SMALL_MODEL_STORED: &str = "qwen3-0.6b";
const LARGER_MODEL: &str = "qwen3:4";
const LARGER_MODEL_NAME: &str = "qwen3:4b";

fn bytes_under(folder: &Path) -> u64 {
    let mut bytes = 0;
    let Ok(entries) = std::fs::read_dir(folder) else {
        return 0;
    };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            bytes += bytes_under(&entry.path());
        } else if kind.is_file() {
            bytes += entry.metadata().map_or(0, |file| file.len());
        }
    }
    bytes
}

/// Stops the site's service when the test ends, however it ends.
struct StopsTheService<'home>(&'home Path);

impl Drop for StopsTheService<'_> {
    fn drop(&mut self) {
        let stopped = Command::new(env!("CARGO_BIN_EXE_anet"))
            .arg("stop")
            .env("HOME", self.0)
            .env_remove("ANET_SOCKET")
            .env_remove("ANET_HOME")
            .status();
        if !matches!(&stopped, Ok(status) if status.success()) && !std::thread::panicking() {
            panic!("the site's service was not stopped: {stopped:?}");
        }
    }
}

fn pulls_running() -> bool {
    let pattern = format!("{} pull", env!("CARGO_BIN_EXE_anet"));
    Command::new("pgrep")
        .args(["-f", &pattern])
        .status()
        .unwrap()
        .success()
}

/// Esc followed at once by a letter is read as one key, so it is given
/// time to be taken alone.
fn escape(anet: &OnATerminal) {
    anet.press("\x1b");
    std::thread::sleep(Duration::from_millis(300));
}

fn ask_for_the_pull_of(anet: &OnATerminal, search: &str, name: &str) {
    anet.press("/");
    anet.press(search);
    anet.press("\r");
    anet.wait_for(name);
    anet.press("\r");
    anet.wait_for("y pull");
    anet.press("y");
}

#[test]
#[ignore = "needs the network and ANET_TEST_LIVE_PULL=1"]
fn a_pull_from_the_screen_goes_on_is_stopped_resumes_and_is_left() {
    assert_eq!(
        std::env::var("ANET_TEST_LIVE_PULL").as_deref(),
        Ok("1"),
        "Set ANET_TEST_LIVE_PULL=1 to pull two catalog models from the hub"
    );
    let home = tempfile::tempdir().unwrap();
    let _service = StopsTheService(home.path());
    let mut anet = OnATerminal::start(&[], &[("HOME", home.path())], 110, 30);
    anet.wait_for("no site on this machine yet");

    // The first pull makes the site; the selection moves while it runs.
    anet.press("p");
    ask_for_the_pull_of(&anet, SMALL_MODEL, "qwen3:0.6b");
    anet.wait_for_within("%", A_DOWNLOAD);
    escape(&anet);
    anet.press("jjkk");
    anet.wait_for_within("pulled", A_DOWNLOAD);
    anet.press("p");
    anet.wait_for_within(SMALL_MODEL_STORED, Duration::from_secs(60));

    // A second pull is stopped with x on its row, and what arrived stays.
    anet.press("p");
    ask_for_the_pull_of(&anet, LARGER_MODEL, LARGER_MODEL_NAME);
    let before = bytes_under(home.path());
    let arrived = |more_than: u64| {
        let until = Instant::now() + A_DOWNLOAD;
        while bytes_under(home.path()) < before + more_than {
            assert!(Instant::now() < until, "the second pull did not advance");
            std::thread::sleep(Duration::from_millis(200));
        }
    };
    arrived(64 << 20);
    escape(&anet);
    anet.press("\t\t");
    anet.press("x");
    anet.wait_for_within("stopped", Duration::from_secs(60));
    let until = Instant::now() + Duration::from_secs(30);
    while pulls_running() {
        assert!(Instant::now() < until, "the stopped pull is still running");
        std::thread::sleep(Duration::from_millis(200));
    }
    let kept = bytes_under(home.path());
    assert!(
        kept >= before + (64 << 20),
        "what arrived was not kept: {kept} bytes after {before}"
    );

    // The same pull again goes on from there: the folder never holds less.
    anet.press("\t");
    ask_for_the_pull_of(&anet, LARGER_MODEL, LARGER_MODEL_NAME);
    let until = Instant::now() + A_DOWNLOAD;
    while bytes_under(home.path()) < kept + (16 << 20) {
        assert!(Instant::now() < until, "the second pull did not go on");
        assert!(
            bytes_under(home.path()) >= kept,
            "the pull began again from nothing"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    // q during a pull asks once, and a yes leaves no pull running.
    escape(&anet);
    anet.press("q");
    // Words of the card that asks: it is drawn where no such words stood.
    anet.wait_for("a download is running");
    anet.wait_for("what has arrived is kept");
    anet.press("y");
    assert_eq!(anet.ends(), Some(0));
    let until = Instant::now() + Duration::from_secs(30);
    while pulls_running() {
        assert!(Instant::now() < until, "a pull was left running");
        std::thread::sleep(Duration::from_millis(200));
    }
}

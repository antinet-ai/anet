//! The engine under comparison as a process this tool starts, watches and
//! stops (specs/0064, CMP-5 and CMP-7 (f)).

use super::CompareError;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const MEMORY_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
#[cfg(unix)]
const TIME_TO_STOP: Duration = Duration::from_secs(30);

pub struct EngineProcess {
    child: Child,
    pub started_at: Instant,
}

impl EngineProcess {
    /// Starts `command` through the shell in a process group of its own,
    /// with its output in `log_path`.
    #[cfg(unix)]
    pub fn start(command: &str, log_path: &Path) -> Result<Self, CompareError> {
        use std::os::unix::process::CommandExt;
        let log = std::fs::File::create(log_path).map_err(CompareError::EngineLog)?;
        let log_for_errors = log.try_clone().map_err(CompareError::EngineLog)?;
        let started_at = Instant::now();
        let child = Command::new("sh")
            .arg("-c")
            .arg(command)
            .stdin(Stdio::null())
            .stdout(log)
            .stderr(log_for_errors)
            .process_group(0)
            .spawn()
            .map_err(CompareError::EngineStart)?;
        Ok(Self { child, started_at })
    }

    #[cfg(not(unix))]
    pub fn start(_command: &str, _log_path: &Path) -> Result<Self, CompareError> {
        Err(CompareError::UnsupportedHere)
    }

    pub fn process_id(&self) -> u32 {
        self.child.id()
    }

    /// Whether the engine's start command has ended, which before the run
    /// is over means it failed.
    pub fn has_ended(&mut self) -> Result<bool, CompareError> {
        Ok(self
            .child
            .try_wait()
            .map_err(CompareError::EngineStart)?
            .is_some())
    }

    #[cfg(not(unix))]
    pub fn stop(self) -> Result<(), CompareError> {
        Err(CompareError::UnsupportedHere)
    }

    /// Ends the whole process group and waits for the start command.
    #[cfg(unix)]
    pub fn stop(mut self) -> Result<(), CompareError> {
        signal_group(&self.child, rustix::process::Signal::TERM)?;
        let deadline = Instant::now() + TIME_TO_STOP;
        while Instant::now() < deadline {
            if self.has_ended()? {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        signal_group(&self.child, rustix::process::Signal::KILL)?;
        self.child.wait().map_err(CompareError::EngineStart)?;
        Ok(())
    }
}

/// Signals the group `leader` was started in. The system call is used and
/// not the `kill` program: procps 4.0.4, which Ubuntu 24.04 ships, reads
/// `kill -TERM -1744031` as process -1 and stops every process of the user.
#[cfg(unix)]
fn signal_group(leader: &Child, signal: rustix::process::Signal) -> Result<(), CompareError> {
    let group = rustix::process::Pid::from_child(leader);
    match rustix::process::kill_process_group(group, signal) {
        // The group may already be gone.
        Ok(()) | Err(rustix::io::Errno::SRCH) => Ok(()),
        Err(error) => Err(CompareError::EngineStart(error.into())),
    }
}

/// The private memory of one process of the tree: what it has allocated
/// for itself, without the pages of files it mapped. Resident memory is
/// not used where this can be read, because a machine short of memory
/// compresses or drops pages and an engine's resident figure then falls
/// while it holds as much as before. A process that ended between the
/// listing and the read holds nothing.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
fn process_memory_bytes(process: u32, _resident_kibibytes: u64) -> u64 {
    anet_host::private_memory_bytes_of(process).unwrap_or(0)
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
fn process_memory_bytes(_process: u32, resident_kibibytes: u64) -> u64 {
    resident_kibibytes * 1024
}

/// The memory, in bytes, of `root` and every process under it.
pub fn tree_memory_bytes(root: u32) -> Result<u64, CompareError> {
    let listing = Command::new("ps")
        .args(["-axo", "pid=,ppid=,rss="])
        .output()
        .map_err(CompareError::ProcessListing)?;
    let processes: Vec<(u32, u32, u64)> = String::from_utf8_lossy(&listing.stdout)
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            Some((
                fields.next()?.parse().ok()?,
                fields.next()?.parse().ok()?,
                fields.next()?.parse().ok()?,
            ))
        })
        .collect();
    let mut in_tree = vec![root];
    let mut bytes = 0u64;
    let mut next = 0;
    while next < in_tree.len() {
        let parent = in_tree[next];
        next += 1;
        for (process, its_parent, resident_kibibytes) in &processes {
            if *process == parent {
                bytes += process_memory_bytes(*process, *resident_kibibytes);
            }
            if *its_parent == parent && !in_tree.contains(process) {
                in_tree.push(*process);
            }
        }
    }
    Ok(bytes)
}

/// Samples an engine's memory on a thread of its own and keeps the peak.
pub struct MemorySampler {
    peak_bytes: Arc<AtomicU64>,
    failed: Arc<AtomicBool>,
    stopping: Arc<AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}

impl MemorySampler {
    pub fn start(root_process: u32) -> Self {
        let peak_bytes = Arc::new(AtomicU64::new(0));
        let failed = Arc::new(AtomicBool::new(false));
        let stopping = Arc::new(AtomicBool::new(false));
        let thread = std::thread::spawn({
            let peak_bytes = Arc::clone(&peak_bytes);
            let failed = Arc::clone(&failed);
            let stopping = Arc::clone(&stopping);
            move || {
                while !stopping.load(Ordering::SeqCst) {
                    match tree_memory_bytes(root_process) {
                        Ok(bytes) => {
                            peak_bytes.fetch_max(bytes, Ordering::SeqCst);
                        }
                        Err(_) => failed.store(true, Ordering::SeqCst),
                    }
                    std::thread::sleep(MEMORY_SAMPLE_INTERVAL);
                }
            }
        });
        Self {
            peak_bytes,
            failed,
            stopping,
            thread,
        }
    }

    /// The peak seen, or `None` where a sample could not be taken.
    pub fn finish(self) -> Option<u64> {
        self.stopping.store(true, Ordering::SeqCst);
        let joined = self.thread.join();
        let peak = self.peak_bytes.load(Ordering::SeqCst);
        (joined.is_ok() && !self.failed.load(Ordering::SeqCst) && peak > 0).then_some(peak)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_started_command_is_counted_with_its_children_and_stopped_as_a_group() {
        let directory = anet_test_support::private_temp_dir();
        let mut outsider = Command::new("sleep").arg("60").spawn().expect("it starts");
        let mut engine = EngineProcess::start("sleep 60 & sleep 60", &directory.path().join("log"))
            .expect("the command starts");
        let group = rustix::process::Pid::from_child(&engine.child);
        std::thread::sleep(Duration::from_millis(300));
        assert!(!engine.has_ended().expect("asked"));
        let bytes = tree_memory_bytes(engine.process_id()).expect("the processes are listed");
        assert!(bytes > 0);
        engine.stop().expect("the group is stopped");

        let deadline = Instant::now() + TIME_TO_STOP;
        while rustix::process::test_kill_process_group(group).is_ok() {
            assert!(Instant::now() < deadline, "a process of the group is left");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            outsider.try_wait().expect("asked").is_none(),
            "a process outside the group goes on"
        );
        outsider.kill().expect("it is stopped");
        outsider.wait().expect("it ends");
    }
}

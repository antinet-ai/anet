//! What every coding agent has in common (specs/0171): how it is found,
//! what it needs of a model, and how it is run to its end.

use super::bridge::AgentRoutes;
use crate::chat::Interrupts;
use crate::{CliError, io_error};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::time::Duration;
use tokio::process::{Child, Command};

/// Major, minor and patch.
pub type Version = [u32; 3];

pub struct Agent {
    /// Its name after `anet code`, and its program's on the `PATH`.
    pub command: &'static str,
    pub title: &'static str,
    pub installation_page: &'static str,
    /// The oldest version this release was checked with.
    pub oldest_checked: Version,
    pub least_context_tokens: u32,
    /// The local model that finished the recorded task with it, and the
    /// machine; `None` keeps the agent out of signed releases (CDA-24).
    pub proven_with: Option<&'static str>,
    pub routes: AgentRoutes,
    /// Variables of this shell that the agent must not see.
    pub not_inherited: &'static [&'static str],
    /// Refuses arguments that would take the agent away from the site.
    pub check_arguments: fn(&[String]) -> Result<(), CliError>,
    pub start: fn(&Launch<'_>) -> Result<Start, CliError>,
}

/// What an agent is told about the model and where it finds it.
pub struct Launch<'a> {
    pub url: &'a str,
    pub key: &'a str,
    pub model: &'a str,
    pub context_tokens: u32,
    pub max_response_tokens: u32,
    /// The prompt has to be short, because the context is small or is read
    /// by the CPU (CDA-17).
    pub needs_a_short_prompt: bool,
    /// The person's own arguments.
    pub arguments: &'a [String],
}

/// How one agent takes what `Launch` says.
pub struct Start {
    /// Given before the person's own arguments.
    pub arguments: Vec<String>,
    /// Settings that hold the key, for a private file, and the option that
    /// names the file to the agent.
    pub settings: SettingsFile,
    /// What of the agent is left out, for the person.
    pub left_out: Option<&'static str>,
}

pub struct SettingsFile {
    pub option: &'static str,
    pub contents: Vec<u8>,
}

/// The agent's program on this machine.
pub struct Installed {
    pub program: PathBuf,
    /// `None` when the program does not state one that can be read.
    pub version: Option<Version>,
}

impl Agent {
    pub async fn find(&self) -> Result<Option<Installed>, CliError> {
        let Some(program) = on_path(self.command) else {
            return Ok(None);
        };
        let version = stated_version(&program).await?;
        Ok(Some(Installed { program, version }))
    }

    pub fn missing(&self) -> CliError {
        CliError::Failed(format!(
            "{} is not installed: there is no `{}` on the PATH. Its maker's installation page is {}",
            self.title, self.command, self.installation_page
        ))
    }

    /// What to tell a person whose version is not known to work (CDA-2).
    pub fn version_warning(&self, version: Option<Version>) -> Option<String> {
        let checked = written(self.oldest_checked);
        match version {
            Some(version) if version >= self.oldest_checked => None,
            Some(version) => Some(format!(
                "{} {} is older than {checked}, the oldest version this release of anet was checked with; it is started all the same",
                self.title,
                written(version)
            )),
            None => Some(format!(
                "{} did not state its version; this release of anet was checked with {checked} and later",
                self.title
            )),
        }
    }
}

pub fn written([major, minor, patch]: Version) -> String {
    format!("{major}.{minor}.{patch}")
}

fn on_path(command: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .filter(|folder| folder.is_absolute())
        .find_map(|folder| program_in(&folder, command))
}

#[cfg(unix)]
fn program_in(folder: &Path, command: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    const EXECUTABLE_BY_ANYONE: u32 = 0o111;
    let program = folder.join(command);
    std::fs::metadata(&program)
        .is_ok_and(|found| {
            found.is_file() && found.permissions().mode() & EXECUTABLE_BY_ANYONE != 0
        })
        .then_some(program)
}

/// Package managers install an agent as a `.cmd` file.
#[cfg(windows)]
fn program_in(folder: &Path, command: &str) -> Option<PathBuf> {
    ["exe", "cmd", "bat"]
        .into_iter()
        .map(|kind| folder.join(command).with_extension(kind))
        .find(|program| program.is_file())
}

async fn stated_version(program: &Path) -> Result<Option<Version>, CliError> {
    const LONGEST_WAIT: Duration = Duration::from_secs(30);
    let asked = Command::new(program)
        .arg("--version")
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(LONGEST_WAIT, asked).await {
        Ok(answer) => {
            let answer = answer.map_err(io_error("run", program))?;
            Ok(version_in(&String::from_utf8_lossy(&answer.stdout)))
        }
        Err(_no_answer) => Ok(None),
    }
}

fn version_in(text: &str) -> Option<Version> {
    text.split_whitespace().find_map(|word| {
        let release = word.trim_start_matches('v').split(['-', '+']).next()?;
        let numbers: Vec<u32> = release
            .split('.')
            .map(|number| number.parse().ok())
            .collect::<Option<_>>()?;
        numbers.try_into().ok()
    })
}

/// Runs the agent in this terminal and folder until it ends (CDA-6). An
/// interrupt from the keyboard goes to every program of the terminal; this
/// one only takes note, so that the agent decides what it means.
pub async fn run_to_end(mut command: Command, program: &Path) -> Result<i32, CliError> {
    let terminal = Path::new("the terminal");
    let mut interrupts =
        Interrupts::listen().map_err(io_error("listen for Ctrl-C on", terminal))?;
    let mut endings = Endings::listen().map_err(io_error("listen for the end of", terminal))?;
    let mut agent = command
        .kill_on_drop(true)
        .spawn()
        .map_err(io_error("start", program))?;
    loop {
        tokio::select! {
            ended = agent.wait() => {
                return ended.map(exit_code).map_err(io_error("wait for", program));
            }
            interrupted = interrupts.next() => {
                interrupted.map_err(io_error("listen for Ctrl-C on", terminal))?;
            }
            () = endings.next() => endings.pass_on(&agent).map_err(io_error("end", program))?,
        }
    }
}

/// Requests to end this command, which are the agent's to follow.
#[cfg(unix)]
struct Endings {
    terminate: tokio::signal::unix::Signal,
    hang_up: tokio::signal::unix::Signal,
    /// Ctrl-\ reaches the agent from the terminal, as Ctrl-C does.
    quit: tokio::signal::unix::Signal,
}

#[cfg(unix)]
impl Endings {
    fn listen() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self {
            terminate: signal(SignalKind::terminate())?,
            hang_up: signal(SignalKind::hangup())?,
            quit: signal(SignalKind::quit())?,
        })
    }

    async fn next(&mut self) {
        loop {
            tokio::select! {
                _ = self.terminate.recv() => return,
                _ = self.hang_up.recv() => return,
                _ = self.quit.recv() => {}
            }
        }
    }

    fn pass_on(&self, agent: &Child) -> std::io::Result<()> {
        let running = agent
            .id()
            .and_then(|id| i32::try_from(id).ok())
            .and_then(rustix::process::Pid::from_raw);
        match running {
            Some(process) => Ok(rustix::process::kill_process(
                process,
                rustix::process::Signal::TERM,
            )?),
            None => Ok(()),
        }
    }
}

/// Windows ends every program of a console together.
#[cfg(windows)]
struct Endings;

#[cfg(windows)]
impl Endings {
    fn listen() -> std::io::Result<Self> {
        Ok(Self)
    }

    async fn next(&mut self) {
        std::future::pending().await
    }

    fn pass_on(&self, _agent: &Child) -> std::io::Result<()> {
        Ok(())
    }
}

const FAILED: i32 = 1;

/// The agent's own code; for one a signal ended, what a shell would say.
#[cfg(unix)]
fn exit_code(status: ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    const ENDED_BY_SIGNAL: i32 = 128;
    status
        .code()
        .or_else(|| status.signal().map(|signal| ENDED_BY_SIGNAL + signal))
        .unwrap_or(FAILED)
}

#[cfg(windows)]
fn exit_code(status: ExitStatus) -> i32 {
    status.code().unwrap_or(FAILED)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_version_is_read_where_the_agent_states_it() {
        for (text, version) in [
            ("2.1.281 (Claude Code)\n", Some([2, 1, 281])),
            ("codex-cli 0.179.0", Some([0, 179, 0])),
            ("v1.19.6-beta.2", Some([1, 19, 6])),
            ("no version", None),
            ("1.2", None),
            ("", None),
        ] {
            assert_eq!(version_in(text), version, "{text}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_program_is_a_file_that_can_be_run() {
        use std::os::unix::fs::PermissionsExt;
        let folder = anet_test_support::private_temp_dir();
        let program = folder.path().join("agent");
        assert_eq!(program_in(folder.path(), "agent"), None);
        std::fs::write(&program, "").unwrap();
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(program_in(folder.path(), "agent"), None);
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(program_in(folder.path(), "agent"), Some(program));
        std::fs::create_dir(folder.path().join("folder")).unwrap();
        assert_eq!(program_in(folder.path(), "folder"), None);
    }
}

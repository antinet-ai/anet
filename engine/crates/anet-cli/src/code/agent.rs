//! What every coding agent has in common (specs/0171): how it is found,
//! what it needs of a model, and how it is run to its end.

use super::bridge::AgentRoutes;
use crate::chat::Interrupts;
use crate::{CliError, io_error};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::Duration;

/// Major, minor and patch.
pub type Version = [u32; 3];

pub struct Agent {
    /// Its name after `anet code`, and its program's on the `PATH`.
    pub command: &'static str,
    pub title: &'static str,
    pub installation_page: &'static str,
    /// Where another program of its maker holds a copy, below a Mac's folder
    /// of applications.
    pub in_mac_app: Option<&'static str>,
    /// The oldest version this release was checked with.
    pub oldest_checked: Version,
    pub least_context_tokens: u32,
    /// `None` keeps the agent out of signed releases (CDA-24).
    pub proven_with: Option<ProvenModel>,
    pub routes: AgentRoutes,
    /// Variables of this shell that the agent must not see.
    pub not_inherited: &'static [&'static str],
    /// Refuses arguments that would take the agent away from the site.
    pub check_arguments: fn(&[String]) -> Result<(), CliError>,
    pub start: fn(&Launch<'_>) -> Result<Start, CliError>,
}

/// A local model that finished the recorded coding task with an agent, in at
/// least three of five runs (specs/0171, CDA-23, CDA-24).
#[derive(Clone, Copy)]
pub struct ProvenModel {
    pub catalog_name: &'static str,
    /// What it takes of the engine's memory with the agent's least context.
    pub engine_bytes: u64,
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
    /// Settings for a private file, and the option that names the file to
    /// the agent.
    pub settings: Option<SettingsFile>,
    /// Given to the started process alone.
    pub variables: Vec<(&'static str, String)>,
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
    /// Not on the `PATH`, but inside another program.
    pub in_an_app: bool,
    /// `None` when the program does not state one that can be read.
    pub version: Option<Version>,
}

impl Agent {
    pub async fn find(&self) -> Result<Option<Installed>, CliError> {
        let on_path = on_path(self.command);
        let in_an_app = on_path.is_none();
        let Some(program) = on_path.or_else(|| self.in_an_app(&folders_of_applications())) else {
            return Ok(None);
        };
        let version = stated_version(&program).await?;
        Ok(Some(Installed {
            program,
            in_an_app,
            version,
        }))
    }

    fn in_an_app(&self, folders: &[PathBuf]) -> Option<PathBuf> {
        let place = self.in_mac_app?;
        folders
            .iter()
            .map(|folder| folder.join(place))
            .find(|program| can_be_run(program))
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

/// The person's own comes first, as on a `PATH`.
#[cfg(target_os = "macos")]
fn folders_of_applications() -> Vec<PathBuf> {
    let own = std::env::var_os("HOME").map(|home| Path::new(&home).join("Applications"));
    own.into_iter()
        .filter(|folder| folder.is_absolute())
        .chain([PathBuf::from("/Applications")])
        .collect()
}

#[cfg(not(target_os = "macos"))]
fn folders_of_applications() -> Vec<PathBuf> {
    Vec::new()
}

fn on_path(command: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .filter(|folder| folder.is_absolute())
        .find_map(|folder| program_in(&folder, command))
}

#[cfg(unix)]
fn program_in(folder: &Path, command: &str) -> Option<PathBuf> {
    let program = folder.join(command);
    can_be_run(&program).then_some(program)
}

#[cfg(unix)]
fn can_be_run(program: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    const EXECUTABLE_BY_ANYONE: u32 = 0o111;
    std::fs::metadata(program).is_ok_and(|found| {
        found.is_file() && found.permissions().mode() & EXECUTABLE_BY_ANYONE != 0
    })
}

#[cfg(windows)]
fn can_be_run(program: &Path) -> bool {
    program.is_file()
}

/// Package managers install an agent as a `.cmd` file.
#[cfg(windows)]
fn program_in(folder: &Path, command: &str) -> Option<PathBuf> {
    ["exe", "cmd", "bat"]
        .into_iter()
        .map(|kind| folder.join(command).with_extension(kind))
        .find(|program| can_be_run(program))
}

const BRIDGE_HOST: &str = "127.0.0.1";

/// The hosts a proxy is not used for, with the bridge's among them: a proxy
/// would be sent the key and the conversation, and could not reach it.
pub fn hosts_without_a_proxy() -> String {
    let already = ["NO_PROXY", "no_proxy"]
        .into_iter()
        .filter_map(|name| std::env::var(name).ok())
        .find(|hosts| !hosts.trim().is_empty());
    match already {
        Some(hosts) if hosts.trim() == "*" => hosts,
        Some(hosts) => format!("{hosts},{BRIDGE_HOST}"),
        None => BRIDGE_HOST.to_string(),
    }
}

async fn stated_version(program: &Path) -> Result<Option<Version>, CliError> {
    const LONGEST_WAIT: Duration = Duration::from_secs(30);
    const MOST_BYTES: u64 = 4096;
    let asked = Command::new(program)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(io_error("run", program))?;
    let mut asked = Running(asked);
    let Some(output) = asked.0.stdout.take() else {
        return Ok(None);
    };
    let (sender, answer) = tokio::sync::oneshot::channel();
    // Not one of the runtime's threads, whose end this command would await:
    // a program the agent left behind can hold the output open.
    std::thread::spawn(move || {
        let mut text = Vec::new();
        let read = output.take(MOST_BYTES).read_to_end(&mut text);
        let _ = sender.send(read.map(|_| text));
    });
    match tokio::time::timeout(LONGEST_WAIT, answer).await {
        Ok(Ok(text)) => {
            let text = text.map_err(io_error("read the version of", program))?;
            Ok(version_in(&String::from_utf8_lossy(&text)))
        }
        Ok(Err(_)) | Err(_) => Ok(None),
    }
}

/// A started program, which does not outlive this command's interest in it.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        if let Err(error) = self.0.kill().and_then(|()| self.0.wait()) {
            tracing::warn!(%error, "a started program could not be ended");
        }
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
    const BETWEEN_LOOKS: Duration = Duration::from_millis(50);
    let terminal = Path::new("the terminal");
    let mut interrupts =
        Interrupts::listen().map_err(io_error("listen for Ctrl-C on", terminal))?;
    let mut endings = Endings::listen().map_err(io_error("listen for the end of", terminal))?;
    let mut agent = Running(command.spawn().map_err(io_error("start", program))?);
    // A thread that waits would free the agent's process id for another
    // program, which could then be sent what is passed on here.
    let mut looks = tokio::time::interval(BETWEEN_LOOKS);
    loop {
        tokio::select! {
            _ = looks.tick() => {
                if let Some(ended) = agent.0.try_wait().map_err(io_error("wait for", program))? {
                    return Ok(exit_code(ended));
                }
            }
            interrupted = interrupts.next() => {
                interrupted.map_err(io_error("listen for Ctrl-C on", terminal))?;
            }
            () = endings.next() => endings.pass_on(&agent.0).map_err(io_error("end", program))?,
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
        let process = rustix::process::Pid::from_child(agent);
        Ok(rustix::process::kill_process(
            process,
            rustix::process::Signal::TERM,
        )?)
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
    #[cfg(unix)]
    #[test]
    fn a_copy_inside_an_app_is_found_in_the_first_folder_that_has_it() {
        use std::os::unix::fs::PermissionsExt;
        let place = anet_test_support::private_temp_dir();
        let folders = [place.path().join("own"), place.path().join("shared")];
        let codex = super::super::codex::CODEX;
        assert_eq!(codex.in_an_app(&folders), None);
        for folder in folders.iter().rev() {
            let program = folder.join(codex.in_mac_app.unwrap());
            std::fs::create_dir_all(program.parent().unwrap()).unwrap();
            std::fs::write(&program, "").unwrap();
            std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(codex.in_an_app(&folders), Some(program));
        }
        assert_eq!(super::super::claude::CLAUDE.in_an_app(&folders), None);
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn a_program_is_asked_for_its_version() {
        use std::os::unix::fs::PermissionsExt;
        let folder = anet_test_support::private_temp_dir();
        let program = folder.path().join("agent");
        for (script, version) in [
            ("echo 1.2.3; echo noise >&2; exit 0", Some([1, 2, 3])),
            ("exit 1", None),
        ] {
            std::fs::write(&program, format!("#!/bin/sh\n{script}\n")).unwrap();
            std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(stated_version(&program).await.unwrap(), version, "{script}");
        }
    }
}

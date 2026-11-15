//! The daemon's lifecycle from the CLI: `anet-typed serve`, a client for `ANET_TYPED_HOST` that starts
//! `anet-typed serve` in the background when nothing answers there (as the Ollama CLI starts its
//! server), and `anet-typed stop` without a model, which stops that server again.
//!
//! A running server records its process ID in `~/.anet-typed/server.<port>.pid`. Only its owner can
//! read that file and signal the process, so `anet-typed stop` never stops another user's server,
//! such as the Linux systemd service.

use std::io::ErrorKind;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anet_typed_api::Client;
use anet_typed_api::host::Host;
use anet_typed_server::config::ServerConfig;
use anet_typed_server::http::{Listeners, serve_bound};
use anyhow::{Context, Result, bail};

/// `~/.anet-typed`, where logs and REPL history live.
pub fn home() -> PathBuf {
    dirs::home_dir().unwrap_or_default().join(".anet-typed")
}

/// A client for a running daemon, starting one if `ANET_TYPED_HOST` is local and nothing answers.
pub async fn client() -> Result<Client> {
    let client = Client::from_env()?;
    if client.heartbeat().await.is_ok() {
        return Ok(client);
    }
    let host = Host::from_env()?;
    if !host.is_local() {
        bail!(
            "could not connect to anet-typed at {}; is `anet-typed serve` running there?",
            client.base_url()
        );
    }
    let log = start_server()?;
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if client.heartbeat().await.is_ok() {
            return Ok(client);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    bail!(
        "started `anet-typed serve`, but it did not answer at {} within 30 s; see {}",
        client.base_url(),
        log.display()
    )
}

/// Spawn `anet-typed serve` detached from this terminal, logging to `server.log` in `ANET_TYPED_LOG_DIR`
/// (default `~/.anet-typed/logs`). Its stdout and stderr go there, so the variable is not passed on:
/// the server would otherwise open the same file a second time and write every line twice.
fn start_server() -> Result<PathBuf> {
    crate::development::require_development_switch("starting the anet-typed daemon")?;
    let exe = std::env::current_exe().context("locating the anet-typed executable")?;
    let dir = std::env::var_os("ANET_TYPED_LOG_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join("logs"));
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let path = dir.join("server.log");
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("opening {}", path.display()))?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("serve")
        .env_remove("ANET_TYPED_LOG_DIR")
        .stdin(std::process::Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    // Its own process group: Ctrl-C in this terminal must not stop the daemon.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    // No console window, and not tied to this one.
    #[cfg(windows)]
    {
        std::os::windows::process::CommandExt::creation_flags(
            &mut cmd,
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW,
        );
        keep_std_handles_private();
    }
    cmd.spawn().context("starting `anet-typed serve`")?;
    Ok(path)
}

/// `anet-typed serve`: bind `ANET_TYPED_HOST`, record the process ID, serve until Ctrl-C or SIGTERM.
pub async fn serve(config: ServerConfig) -> Result<()> {
    crate::development::require_development_switch("anet-typed serve")?;
    let listeners = match Listeners::bind(&config.host).await {
        Ok(l) => l,
        Err(e) if e.kind() == ErrorKind::AddrInUse => bail!(in_use(&config.host).await),
        Err(e) => {
            return Err(e).with_context(|| format!("listening on {}", config.host.bind_addr()));
        }
    };
    let pid_file = pid_path(config.host.port);
    let wrote = std::fs::create_dir_all(home())
        .and_then(|()| std::fs::write(&pid_file, format!("{}\n", std::process::id())));
    if let Err(e) = &wrote {
        tracing::warn!(
            "could not write {}: {e}; `anet-typed stop` will not find this server",
            pid_file.display()
        );
    }
    let served = serve_bound(config, listeners).await;
    if wrote.is_ok() {
        let _ = std::fs::remove_file(&pid_file);
    }
    Ok(served?)
}

/// Why `anet-typed serve` cannot bind `host`: an anet-typed server already runs there, or another program
/// holds the port.
async fn in_use(host: &Host) -> String {
    let url = host.base_url();
    let running = match Client::new(&url) {
        Ok(c) => c.version().await.ok().map(|v| v.version),
        Err(_) => None,
    };
    let Some(version) = running else {
        return format!(
            "{} is already in use by another program. Run anet-typed on another port, for example:\n  \
             ANET_TYPED_HOST=127.0.0.1:{} anet-typed serve",
            host.bind_addr(),
            host.port.wrapping_add(1)
        );
    };
    let stop = if own_server(host.port).is_some() {
        "stop it first with `anet-typed stop`"
    } else {
        "stop it first; it runs as another user, such as the systemd service \
         (sudo systemctl stop anet-typed)"
    };
    format!(
        "anet-typed {version} is already running at {url}, so you can use it right away, for \
         example: anet-typed run laya\n\
         To run the server in this terminal instead, {stop}."
    )
}

/// `anet-typed stop` without a model: stop this user's server at `ANET_TYPED_HOST`, which unloads every
/// model. Does nothing when no server is running.
pub async fn stop_server() -> Result<()> {
    let host = Host::from_env()?;
    let client = Client::from_env()?;
    let Ok(version) = client.version().await.map(|v| v.version) else {
        println!("anet-typed is not running at {}", client.base_url());
        return Ok(());
    };
    if !host.is_local() {
        bail!(
            "`anet-typed stop` stops a server on this machine; {} is not local",
            client.base_url()
        );
    }
    let Some(pid) = own_server(host.port) else {
        bail!(
            "anet-typed {version} at {} was not started by you, so `anet-typed stop` cannot stop it. \
             If it is the systemd service: sudo systemctl stop anet-typed",
            client.base_url()
        );
    };
    terminate(pid)?;
    // The server finishes open requests (up to 5 s) and stops its runners before it exits.
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if client.heartbeat().await.is_err() {
            println!("Stopped anet-typed {version}");
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    bail!(
        "sent anet-typed (process {pid}) the signal to stop, but it is still answering after 15 s"
    )
}

/// `~/.anet-typed/server.<port>.pid`.
fn pid_path(port: u16) -> PathBuf {
    home().join(format!("server.{port}.pid"))
}

/// The process ID in this user's PID file for `port`, if that process is still `anet-typed serve`.
/// A stale file (the server crashed, or the ID now belongs to another program) is removed.
fn own_server(port: u16) -> Option<u32> {
    let path = pid_path(port);
    let pid = std::fs::read_to_string(&path)
        .ok()?
        .trim()
        .parse::<u32>()
        .ok();
    match pid {
        Some(pid) if is_anet_typed_serve(pid) => Some(pid),
        _ => {
            let _ = std::fs::remove_file(&path);
            None
        }
    }
}

/// Whether process `pid` runs `anet-typed serve`, from its command line as `ps` prints it.
#[cfg(unix)]
fn is_anet_typed_serve(pid: u32) -> bool {
    let Ok(out) = std::process::Command::new("ps")
        .args(["-o", "command=", "-p", &pid.to_string()])
        .output()
    else {
        return false;
    };
    let command = String::from_utf8_lossy(&out.stdout);
    let mut args = command.split_whitespace();
    let exe = args.next().unwrap_or_default();
    exe.rsplit('/').next() == Some("anet-typed") && args.next() == Some("serve")
}

/// Whether process `pid` is `anet-typed.exe`, from `tasklist` (which has no command lines).
#[cfg(windows)]
fn is_anet_typed_serve(pid: u32) -> bool {
    let Ok(out) = std::process::Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .output()
    else {
        return false;
    };
    // "anet-typed.exe","1234","Console","1","12,345 K"
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .any(|l| l.to_ascii_lowercase().starts_with("\"anet-typed.exe\","))
}

#[cfg(not(any(unix, windows)))]
fn is_anet_typed_serve(_pid: u32) -> bool {
    false
}

/// Ask `pid` to shut down gracefully (SIGTERM), as systemd and Ctrl-C do.
#[cfg(unix)]
fn terminate(pid: u32) -> Result<()> {
    let status = std::process::Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status()
        .context("running kill")?;
    if !status.success() {
        bail!("could not signal anet-typed (process {pid}) to stop");
    }
    Ok(())
}

/// End `pid` and its runners. A detached process on Windows has no console to receive Ctrl-C,
/// so this is not graceful: requests in flight fail.
#[cfg(windows)]
fn terminate(pid: u32) -> Result<()> {
    let status = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .stdout(std::process::Stdio::null())
        .status()
        .context("running taskkill")?;
    if !status.success() {
        bail!("could not stop anet-typed (process {pid})");
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn terminate(pid: u32) -> Result<()> {
    bail!("cannot stop anet-typed (process {pid}) on this platform")
}

/// Windows hands a new process every inheritable handle of its parent, not only the ones given as
/// its stdio. The server outlives this command, so if it inherited this command's stdout (a pipe
/// when a script or app captures `anet-typed pull`), the reader would wait for the server to exit
/// before it saw end-of-file. Our own standard handles are therefore made non-inheritable before
/// the spawn; the server still gets its log file, which std duplicates for it explicitly.
#[cfg(windows)]
fn keep_std_handles_private() {
    type Handle = *mut std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(which: u32) -> Handle;
        fn SetHandleInformation(handle: Handle, mask: u32, flags: u32) -> i32;
    }
    const STD_HANDLES: [u32; 3] = [-10i32 as u32, -11i32 as u32, -12i32 as u32]; // input, output, error
    const HANDLE_FLAG_INHERIT: u32 = 0x1;
    for which in STD_HANDLES {
        // SAFETY: plain Win32 calls on this process's own standard handles; a null or invalid
        // handle (no console) just makes SetHandleInformation fail, which is fine.
        unsafe {
            let handle = GetStdHandle(which);
            if !handle.is_null() && handle as isize != -1 {
                SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0);
            }
        }
    }
}

// Process creation flags (winbase.h).
#[cfg(windows)]
const DETACHED_PROCESS: u32 = 0x0000_0008;
#[cfg(windows)]
const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn recognises_only_anet_typed_serve() {
        // This test binary is not `anet-typed serve`, and neither is a process that does not exist.
        assert!(!is_anet_typed_serve(std::process::id()));
        assert!(!is_anet_typed_serve(u32::MAX - 1));
    }
}

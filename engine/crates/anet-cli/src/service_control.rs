//! A personal site's service in the background (specs/0147, TWI-1;
//! specs/0156, CMD-10 to CMD-14, CMD-17): started when a command needs it,
//! replaced when another build of anet left it running, and stopped.

use crate::command_lock::CommandLock;
use crate::personal::PersonalSetup;
use crate::site_home::SiteHome;
use crate::{CliError, Options, io_error, personal, setup};
use anet_trust::{AccessControl, SecurityLog};
use antinet::{AntinetError, Client, ConnectOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[cfg(windows)]
mod detached;

/// The options before the site's home.
const SERVE_IN_BACKGROUND: [&str; 3] = ["serve", "--started-by-command", "--home"];
const SERVICE_LOG: &str = "service.log";
const SERVICE_START_LIMIT: Duration = Duration::from_secs(60);
/// A service finishes the answers in progress before it ends.
const SERVICE_STOP_LIMIT: Duration = Duration::from_secs(120);
/// How often a command looks for a service that goes away under it. One
/// that a question itself brings down is so reported and not started for ever.
const MOST_LOOKS: u32 = 3;
const SERVICE_LOCK: &str = ".start-lock";
/// The longest another command may take to replace the service, and some.
const SERVICE_TURN_LIMIT: Duration =
    Duration::from_secs(SERVICE_STOP_LIMIT.as_secs() + SERVICE_START_LIMIT.as_secs() + 30);
const POLL: Duration = Duration::from_millis(50);

/// Whether a service answers on `socket`: a whole health request is sent,
/// so the service can identify the caller and logs no refused peer.
pub fn service_answers(socket: &Path) -> bool {
    const HEALTH: &[u8] = b"GET /health HTTP/1.1\r\nHost: anet\r\nConnection: close\r\n\r\n";
    let answer = |stream: &mut dyn ReadWrite| -> bool {
        let mut status = [0u8; 12];
        stream.write_all(HEALTH).is_ok()
            && stream.read_exact(&mut status).is_ok()
            && status.starts_with(b"HTTP/1.1 200")
    };
    #[cfg(unix)]
    {
        match std::os::unix::net::UnixStream::connect(socket) {
            Ok(mut stream) => answer(&mut stream),
            Err(_) => false,
        }
    }
    #[cfg(windows)]
    {
        match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(socket)
        {
            Ok(mut pipe) => answer(&mut pipe),
            Err(_) => false,
        }
    }
}

trait ReadWrite: std::io::Read + Write {}
impl<T: std::io::Read + Write> ReadWrite for T {}

/// The personal site a command works with, unless a socket was named, which
/// is then used as it is.
fn own_site(options: &Options) -> Result<Option<SiteHome>, CliError> {
    if options.socket.is_some() || std::env::var_os("ANET_SOCKET").is_some() {
        return Ok(None);
    }
    options.personal_home()
}

/// Whether this account has no site at all and named no service, so there
/// is nothing a command could reach but a system service (CMD-13).
pub fn no_site_here(options: &Options) -> Result<bool, CliError> {
    if options.socket.is_some() || std::env::var_os("ANET_SOCKET").is_some() {
        return Ok(false);
    }
    let home = SiteHome::find(options.home.as_deref())?;
    match std::fs::symlink_metadata(home.root()) {
        Ok(_) => Ok(false),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(source) => Err(io_error("inspect", home.root())(source)),
    }
}

/// A personal site exists and its service answers, when the account has
/// no other site to use (TWI-1). A site the person named or the system
/// service is used as it is.
pub async fn ensure_site(options: &Options) -> Result<(), CliError> {
    if options.socket.is_some() || std::env::var_os("ANET_SOCKET").is_some() {
        return Ok(());
    }
    let home = SiteHome::find(options.home.as_deref())?;
    if std::fs::symlink_metadata(home.root()).is_err() {
        if Path::new(antinet::DEFAULT_SOCKET).exists() {
            return Ok(());
        }
        match tokio::task::block_in_place(|| personal::create_personal_site(&home)) {
            Ok(PersonalSetup::Made) => {
                eprintln!("anet: set up a personal site in {}", home.root().display());
            }
            // Another command was quicker, and its site is used.
            Ok(PersonalSetup::MadeByAnother) | Err(CliError::SiteExists(_)) => {}
            Err(error) => return Err(error),
        }
    } else {
        tokio::task::block_in_place(|| setup::wait_for_setup_in(&home))?;
    }
    if personal::is_personal(&home) {
        ensure_service(&home).await?;
    }
    Ok(())
}

/// The service of a personal site that is already set up answers (CMD-12).
pub async fn ensure_own_service(options: &Options) -> Result<(), CliError> {
    match own_site(options)? {
        Some(home) => ensure_service(&home).await,
        None => Ok(()),
    }
}

/// A signed-in connection to the service, which is started where none runs
/// (CMD-12). The service may end between the look at it and the connection,
/// as when `anet stop` is typed beside this command, and its socket then
/// lies there with nobody behind it. So only an answer on the connection
/// itself counts, and without one the service is looked for again, in turn
/// (specs/0206, SAM-4).
pub async fn connect_to_service(options: &Options) -> Result<Client, CliError> {
    let mut looks = 1;
    loop {
        ensure_own_service(options).await?;
        match open_answering_connection(options).await {
            Ok(client) => return crate::sign_in(client, options).await,
            Err(error) if may_look_again(options, &error, looks)? => looks += 1,
            Err(error) => return Err(error),
        }
    }
}

/// The answer to a question that changes nothing. It is asked again when the
/// service ended before it answered; a command that changes something
/// reports that instead, since it cannot know what was done.
pub async fn ask_service<Answer>(
    options: &Options,
    ask: impl AsyncFn(&mut Client) -> Result<Answer, AntinetError>,
) -> Result<Answer, CliError> {
    let mut looks = 1;
    loop {
        let mut client = connect_to_service(options).await?;
        match ask(&mut client).await.map_err(CliError::from) {
            Ok(answer) => return Ok(answer),
            // Nobody is asked for a password twice.
            Err(error) if options.person.is_none() && may_look_again(options, &error, looks)? => {
                looks += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

async fn open_answering_connection(options: &Options) -> Result<Client, CliError> {
    let mut client = crate::open_connection(options).await?;
    client.request_json("GET", "/health", None).await?;
    Ok(client)
}

/// Whether the error is that of a service that went away, and the service
/// is this command's own to start.
fn may_look_again(options: &Options, error: &CliError, looks: u32) -> Result<bool, CliError> {
    let went_away = matches!(
        error,
        CliError::Client(AntinetError::Connect { .. } | AntinetError::Connection { .. })
    );
    Ok(went_away && looks < MOST_LOOKS && own_site(options)?.is_some())
}

/// Whether a command that starts nothing finds its site's service stopped
/// (CMD-12). A site that is not personal is asked, and answers for itself.
pub fn own_service_is_stopped(options: &Options) -> Result<bool, CliError> {
    match own_site(options)? {
        Some(home) => Ok(!service_answers(&personal::socket_path(&home)?)),
        None => Ok(false),
    }
}

async fn ensure_service(home: &SiteHome) -> Result<(), CliError> {
    let socket = personal::socket_path(home)?;
    if answers_as_it_is(&socket).await? {
        return Ok(());
    }
    let _turn = take_service_turn(home).await?;
    if service_answers(&socket) {
        if !replaces_running_service(&socket).await? {
            return Ok(());
        }
        eprintln!("anet: another build of anet is running the service; restarting it");
        ask_to_stop(&socket).await?;
        wait_until_stopped(home).await?;
    }
    start(home, &socket).await
}

/// Whether a service answers and is used as it is. One that another command
/// ends while it is asked counts as none.
async fn answers_as_it_is(socket: &Path) -> Result<bool, CliError> {
    if !service_answers(socket) {
        return Ok(false);
    }
    match replaces_running_service(socket).await {
        Ok(replaced) => Ok(!replaced),
        Err(_) if !service_answers(socket) => Ok(false),
        Err(error) => Err(error),
    }
}

/// One command at a time starts, replaces or stops the service, and the
/// others then find what it did (specs/0206, SAM-4).
async fn take_service_turn(home: &SiteHome) -> Result<CommandLock, CliError> {
    CommandLock::take_in_turn(
        &home.root().join(SERVICE_LOCK),
        SERVICE_TURN_LIMIT,
        "starting or stopping the service",
    )
    .await
}

/// Whether the service answering on `socket` was started in the background
/// by another build and can be replaced now (CMD-14). When it cannot, the
/// person is told which one answers.
async fn replaces_running_service(socket: &Path) -> Result<bool, CliError> {
    let status = connect(socket).await?.status().await?;
    let Some(build) = status["build"].as_str() else {
        eprintln!(
            "anet: a service from an older release is still running and answers this command; it is replaced once it ends, at the latest when the computer restarts"
        );
        return Ok(false);
    };
    if build == anet_serve::build_mark()? {
        return Ok(false);
    }
    // A service someone runs in a terminal, perhaps with options of its
    // own, is theirs to stop.
    if status["background"] != true {
        eprintln!(
            "anet: a service another build of anet runs in a terminal answers this command; `anet stop` ends it"
        );
        return Ok(false);
    }
    if requests_in_progress(&status) > 0 {
        eprintln!(
            "anet: the service still runs another build of anet and is answering requests; it is replaced by the next command after them"
        );
        return Ok(false);
    }
    Ok(true)
}

pub fn requests_in_progress(status: &serde_json::Value) -> u64 {
    let answering: u64 = status["loaded"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|model| model["in_flight"].as_u64())
        .sum();
    answering.saturating_add(status["waiting"].as_u64().unwrap_or(0))
}

async fn connect(socket: &Path) -> Result<Client, CliError> {
    Ok(Client::connect(&ConnectOptions {
        socket: Some(socket.to_path_buf()),
        ..ConnectOptions::default()
    })
    .await?)
}

async fn ask_to_stop(socket: &Path) -> Result<(), CliError> {
    let answer = connect(socket)
        .await?
        .request_json("POST", "/v1/service/stop", None)
        .await;
    match answer {
        Ok(_) => Ok(()),
        // Releases before specs/0156 have no such route.
        Err(AntinetError::Refused { status: 404, .. }) => Err(CliError::Failed(
            "the running service is from an older release, which cannot be asked to stop; end its `anet serve` process, or restart the computer, and the next command starts this release's".to_string(),
        )),
        Err(error) => Err(error.into()),
    }
}

/// `anet stop` alone (CMD-10). Returns whether a service was running.
pub async fn stop_service(options: &Options) -> Result<bool, CliError> {
    let Some(home) = own_site(options)? else {
        return Err(CliError::Failed(
            "anet stop ends a personal site's service; a system service is stopped with the operating system's service manager (`sudo systemctl stop anet`, or `sc stop anet` on Windows)".to_string(),
        ));
    };
    let socket = personal::socket_path(&home)?;
    let _turn = take_service_turn(&home).await?;
    if !service_answers(&socket) {
        return Ok(false);
    }
    ask_to_stop(&socket).await?;
    wait_until_stopped(&home).await?;
    Ok(true)
}

/// Waits until the service's process has let go of the site: its socket
/// goes a moment before that, and a service started in between would find
/// the site in use.
async fn wait_until_stopped(home: &SiteHome) -> Result<(), CliError> {
    let asked = Instant::now();
    while AccessControl::is_in_use(&home.access())? || SecurityLog::is_in_use(&home.security_log())?
    {
        if asked.elapsed() > SERVICE_STOP_LIMIT {
            return Err(CliError::Failed(format!(
                "the service was asked to stop and is still finishing after {} s; see {}",
                SERVICE_STOP_LIMIT.as_secs(),
                home.root().join(SERVICE_LOG).display()
            )));
        }
        tokio::time::sleep(POLL).await;
    }
    Ok(())
}

/// The service's log, readable by its owner alone; one an earlier release
/// created under the account's own mask is made so (CMD-17).
fn open_service_log(path: &Path) -> Result<std::fs::File, CliError> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        const OWNER_ONLY: u32 = 0o600;
        options.mode(OWNER_ONLY).custom_flags(libc::O_NOFOLLOW);
        let log = options.open(path).map_err(io_error("open", path))?;
        log.set_permissions(std::fs::Permissions::from_mode(OWNER_ONLY))
            .map_err(io_error("protect", path))?;
        Ok(log)
    }
    // On Windows the file takes the access list of the site's private home.
    #[cfg(windows)]
    {
        options.open(path).map_err(io_error("open", path))
    }
}

/// Starts the personal site's service in the background and waits until it
/// answers (TWI-1). Its output goes to `service.log` in the home.
async fn start(home: &SiteHome, socket: &Path) -> Result<(), CliError> {
    let log_path: PathBuf = home.root().join(SERVICE_LOG);
    let log = open_service_log(&log_path)?;
    let executable =
        std::env::current_exe().map_err(io_error("find", Path::new("the anet executable")))?;
    let mut child = spawn_service(&executable, home.root(), log)?;
    eprintln!("anet: starting the service for {}", home.root().display());
    let started = Instant::now();
    while started.elapsed() < SERVICE_START_LIMIT {
        if service_answers(socket) {
            return say_where_apps_cannot_reach_it(socket).await;
        }
        if let Some(status) = child
            .try_wait()
            .map_err(io_error("watch", Path::new("anet serve")))?
        {
            return Err(CliError::Failed(format!(
                "the service stopped ({status}) before it answered; see {}",
                log_path.display()
            )));
        }
        tokio::time::sleep(POLL).await;
    }
    Err(CliError::Failed(format!(
        "the service did not answer within {} s; see {}",
        SERVICE_START_LIMIT.as_secs(),
        log_path.display()
    )))
}

/// Another local model service often holds the address apps expect one at,
/// and would answer them in anet's place (specs/0196, LAM-6).
async fn say_where_apps_cannot_reach_it(socket: &Path) -> Result<(), CliError> {
    let status = connect(socket).await?.status().await?;
    if status["apps"]["open"] == false
        && let Some(why) = crate::models::apps_line(&status)
    {
        eprintln!("anet: {why}");
    }
    Ok(())
}

/// The service outlives this command and the terminal it ran in.
#[cfg(unix)]
fn spawn_service(
    executable: &Path,
    home: &Path,
    log: std::fs::File,
) -> Result<std::process::Child, CliError> {
    use std::os::unix::process::CommandExt;
    let errors = log
        .try_clone()
        .map_err(io_error("open", Path::new("the service's log")))?;
    std::process::Command::new(executable)
        .args(SERVE_IN_BACKGROUND)
        .arg(home)
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(errors)
        .process_group(0)
        .spawn()
        .map_err(io_error("start", Path::new("anet serve")))
}

/// The service outlives this command and the terminal it ran in.
#[cfg(windows)]
fn spawn_service(
    executable: &Path,
    home: &Path,
    log: std::fs::File,
) -> Result<detached::DetachedProcess, CliError> {
    let mut arguments = SERVE_IN_BACKGROUND.map(std::ffi::OsStr::new).to_vec();
    arguments.push(home.as_os_str());
    detached::start(executable, &arguments, &log)
        .map_err(io_error("start", Path::new("anet serve")))
}

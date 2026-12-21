//! The personal site (specs/0147, TWI-1, TWI-3, TWI-10, TWI-14): created
//! without a name, a password or a key to copy, signed into as the
//! computer account that created it, served from its own home, and turned
//! into an enterprise site with `anet setup --enterprise`.

use crate::home::SiteHome;
use crate::setup::{
    check_home_is_new, move_into_place, read_admin_name, remove_created, remove_cut_off_staging,
    staging_home,
};
use crate::{CliError, io_error};
use anet_access::{site_key, terminal};
use anet_records::DecisionRecords;
use anet_trust::store::{
    create_private_file, create_private_folder, ensure_ancestors_protected, open_private_directory,
};
use anet_trust::{
    AccessConfig, AccessControl, PeerAccount, PeerIdentity, SecurityEvent, SecurityEventKind,
    SecurityLog, SecurityLogConfig, ServeDevice, Session,
};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

const SOURCE: &str = "anet-cli";
/// The site's one person, who holds every role.
const OWNER: &str = "owner";
/// Marks a home as a personal site, so the command and the service find
/// its socket in the home rather than the system's.
const PERSONAL_MARKER: &str = "personal";
/// The two logs' initial keys, readable by the owner's account only
/// (TWI-3); an enterprise site hands them to its auditor instead.
const AUDITOR_KEYS: &str = "auditor-keys";
const SERVICE_LOG: &str = "service.log";
const SERVICE_START_LIMIT: Duration = Duration::from_secs(60);
/// A personal site's engine may use this share of the installed memory;
/// the rest stays for the operating system and the person's other work.
const PERSONAL_MEMORY_PERCENT: u64 = 75;

/// The memory budget of a personal site's service, in MiB: three quarters
/// of what is installed, and never less than the enterprise floor's share.
pub fn personal_memory_mib(floor_mib: u64) -> Result<u64, CliError> {
    let installed = anet_host::installed_memory_bytes()
        .map_err(io_error("read", Path::new("the installed memory")))?;
    Ok(((installed >> 20) * PERSONAL_MEMORY_PERCENT / 100).max(floor_mib))
}

pub fn is_personal(home: &SiteHome) -> bool {
    std::fs::symlink_metadata(home.root().join(PERSONAL_MARKER))
        .is_ok_and(|metadata| metadata.is_file())
}

/// Where a personal site's service listens: a socket in its private home,
/// so no other account can reach it, or on Windows a pipe named for the
/// account.
pub fn socket_path(home: &SiteHome) -> Result<PathBuf, CliError> {
    #[cfg(unix)]
    {
        Ok(home.root().join("anet.sock"))
    }
    #[cfg(windows)]
    {
        let _ = home;
        match current_account()? {
            PeerAccount::Windows { sid } => Ok(PathBuf::from(format!(r"\\.\pipe\anet-{sid}"))),
            other => Err(CliError::Usage(format!("{other} is not a Windows account"))),
        }
    }
}

fn current_account() -> Result<PeerAccount, CliError> {
    PeerAccount::current().map_err(io_error("read", Path::new("this process's account")))
}

fn this_process() -> Result<PeerIdentity, CliError> {
    Ok(PeerIdentity {
        account: current_account()?,
        pid: Some(std::process::id()),
        network_address: None,
    })
}

pub fn create_personal_site(home: &SiteHome) -> Result<(), CliError> {
    create_missing_parents(home)?;
    let home_exists = check_home_is_new(home)?;
    let account = current_account()?;
    let (serve_device, device_note) = anet_serve::new_site_device();
    let staging = staging_home(home)?;
    remove_cut_off_staging(&staging)?;
    let built = create(&staging, account, serve_device)
        .and_then(|()| move_into_place(&staging, home, home_exists));
    if let Err(source) = built {
        let left_behind = remove_created(&[staging.root().to_path_buf()]);
        return Err(CliError::SetupFailed {
            source: Box::new(source),
            left_behind,
        });
    }
    eprintln!("anet: {device_note}");
    Ok(())
}

/// The folders above the home that do not exist yet, such as `anet` in the
/// platform's data folder on a machine's first run (specs/0151, QIN-1).
/// The folders already there are checked as they are for the home itself
/// before anything is made, and each new one is private to this account.
fn create_missing_parents(home: &SiteHome) -> Result<(), CliError> {
    let Some(parent) = home.root().parent() else {
        return Ok(());
    };
    let mut missing = Vec::new();
    for ancestor in parent.ancestors() {
        if ancestor.as_os_str().is_empty() {
            break;
        }
        match std::fs::symlink_metadata(ancestor) {
            Ok(_) => break,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => missing.push(ancestor),
            Err(source) => {
                return Err(CliError::Io {
                    action: "inspect",
                    path: ancestor.to_path_buf(),
                    source,
                });
            }
        }
    }
    let Some(topmost_missing) = missing.last() else {
        return Ok(());
    };
    let existing = match topmost_missing.parent() {
        Some(existing) if !existing.as_os_str().is_empty() => existing,
        _ => Path::new("."),
    };
    let existing = std::fs::canonicalize(existing).map_err(io_error("resolve", existing))?;
    let name = topmost_missing.file_name().ok_or_else(|| {
        CliError::Usage(format!(
            "{} does not name a folder",
            topmost_missing.display()
        ))
    })?;
    ensure_ancestors_protected(&existing.join(name))?;
    for folder in missing.iter().rev() {
        create_private_folder(folder)?;
    }
    Ok(())
}

fn create(
    home: &SiteHome,
    account: PeerAccount,
    serve_device: ServeDevice,
) -> Result<(), CliError> {
    create_private_folder(home.root())?;
    open_private_directory(home.root())?;
    let log_directory = home.security_log();
    create_private_folder(&log_directory)?;
    let (log, security_log_key) = SecurityLog::create(SecurityLogConfig::new(&log_directory))?;
    let site_key = site_key::create_site_key_file(&home.site_key_file())?;
    let access_directory = home.access();
    create_private_folder(&access_directory)?;
    let access = AccessControl::create_personal(
        AccessConfig::new(&access_directory, site_key.clone(), Arc::clone(&log))
            .with_serve_device(serve_device),
        OWNER,
        account,
    )?;
    let session = access.login_bound(&this_process()?, None)?;
    access.create_site_signing_key(&session)?;
    create_private_folder(&home.models())?;
    let records_directory = home.records();
    create_private_folder(&records_directory)?;
    let retention_days = access.settings().serve.records_retention_days;
    let (records, records_key) = DecisionRecords::create(
        &records_directory,
        site_key,
        retention_days,
        Arc::clone(&access),
    )?;
    log.record(
        SecurityEvent::new(SecurityEventKind::RecordsCreated, SOURCE)
            .field("records_log_id", records_key.log_id())
            .field("retention_days", u64::from(retention_days))
            .field("principal", access.pseudonym(OWNER)?),
    )?;
    let keys = format!(
        "security log {}: {}\ndecision records {}: {}\n",
        security_log_key.log_id(),
        *security_log_key.to_hex(),
        records_key.log_id(),
        *records_key.to_hex()
    );
    write_private(&home.root().join(AUDITOR_KEYS), keys.as_bytes())?;
    write_private(&home.root().join(PERSONAL_MARKER), b"personal\n")?;
    access.logout(&session)?;
    drop(records);
    drop(access);
    drop(log);
    Ok(())
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    let mut file = create_private_file(path)?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(io_error("write", path))
}

/// `anet audit keys`: the two logs' initial keys of a personal site, which
/// `anet-audit verify` needs (TWI-3).
pub fn audit_keys(home: &SiteHome) -> Result<(), CliError> {
    if !is_personal(home) {
        return Err(CliError::Usage(
            "an enterprise site's auditor keys were handed to its auditor at setup and are not kept on the machine".to_string(),
        ));
    }
    let path = home.root().join(AUDITOR_KEYS);
    let keys = anet_trust::protected_file::read_protected_file(&path, 4096)?;
    std::io::stdout()
        .write_all(&keys)
        .map_err(io_error("write to", Path::new("standard output")))
}

/// `anet setup --enterprise` on a personal site (TWI-10): an administrator
/// with a password replaces the owner, the auditor keys are handed out and
/// taken off the machine, and the models, logs and records stay.
pub fn become_enterprise(home: &SiteHome, admin: Option<&str>) -> Result<(), CliError> {
    if service_answers(&socket_path(home)?) {
        return Err(CliError::Usage(
            "stop the running anet service first; the site changes while nothing uses it"
                .to_string(),
        ));
    }
    let admin = match admin {
        Some(admin) => admin.to_string(),
        None => read_admin_name()?,
    };
    let password = terminal::read_new_password(&format!("Password for {admin}"))?;
    let site_key = site_key::read_site_key(&home.site_key_file())?;
    let log = SecurityLog::open(SecurityLogConfig::new(home.security_log()))?;
    let access = AccessControl::open(AccessConfig::new(home.access(), site_key, log))?;
    let owner: Session = access.login_bound(&this_process()?, None)?;
    let keys_path = home.root().join(AUDITOR_KEYS);
    let keys = anet_trust::protected_file::read_protected_file(&keys_path, 4096)?;
    access.become_enterprise(&owner, &admin, &password)?;
    eprintln!(
        "anet: give the two keys below to the site's auditor and keep them off this machine. Nothing on it can produce them again, and `anet-audit verify` needs them to check the logs."
    );
    std::io::stdout()
        .write_all(&keys)
        .and_then(|()| std::io::stdout().flush())
        .map_err(io_error("write to", Path::new("standard output")))?;
    std::fs::remove_file(&keys_path).map_err(io_error("remove", &keys_path))?;
    let marker = home.root().join(PERSONAL_MARKER);
    std::fs::remove_file(&marker).map_err(io_error("remove", &marker))?;
    // Without --socket an enterprise service opens the system socket, which
    // only the service account can create, so the site's own one is named.
    eprintln!(
        "anet: {} is now an enterprise site with SecurityAdmin {admin:?}; start it with `anet serve --home {} --socket {}`",
        home.root().display(),
        home.root().display(),
        socket_path(home)?.display()
    );
    Ok(())
}

/// Whether a service answers on `socket`: a whole health request is sent,
/// so the service can identify the caller and logs no refused peer.
fn service_answers(socket: &Path) -> bool {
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

/// Windows gives a new process every inheritable handle its parent holds,
/// so the detached service would keep this command's standard output open,
/// and a program reading `anet run` through a pipe would wait until the
/// service ends (found on Windows 11, 2026-12-20). The command still uses
/// the handles itself; only their inheritance is switched off.
#[cfg(windows)]
fn keep_standard_handles_from_children() -> Result<(), CliError> {
    use windows_sys::Win32::Foundation::{
        HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE, SetHandleInformation,
    };
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };
    for (which, name) in [
        (STD_INPUT_HANDLE, "standard input"),
        (STD_OUTPUT_HANDLE, "standard output"),
        (STD_ERROR_HANDLE, "standard error"),
    ] {
        // SAFETY: GetStdHandle only reads the process's own handle table.
        let handle = unsafe { GetStdHandle(which) };
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            continue;
        }
        // SAFETY: the handle is this process's own standard handle, open for its lifetime.
        if unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) } == 0 {
            return Err(io_error("keep from the service", Path::new(name))(
                std::io::Error::last_os_error(),
            ));
        }
    }
    Ok(())
}

/// Starts the personal site's service in the background when nothing
/// answers on its socket, and waits until it does (TWI-1). Its output goes
/// to `service.log` in the home.
pub fn ensure_service(home: &SiteHome) -> Result<(), CliError> {
    let socket = socket_path(home)?;
    if service_answers(&socket) {
        return Ok(());
    }
    let log_path = home.root().join(SERVICE_LOG);
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(io_error("open", &log_path))?;
    let errors = log.try_clone().map_err(io_error("open", &log_path))?;
    let executable =
        std::env::current_exe().map_err(io_error("find", Path::new("the anet executable")))?;
    let mut command = std::process::Command::new(executable);
    command
        .arg("serve")
        .arg("--home")
        .arg(home.root())
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(errors);
    // The service outlives this command and the terminal it ran in.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        command.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
        keep_standard_handles_from_children()?;
    }
    let mut child = command
        .spawn()
        .map_err(io_error("start", Path::new("anet serve")))?;
    eprintln!("anet: starting the service for {}", home.root().display());
    let started = std::time::Instant::now();
    while started.elapsed() < SERVICE_START_LIMIT {
        if service_answers(&socket) {
            return Ok(());
        }
        if let Some(status) = child
            .try_wait()
            .map_err(io_error("watch", Path::new("anet serve")))?
        {
            return Err(CliError::Usage(format!(
                "the service stopped ({status}) before it answered; see {}",
                log_path.display()
            )));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Err(CliError::Usage(format!(
        "the service did not answer within {} s; see {}",
        SERVICE_START_LIMIT.as_secs(),
        log_path.display()
    )))
}

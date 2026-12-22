//! The personal site (specs/0147, TWI-1, TWI-3, TWI-10, TWI-14): created
//! without a name, a password or a key to copy, signed into as the
//! computer account that created it, served from its own home, and turned
//! into an enterprise site with `anet setup --enterprise`.

use crate::home::SiteHome;
use crate::service_control::service_answers;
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

const SOURCE: &str = "anet-cli";
/// The site's one person, who holds every role.
const OWNER: &str = "owner";
/// Marks a home as a personal site, so the command and the service find
/// its socket in the home rather than the system's.
const PERSONAL_MARKER: &str = "personal";
/// The two logs' initial keys, readable by the owner's account only
/// (TWI-3); an enterprise site hands them to its auditor instead.
const AUDITOR_KEYS: &str = "auditor-keys";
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
            other => Err(CliError::Failed(format!(
                "{other} is not a Windows account"
            ))),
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
    #[cfg(unix)]
    close_own_folders_above(home)?;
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

/// Takes the write access of group and others from this account's own
/// folders between its home folder and the site (specs/0164, FRU-2): where
/// the umask is 002, as on Ubuntu, other programs make `~/.local/share`
/// group-writable, and no site opens under such a folder.
#[cfg(unix)]
fn close_own_folders_above(home: &SiteHome) -> Result<(), CliError> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    const WRITABLE_BY_OTHERS: u32 = 0o022;
    const STICKY_BIT: u32 = 0o1000;
    let Some(account_home) = std::env::home_dir() else {
        return Ok(());
    };
    let PeerAccount::Unix { uid: this_account } = current_account()? else {
        return Ok(());
    };
    let inside_account_home = home
        .root()
        .ancestors()
        .skip(1)
        .take_while(|folder| *folder != account_home && folder.starts_with(&account_home));
    for path in inside_account_home {
        let folder = match std::fs::File::open(path) {
            Ok(folder) => folder,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(source) => return Err(io_error("open", path)(source)),
        };
        let metadata = folder.metadata().map_err(io_error("inspect", path))?;
        let mode = metadata.mode() & 0o7777;
        if metadata.uid() != this_account
            || mode & WRITABLE_BY_OTHERS == 0
            || mode & STICKY_BIT != 0
        {
            continue;
        }
        folder
            .set_permissions(std::fs::Permissions::from_mode(mode & !WRITABLE_BY_OTHERS))
            .map_err(io_error("close to other accounts", path))?;
        eprintln!(
            "anet: other accounts can no longer write to {}, which holds your site",
            path.display()
        );
    }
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
        return Err(CliError::Failed(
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
        return Err(CliError::Failed(
            "stop the running service first with `anet stop`; the site changes while nothing uses it"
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

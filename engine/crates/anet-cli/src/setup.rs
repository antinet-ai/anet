//! `anet setup` (specs/0049): creates a whole site in its home in one run
//! and hands the auditor the initial keys of its two logs once.

use crate::command_lock::CommandLock;
use crate::personal::{PERSONAL_MARKER, PersonalSetup, is_personal};
use crate::site_home::SiteHome;
use crate::{CliError, Options, io_error};
use anet_access::{site_key, terminal};
use anet_records::DecisionRecords;
use anet_trust::store::{
    create_private_folder, ensure_ancestors_protected, open_private_directory,
};
use anet_trust::{
    AccessConfig, AccessControl, InitialKey, Password, SecurityEvent, SecurityEventKind,
    SecurityLog, SecurityLogConfig, ServeDevice, SignerPublicKeys,
};
use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

const SOURCE: &str = "anet-cli";
const STAGING_SUFFIX: &str = ".setup-partial";
const LOCK_SUFFIX: &str = ".setup-lock";
/// A whole site on its way into a home that was empty when the move began,
/// so whoever finds it can move the rest (specs/0206, SAM-6).
const MOVING_FOLDER: &str = ".setup-moving";
const OTHER_SETUP_LIMIT: Duration = Duration::from_secs(60);
const SETS_UP_A_SITE: &str = "setting up a site";

/// What a finished setup hands back once every store is closed.
pub(crate) struct CreatedSite {
    pub(crate) security_log_key: InitialKey,
    pub(crate) records_key: InitialKey,
    pub(crate) signing_keys: SignerPublicKeys,
}

pub fn setup(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    if let Some(extra) = options.positional.first() {
        return Err(CliError::Usage(format!(
            "anet setup takes no argument {extra:?}; the folder is --home"
        )));
    }
    let home = SiteHome::find(options.home.as_deref())?;
    if !options.enterprise {
        if options.admin.is_some() {
            return Err(CliError::Usage(
                "--admin names an enterprise site's first administrator; add --enterprise"
                    .to_string(),
            ));
        }
        let who = match crate::personal::create_personal_site(&home)? {
            PersonalSetup::Made => "set up a personal site",
            PersonalSetup::MadeByAnother => "another command has just set up a personal site",
        };
        eprintln!(
            "anet: {who} in {}; you sign in as this computer account, and `anet chat <model>` starts the service",
            home.root().display()
        );
        return Ok(());
    }
    wait_for_setup_in(&home)?;
    if is_personal(&home) {
        return crate::personal::become_enterprise(&home, options.admin.as_deref());
    }
    check_home_is_new(&home)?;
    let admin = match &options.admin {
        Some(admin) => admin.clone(),
        None => read_admin_name()?,
    };
    let password = terminal::read_new_password(&format!("Password for {admin}"))?;

    let (serve_device, device_note) = anet_serve::new_site_device();
    // The site is built in a private folder and moved to its place only once the auditor holds its keys: a setup that fails, or
    // whose keys cannot be printed, or that is cut off, leaves nothing at
    // the site's place that a new setup would refuse (specs/0144, LCF-5).
    let new_home = match claim_new_home(&home) {
        Err(CliError::SiteExists(_)) if is_personal(&home) => {
            return Err(CliError::Failed(format!(
                "another command has just set up a personal site in {}; run `anet setup --enterprise` again to turn it into a site for an enterprise",
                home.root().display()
            )));
        }
        claimed => claimed?,
    };
    let staging = &new_home.staging;
    let built = create_site(staging, &admin, &password, serve_device)
        .and_then(|site| {
            eprintln!(
                "anet: give the two keys below to the site's auditor and keep them off this machine. Nothing on it can produce them again, and `anet-audit verify` needs them to check the logs."
            );
            print_auditor_keys(&site)?;
            new_home.move_site_to(&home)?;
            Ok(site)
        });
    let site = match built {
        Ok(site) => site,
        Err(source) => {
            let left_behind = remove_created(&[staging.root().to_path_buf()]);
            return Err(CliError::SetupFailed {
                source: Box::new(source),
                left_behind,
            });
        }
    };

    eprintln!(
        "anet: set up the site in {} with the administrator {admin:?} and the site signing key (Ed25519 {}, ML-DSA-65 {})",
        home.root().display(),
        site.signing_keys.ed25519_key_id(),
        site.signing_keys.ml_dsa_65_key_id()
    );
    eprintln!("anet: {device_note}; an administrator changes it with serve.device");
    match &options.home {
        Some(_) => eprintln!(
            "anet: start the service with `anet serve --home {}`",
            home.root().display()
        ),
        None => eprintln!("anet: start the service with `anet serve`"),
    }
    Ok(())
}

pub(crate) fn print_auditor_keys(site: &CreatedSite) -> Result<(), CliError> {
    let mut stdout = std::io::stdout().lock();
    writeln!(
        stdout,
        "security log {}: {}",
        site.security_log_key.log_id(),
        *site.security_log_key.to_hex()
    )
    .and_then(|()| {
        writeln!(
            stdout,
            "decision records {}: {}",
            site.records_key.log_id(),
            *site.records_key.to_hex()
        )
    })
    .and_then(|()| stdout.flush())
    .map_err(io_error("write to", Path::new("standard output")))
}

/// The private folder that a site is built in, on the home's file system.
/// It is beside the home, so the site moves into place with one rename. For
/// a home that already exists it is inside: the account may own that folder
/// alone, as the service's account does under `/var/lib` (specs/0167).
fn staging_home(home: &SiteHome, home_exists: bool) -> Result<SiteHome, CliError> {
    Ok(SiteHome::find(Some(&setup_path(
        home,
        home_exists,
        STAGING_SUFFIX,
    )?))?)
}

fn setup_path(home: &SiteHome, home_exists: bool, suffix: &str) -> Result<PathBuf, CliError> {
    let root = home.root();
    if home_exists {
        return Ok(root.join(suffix));
    }
    let name = root
        .file_name()
        .ok_or_else(|| CliError::Usage(format!("{} does not name a folder", root.display())))?;
    let mut hidden_name = std::ffi::OsString::from(".");
    hidden_name.push(name);
    hidden_name.push(suffix);
    Ok(root.with_file_name(hidden_name))
}

/// A home that this command alone may set up now (specs/0206).
pub(crate) struct NewHome {
    pub(crate) staging: SiteHome,
    home_exists: bool,
    _lock: CommandLock,
}

impl NewHome {
    pub(crate) fn move_site_to(&self, home: &SiteHome) -> Result<(), CliError> {
        move_into_place(&self.staging, home, self.home_exists)
    }
}

/// Waits for another command that sets up `home`, and refuses a home that
/// holds a site or other files by then. The rest of a cut-off setup is
/// removed here and nowhere else, since a setup still going on looks the
/// same.
pub(crate) fn claim_new_home(home: &SiteHome) -> Result<NewHome, CliError> {
    loop {
        let home_exists = check_home_is_new(home)?;
        let lock = CommandLock::take(
            &setup_path(home, home_exists, LOCK_SUFFIX)?,
            OTHER_SETUP_LIMIT,
            SETS_UP_A_SITE,
        )?;
        // The lock of a home that exists lies inside it.
        if check_home_is_new(home)? != home_exists {
            continue;
        }
        let staging = staging_home(home, home_exists)?;
        remove_cut_off_staging(&staging)?;
        return Ok(NewHome {
            staging,
            home_exists,
            _lock: lock,
        });
    }
}

/// Waits for a setup that works inside `home`, a folder that exists, and
/// finishes the move of one that was cut off (SAM-6). Says whether there
/// was such a setup.
pub(crate) fn wait_for_setup_in(home: &SiteHome) -> Result<bool, CliError> {
    let moving = home.root().join(MOVING_FOLDER);
    let lock_path = home.root().join(LOCK_SUFFIX);
    if !is_there(&moving)? && !is_there(&lock_path)? {
        return Ok(false);
    }
    open_private_directory(home.root())?;
    let _lock = CommandLock::take(&lock_path, OTHER_SETUP_LIMIT, SETS_UP_A_SITE)?;
    if is_there(&moving)? {
        move_entries_into(&SiteHome::find(Some(&moving))?, home, &mut Vec::new())?;
    }
    Ok(true)
}

/// A home this account may not look into, such as the system service's,
/// holds no setup of this account.
fn is_there(path: &Path) -> Result<bool, CliError> {
    use std::io::ErrorKind::{NotFound, PermissionDenied};
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if matches!(error.kind(), NotFound | PermissionDenied) => Ok(false),
        Err(source) => Err(io_error("inspect", path)(source)),
    }
}

/// A staging folder that is already there was left by a setup that was cut
/// off before it could remove it; no site was ever moved out of it.
fn remove_cut_off_staging(staging: &SiteHome) -> Result<(), CliError> {
    let root = staging.root();
    match fs::symlink_metadata(root) {
        Ok(_) => {
            fs::remove_dir_all(root).map_err(io_error("remove the cut-off setup folder", root))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(CliError::Io {
            action: "inspect",
            path: root.to_path_buf(),
            source,
        }),
    }
}

/// Moves the built site to its place, entry by entry into a home that
/// already exists. A move that fails takes back the entries already moved.
fn move_into_place(staging: &SiteHome, home: &SiteHome, home_exists: bool) -> Result<(), CliError> {
    if !home_exists {
        return fs::rename(staging.root(), home.root())
            .map_err(io_error("move the site into", home.root()));
    }
    let moving = SiteHome::find(Some(&home.root().join(MOVING_FOLDER)))?;
    fs::rename(staging.root(), moving.root())
        .map_err(io_error("move the site into", moving.root()))?;
    let mut moved = vec![moving.root().to_path_buf()];
    let result = move_entries_into(&moving, home, &mut moved);
    if result.is_err() {
        for (path, error) in remove_created(&moved) {
            eprintln!("anet: could not remove {}: {error}", path.display());
        }
    }
    result
}

fn move_entries_into(
    staging: &SiteHome,
    home: &SiteHome,
    moved: &mut Vec<PathBuf>,
) -> Result<(), CliError> {
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(staging.root()).map_err(io_error("list", staging.root()))? {
        entries.push(entry.map_err(io_error("list", staging.root()))?.path());
    }
    // Nothing serves a site without its access store or takes a home for a
    // personal site without its mark, so half a site is never used.
    let access = staging.access();
    let personal_mark = staging.root().join(PERSONAL_MARKER);
    entries.sort_by_key(|entry| (*entry == personal_mark, *entry == access));
    for entry in entries {
        let name = entry
            .strip_prefix(staging.root())
            .map_err(|_| CliError::Usage(format!("{} is not in the site", entry.display())))?;
        let place = home.root().join(name);
        fs::rename(&entry, &place).map_err(io_error("move the site into", &place))?;
        moved.push(place);
    }
    fs::remove_dir(staging.root()).map_err(io_error("remove", staging.root()))
}

/// Refuses a home that holds anything but a cut-off build or that other accounts could change
/// (SET-3), and says whether the home folder already exists.
pub(crate) fn check_home_is_new(home: &SiteHome) -> Result<bool, CliError> {
    let root = home.root();
    match fs::symlink_metadata(root) {
        Ok(_) => {
            let root = open_private_directory(root)?;
            for entry in fs::read_dir(&root).map_err(io_error("list", &root))? {
                let entry = entry.map_err(io_error("list", &root))?;
                let name = entry.file_name();
                if name != STAGING_SUFFIX && name != LOCK_SUFFIX {
                    return Err(CliError::SiteExists(root));
                }
            }
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let parent = match root.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => parent,
                _ => Path::new("."),
            };
            let name = root.file_name().ok_or_else(|| {
                CliError::Usage(format!("{} does not name a folder", root.display()))
            })?;
            let parent = fs::canonicalize(parent).map_err(io_error("resolve", parent))?;
            ensure_ancestors_protected(&parent.join(name))?;
            Ok(false)
        }
        Err(source) => Err(CliError::Io {
            action: "inspect",
            path: root.to_path_buf(),
            source,
        }),
    }
}

pub(crate) fn read_admin_name() -> Result<String, CliError> {
    let mut stderr = std::io::stderr();
    write!(stderr, "Name of the first administrator: ")
        .and_then(|()| stderr.flush())
        .map_err(io_error("write to", Path::new("standard error")))?;
    let mut line = String::new();
    std::io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(io_error("read from", Path::new("standard input")))?;
    let name = line.trim();
    if name.is_empty() {
        return Err(CliError::Usage(
            "the first administrator needs a name; type one or give --admin".to_string(),
        ));
    }
    Ok(name.to_string())
}

/// Builds the whole site in `home`, a folder this creates. Every store
/// opened here is closed when this returns, which Windows needs before the
/// folder can be moved or removed.
fn create_site(
    home: &SiteHome,
    admin: &str,
    password: &Password,
    serve_device: ServeDevice,
) -> Result<CreatedSite, CliError> {
    create_private_folder(home.root())?;
    open_private_directory(home.root())?;

    let log_directory = home.security_log();
    create_private_folder(&log_directory)?;
    let (log, security_log_key) = SecurityLog::create(SecurityLogConfig::new(&log_directory))?;

    let site_key_file = home.site_key_file();
    let site_key = site_key::create_site_key_file(&site_key_file)?;

    let access_directory = home.access();
    create_private_folder(&access_directory)?;
    let access = AccessControl::create(
        AccessConfig::new(&access_directory, site_key.clone(), Arc::clone(&log))
            .with_serve_device(serve_device),
        admin,
        password,
    )?;
    let session = access.login_person(admin, password)?;
    let signing_keys = access.create_site_signing_key(&session)?;

    let models_directory = home.models();
    create_private_folder(&models_directory)?;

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
            .field("principal", access.pseudonym(admin)?),
    )?;
    access.logout(&session)?;
    drop(records);
    drop(access);
    drop(log);
    Ok(CreatedSite {
        security_log_key,
        records_key,
        signing_keys,
    })
}

/// Removes what setup created, newest first, and returns what could not be
/// removed so the person can do it by hand (SET-6). Before anything is moved
/// into place, that is the staging folder alone.
pub(crate) fn remove_created(created: &[PathBuf]) -> Vec<(PathBuf, std::io::Error)> {
    let mut left_behind = Vec::new();
    for path in created.iter().rev() {
        let removed = match fs::symlink_metadata(path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
            Ok(metadata) if metadata.is_dir() => fs::remove_dir_all(path),
            Ok(_) => fs::remove_file(path),
        };
        if let Err(error) = removed {
            left_behind.push((path.clone(), error));
        }
    }
    left_behind
}

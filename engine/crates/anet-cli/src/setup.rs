//! `anet setup` (specs/0049): creates a whole site in its home in one run
//! and hands the auditor the initial keys of its two logs once.

use crate::home::SiteHome;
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

const SOURCE: &str = "anet-cli";

/// What a finished setup hands back once every store is closed.
struct CreatedSite {
    security_log_key: InitialKey,
    records_key: InitialKey,
    signing_keys: SignerPublicKeys,
}

pub fn setup(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    if let Some(extra) = options.positional.first() {
        return Err(CliError::Usage(format!(
            "anet setup takes no argument {extra:?}; the folder is --home"
        )));
    }
    let home = SiteHome::find(options.home.as_deref())?;
    let home_exists = check_home_is_new(&home)?;
    let admin = match &options.admin {
        Some(admin) => admin.clone(),
        None => read_admin_name()?,
    };
    let password = terminal::read_new_password(&format!("Password for {admin}"))?;

    let (serve_device, device_note) = anet_serve::new_site_device();
    let mut created = Vec::new();
    let site = match create_site(
        &home,
        home_exists,
        &admin,
        &password,
        serve_device,
        &mut created,
    ) {
        Ok(site) => site,
        Err(source) => {
            let left_behind = remove_created(&created);
            return Err(CliError::SetupFailed {
                source: Box::new(source),
                left_behind,
            });
        }
    };

    eprintln!(
        "anet: set up the site in {} with SecurityAdmin {admin:?} and the site signing key (Ed25519 {}, ML-DSA-65 {})",
        home.root().display(),
        site.signing_keys.ed25519_key_id(),
        site.signing_keys.ml_dsa_65_key_id()
    );
    eprintln!("anet: {device_note}; a ConfigureAdmin changes it with serve.device");
    eprintln!(
        "anet: give the two keys below to the site's auditor and keep them off this machine. Nothing on it can produce them again, and `anet-audit verify` needs them to check the logs."
    );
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
    .map_err(io_error("write to", Path::new("standard output")))?;
    drop(stdout);
    match &options.home {
        Some(_) => eprintln!(
            "anet: start the service with `anet serve --home {}`",
            home.root().display()
        ),
        None => eprintln!("anet: start the service with `anet serve`"),
    }
    Ok(())
}

/// Refuses a home that holds anything or that other accounts could change
/// (SET-3), and says whether the home folder already exists.
fn check_home_is_new(home: &SiteHome) -> Result<bool, CliError> {
    let root = home.root();
    match fs::symlink_metadata(root) {
        Ok(_) => {
            let root = open_private_directory(root)?;
            let mut entries = fs::read_dir(&root).map_err(io_error("list", &root))?;
            if entries.next().is_some() {
                return Err(CliError::SiteExists(root));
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

fn read_admin_name() -> Result<String, CliError> {
    let mut stderr = std::io::stderr();
    write!(stderr, "Name of the first SecurityAdmin: ")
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
            "the first SecurityAdmin needs a name; type one or give --admin".to_string(),
        ));
    }
    Ok(name.to_string())
}

/// Each path is noted only once this run has created it, so the clean-up
/// can never remove a folder another process made in the meantime. Every
/// store opened here is closed when this returns, which Windows needs
/// before the files can be removed.
fn create_site(
    home: &SiteHome,
    home_exists: bool,
    admin: &str,
    password: &Password,
    serve_device: ServeDevice,
    created: &mut Vec<PathBuf>,
) -> Result<CreatedSite, CliError> {
    if !home_exists {
        create_private_folder(home.root())?;
        created.push(home.root().to_path_buf());
        open_private_directory(home.root())?;
    }

    let log_directory = home.security_log();
    create_private_folder(&log_directory)?;
    created.push(log_directory.clone());
    let (log, security_log_key) = SecurityLog::create(SecurityLogConfig::new(&log_directory))?;

    let site_key_file = home.site_key_file();
    let site_key = site_key::create_site_key_file(&site_key_file)?;
    created.push(site_key_file);

    let access_directory = home.access();
    create_private_folder(&access_directory)?;
    created.push(access_directory.clone());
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
    created.push(models_directory);

    let records_directory = home.records();
    create_private_folder(&records_directory)?;
    created.push(records_directory.clone());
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
/// removed so the person can do it by hand (SET-6).
fn remove_created(created: &[PathBuf]) -> Vec<(PathBuf, std::io::Error)> {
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

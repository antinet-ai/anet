//! The service on Linux with systemd (specs/0053, SVC-1 to SVC-8), the
//! release switch under it (specs/0054, REL-6 to REL-8), and the links that
//! put the command, the C library and its headers where Linux looks
//! (specs/0061).

use super::unit::{PREFIX, SITE_HOME, SOCKET, UNIT_NAME, unit_text};
use super::{ACCOUNT, Budget, ServiceError, io_error, run_command, wait_for_health};
use crate::release::{self, install_release, release_folder};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};

pub const LOG_COMMAND: &str = "journalctl -u anet";
const UNIT_PATH: &str = "/etc/systemd/system/anet.service";
/// Where install links files of the current release, so `anet`, `g++
/// app.cpp -lanet_client` and the loader find them with no path given
/// (specs/0061, SBC-2): each link and the release file it points at.
const INSTALL_LINKS: [(&str, &str); 4] = [
    ("/usr/local/bin/anet", "anet"),
    ("/usr/local/lib/libanet_client.so", "libanet_client.so"),
    ("/usr/local/include/anet_client.h", "anet_client.h"),
    ("/usr/local/include/anet_client.hpp", "anet_client.hpp"),
];
const NO_LOGIN_SHELL: &str = "/usr/sbin/nologin";

pub fn prefix() -> Result<PathBuf, ServiceError> {
    Ok(PathBuf::from(PREFIX))
}

pub fn socket() -> PathBuf {
    PathBuf::from(SOCKET)
}

pub fn require_administrator(command: &'static str) -> Result<(), ServiceError> {
    if !rustix::process::geteuid().is_root() {
        return Err(ServiceError::NotAdministrator(command));
    }
    if !Path::new("/run/systemd/system").is_dir() {
        return Err(ServiceError::NoServiceManager);
    }
    Ok(())
}

pub fn require_installed() -> Result<(), ServiceError> {
    match std::fs::symlink_metadata(UNIT_PATH) {
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Err(ServiceError::NotInstalled)
        }
        Err(source) => Err(io_error("inspect", Path::new(UNIT_PATH))(source)),
    }
}

pub async fn install(budget: Budget, admin: Option<&str>) -> Result<(), ServiceError> {
    require_administrator("anet service install")?;
    let release = release::running_release()?.ok_or(ServiceError::NotFromRelease)?;
    if require_installed().is_ok() {
        return Err(ServiceError::AlreadyInstalled);
    }
    for (link, _) in INSTALL_LINKS {
        if !link_is_free_or_ours(Path::new(link), &prefix()?)? {
            return Err(ServiceError::LinkTaken(PathBuf::from(link)));
        }
    }
    let account = ensure_account()?;
    install_release(&release, &prefix()?)?;
    point_at(release.number)?;
    for (link, file) in INSTALL_LINKS {
        link_from_current(Path::new(link), file)?;
    }
    run_command("ldconfig", &[])?;
    if !Path::new(SITE_HOME).exists() {
        set_up_site(&account, admin)?;
    } else {
        eprintln!("anet: keeping the site already in {SITE_HOME}");
    }
    write_unit(budget)?;
    run_command("systemctl", &["daemon-reload"])?;
    run_command("systemctl", &["enable", "--now", UNIT_NAME])?;
    wait_for_health(&socket(), LOG_COMMAND).await?;
    eprintln!(
        "anet: release {} runs as the service {ACCOUNT}.\n\
         Programs reach it at {SOCKET} once their account is in the group {ACCOUNT} \
         (usermod -aG {ACCOUNT} <account>) and bound with anet-access.\n\
         The site's data is in {SITE_HOME}.",
        release.number
    );
    Ok(())
}

pub fn uninstall() -> Result<(), ServiceError> {
    require_administrator("anet service uninstall")?;
    require_installed()?;
    super::host_helper::uninstall()?;
    run_command("systemctl", &["disable", "--now", UNIT_NAME])?;
    std::fs::remove_file(UNIT_PATH).map_err(io_error("remove", Path::new(UNIT_PATH)))?;
    run_command("systemctl", &["daemon-reload"])?;
    for (link, _) in INSTALL_LINKS {
        let link = Path::new(link);
        if let Ok(target) = std::fs::read_link(link)
            && target.starts_with(PREFIX)
        {
            std::fs::remove_file(link).map_err(io_error("remove", link))?;
        }
    }
    run_command("ldconfig", &[])?;
    std::fs::remove_dir_all(PREFIX).map_err(io_error("remove", Path::new(PREFIX)))?;
    eprintln!(
        "anet: the service is removed. The site's data stays in {SITE_HOME}, owned by the account {ACCOUNT}."
    );
    Ok(())
}

/// The release `<prefix>/current` points at.
pub fn current_release() -> Result<u64, ServiceError> {
    let current = prefix()?.join("current");
    let target = std::fs::read_link(&current).map_err(io_error("read", &current))?;
    target
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.parse().ok())
        .ok_or_else(|| ServiceError::Io {
            action: "read the release of",
            path: current,
            source: std::io::Error::other(format!("it points at {}", target.display())),
        })
}

/// Replaces `<prefix>/current` with a link to the release in one rename
/// (REL-6).
pub fn point_at(number: u64) -> Result<(), ServiceError> {
    let prefix = prefix()?;
    let staged = prefix.join("current.next");
    let current = prefix.join("current");
    match std::fs::remove_file(&staged) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => return Err(io_error("remove", &staged)(source)),
    }
    let relative = release_folder(Path::new(""), number);
    std::os::unix::fs::symlink(&relative, &staged).map_err(io_error("create", &staged))?;
    std::fs::rename(&staged, &current).map_err(io_error("replace", &current))?;
    std::fs::File::open(&prefix)
        .and_then(|folder| folder.sync_all())
        .map_err(io_error("sync", &prefix))
}

pub async fn restart() -> Result<(), ServiceError> {
    // A release that failed to start uses up systemd's start limit, which
    // would refuse the switch back; a switch is a person's decision, so the
    // count starts again.
    run_command("systemctl", &["reset-failed", UNIT_NAME])?;
    run_command("systemctl", &["restart", UNIT_NAME])?;
    wait_for_health(&socket(), LOG_COMMAND).await
}

/// Whether install may take `link`: nothing is there, or a link into
/// `prefix` that an earlier install made (SBC-3).
fn link_is_free_or_ours(link: &Path, prefix: &Path) -> Result<bool, ServiceError> {
    match std::fs::symlink_metadata(link) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(source) => Err(io_error("inspect", link)(source)),
        Ok(metadata) if metadata.file_type().is_symlink() => {
            let target = std::fs::read_link(link).map_err(io_error("read", link))?;
            Ok(target.starts_with(prefix))
        }
        Ok(_) => Ok(false),
    }
}

/// Links `link` to `file` of the current release, replacing the old link in
/// one rename so the path never goes missing (SBC-2).
fn link_from_current(link: &Path, file: &str) -> Result<(), ServiceError> {
    let folder = link
        .parent()
        .ok_or_else(|| ServiceError::LinkTaken(link.to_path_buf()))?;
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o755)
        .create(folder)
        .map_err(io_error("create", folder))?;
    let name = link
        .file_name()
        .ok_or_else(|| ServiceError::LinkTaken(link.to_path_buf()))?;
    let staged = folder.join(format!(".{}.next", name.to_string_lossy()));
    match std::fs::remove_file(&staged) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => return Err(io_error("remove", &staged)(source)),
    }
    std::os::unix::fs::symlink(prefix()?.join("current").join(file), &staged)
        .map_err(io_error("create", &staged))?;
    std::fs::rename(&staged, link).map_err(io_error("replace", link))
}

/// The account the service runs as: its uid and gid.
struct Account {
    uid: u32,
    gid: u32,
}

/// Creates the system group and account `anet`, or checks the ones that
/// exist (SVC-2).
fn ensure_account() -> Result<Account, ServiceError> {
    if lookup("group", ACCOUNT)?.is_none() {
        run_command("groupadd", &["--system", ACCOUNT])?;
    }
    if lookup("passwd", ACCOUNT)?.is_none() {
        run_command(
            "useradd",
            &[
                "--system",
                "--gid",
                ACCOUNT,
                "--home-dir",
                SITE_HOME,
                "--no-create-home",
                "--shell",
                NO_LOGIN_SHELL,
                ACCOUNT,
            ],
        )?;
    }
    let entry = lookup("passwd", ACCOUNT)?.ok_or_else(|| ServiceError::AccountMismatch {
        name: ACCOUNT.to_string(),
        reason: "it cannot be read back after it was created".to_string(),
    })?;
    // name:password:uid:gid:gecos:home:shell
    let fields: Vec<&str> = entry.trim_end().split(':').collect();
    let mismatch = |reason: String| ServiceError::AccountMismatch {
        name: ACCOUNT.to_string(),
        reason,
    };
    let [_, _, uid, gid, _, home, shell] = fields.as_slice() else {
        return Err(mismatch(format!("its entry {entry:?} cannot be read")));
    };
    if *home != SITE_HOME || *shell != NO_LOGIN_SHELL {
        return Err(mismatch(format!(
            "its home is {home} and its shell {shell}, not {SITE_HOME} and {NO_LOGIN_SHELL}"
        )));
    }
    let group = lookup("group", ACCOUNT)?.ok_or_else(|| mismatch("it has no group".into()))?;
    let group_id = group.split(':').nth(2).unwrap_or_default();
    if *gid != group_id {
        return Err(mismatch(format!(
            "its primary group is {gid}, not the group {ACCOUNT} ({group_id})"
        )));
    }
    let parse = |text: &str| {
        text.parse::<u32>()
            .map_err(|_| mismatch(format!("its id {text:?} is not a number")))
    };
    Ok(Account {
        uid: parse(uid)?,
        gid: parse(gid)?,
    })
}

/// One entry of the system's account database, through NSS as every other
/// tool reads it.
fn lookup(database: &str, name: &str) -> Result<Option<String>, ServiceError> {
    let output = std::process::Command::new("getent")
        .args([database, name])
        .output()
        .map_err(|error| ServiceError::Command {
            command: format!("getent {database} {name}"),
            detail: error.to_string(),
        })?;
    // getent exits 2 when the key is not found.
    match output.status.code() {
        Some(0) => Ok(Some(String::from_utf8_lossy(&output.stdout).into_owned())),
        Some(2) => Ok(None),
        _ => Err(ServiceError::Command {
            command: format!("getent {database} {name}"),
            detail: format!(
                "{}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            ),
        }),
    }
}

/// Creates the site home for the account and runs `anet setup` in it as
/// the account, with the installing person's terminal (SVC-3).
fn set_up_site(account: &Account, admin: Option<&str>) -> Result<(), ServiceError> {
    let home = Path::new(SITE_HOME);
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(home)
        .map_err(io_error("create", home))?;
    let prepared = std::fs::set_permissions(home, std::fs::Permissions::from_mode(0o700))
        .and_then(|()| std::os::unix::fs::chown(home, Some(account.uid), Some(account.gid)))
        .map_err(io_error("give to the account", home));
    let setup = prepared.and_then(|()| {
        let mut command = std::process::Command::new(prefix()?.join("current/anet"));
        command.args(["setup", "--home", SITE_HOME]);
        if let Some(admin) = admin {
            command.args(["--admin", admin]);
        }
        let status = command
            .env_clear()
            .current_dir("/")
            .uid(account.uid)
            .gid(account.gid)
            .status()
            .map_err(io_error("run the setup of", home))?;
        if status.success() {
            Ok(())
        } else {
            Err(ServiceError::SetupFailed)
        }
    });
    if setup.is_err() {
        // Setup removes what it made; the empty home is this install's.
        std::fs::remove_dir(home).map_err(io_error("remove", home))?;
    }
    setup
}

fn write_unit(budget: Budget) -> Result<(), ServiceError> {
    let path = Path::new(UNIT_PATH);
    let staged = Path::new("/etc/systemd/system/.anet.service.next");
    std::fs::write(staged, unit_text(budget.memory_mib, budget.threads))
        .and_then(|()| std::fs::set_permissions(staged, std::fs::Permissions::from_mode(0o644)))
        .map_err(io_error("write", staged))?;
    std::fs::rename(staged, path).map_err(io_error("replace", path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_takes_only_free_paths_and_its_own_links() {
        let root = anet_test_support::private_temp_dir();
        let prefix = root.path().join("opt-anet");
        std::fs::create_dir(&prefix).unwrap();
        let free = root.path().join("free");
        assert!(link_is_free_or_ours(&free, &prefix).unwrap());
        let ours = root.path().join("ours");
        std::os::unix::fs::symlink(prefix.join("current/anet"), &ours).unwrap();
        assert!(link_is_free_or_ours(&ours, &prefix).unwrap());
        let foreign_link = root.path().join("foreign-link");
        std::os::unix::fs::symlink("/usr/bin/true", &foreign_link).unwrap();
        assert!(!link_is_free_or_ours(&foreign_link, &prefix).unwrap());
        let plain = root.path().join("plain");
        std::fs::write(&plain, b"someone else's header").unwrap();
        assert!(!link_is_free_or_ours(&plain, &prefix).unwrap());
    }
}

//! Where a personal site lives when nothing names it (specs/0151, QIN-1,
//! QIN-2): under the platform's own folder for program data, or in
//! `~/.anet` where an older site already is, so the command and every SDK
//! agree on one place.

use std::path::{Path, PathBuf};

/// The site's folder under the platform's data folder.
const SITE_FOLDER: [&str; 2] = ["anet", "site"];
/// Where sites lived before specs/0151.
const OLDER_FOLDER: &str = ".anet";

/// The default site home for the account whose home folder is
/// `account_home`, reading the platform's data folder from the
/// environment; `None` when the platform names no data folder.
pub fn default_site_home(account_home: &Path) -> Option<PathBuf> {
    site_home_in(
        account_home,
        platform_data_folder(account_home),
        Path::is_dir,
    )
}

/// Where this account's own downloads for a site it only connects to wait
/// until they are handed over (specs/0161, PFR-6); `None` when the platform
/// names no data folder.
pub fn default_pulls_folder(account_home: &Path) -> Option<PathBuf> {
    platform_data_folder(account_home).map(|folder| folder.join(SITE_FOLDER[0]).join("pulls"))
}

/// The place of QIN-1, unless only `~/.anet` holds a site (QIN-2).
fn site_home_in(
    account_home: &Path,
    data_folder: Option<PathBuf>,
    is_folder: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let current = data_folder.map(|folder| {
        SITE_FOLDER
            .iter()
            .fold(folder, |path, part| path.join(part))
    });
    let older = account_home.join(OLDER_FOLDER);
    match current {
        Some(current) if is_folder(&current) || !is_folder(&older) => Some(current),
        _ if is_folder(&older) => Some(older),
        _ => None,
    }
}

#[cfg(target_os = "macos")]
fn platform_data_folder(account_home: &Path) -> Option<PathBuf> {
    Some(account_home.join("Library").join("Application Support"))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn platform_data_folder(account_home: &Path) -> Option<PathBuf> {
    Some(xdg_data_folder(
        std::env::var_os("XDG_DATA_HOME").map(PathBuf::from),
        account_home,
    ))
}

/// `$XDG_DATA_HOME` when it is absolute, else `~/.local/share`, as the
/// XDG Base Directory Specification says.
#[cfg(all(unix, any(test, not(target_os = "macos"))))]
fn xdg_data_folder(variable: Option<PathBuf>, account_home: &Path) -> PathBuf {
    match variable {
        Some(folder) if folder.is_absolute() => folder,
        _ => account_home.join(".local").join("share"),
    }
}

#[cfg(windows)]
fn platform_data_folder(_account_home: &Path) -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|folder| folder.is_absolute())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// QIN-1: the data folder's `anet/site`; QIN-2: an older `~/.anet`
    /// site is kept while no new one exists.
    #[test]
    fn a_new_site_goes_to_the_data_folder_and_an_older_one_is_kept() {
        let home = Path::new("/home/person");
        let data = Some(PathBuf::from("/home/person/.local/share"));
        let new_site = Path::new("/home/person/.local/share/anet/site");
        let older_site = Path::new("/home/person/.anet");

        let nothing = |_: &Path| false;
        assert_eq!(
            site_home_in(home, data.clone(), nothing).as_deref(),
            Some(new_site)
        );

        let only_older = |path: &Path| path == older_site;
        assert_eq!(
            site_home_in(home, data.clone(), only_older).as_deref(),
            Some(older_site)
        );

        let both = |path: &Path| path == older_site || path == new_site;
        assert_eq!(
            site_home_in(home, data.clone(), both).as_deref(),
            Some(new_site)
        );

        assert_eq!(
            site_home_in(home, None, only_older).as_deref(),
            Some(older_site)
        );
        assert_eq!(site_home_in(home, None, nothing), None);
    }

    #[cfg(unix)]
    #[test]
    fn the_xdg_variable_counts_only_when_absolute() {
        let home = Path::new("/home/person");
        assert_eq!(
            xdg_data_folder(Some(PathBuf::from("/data")), home),
            Path::new("/data")
        );
        assert_eq!(
            xdg_data_folder(Some(PathBuf::from("relative")), home),
            Path::new("/home/person/.local/share")
        );
        assert_eq!(
            xdg_data_folder(None, home),
            Path::new("/home/person/.local/share")
        );
    }
}

//! The site home (specs/0049): one private folder that holds everything a
//! site needs, so `anet setup` and `anet serve` always agree on where it is.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

pub const HOME_VARIABLE: &str = "ANET_HOME";
const DEFAULT_FOLDER: &str = ".anet";

#[derive(Debug, thiserror::Error)]
pub enum HomeError {
    #[error(
        "No site home was given and this account has no home folder; give --home <dir> or set {HOME_VARIABLE}"
    )]
    NotFound,
    #[error("{HOME_VARIABLE} is set but empty; give it a folder or unset it")]
    EmptyVariable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiteHome {
    root: PathBuf,
}

impl SiteHome {
    /// `--home`, else `ANET_HOME`, else `.anet` in the account's home folder
    /// (SET-2).
    pub fn find(option: Option<&Path>) -> Result<Self, HomeError> {
        Self::resolve(
            option,
            std::env::var_os(HOME_VARIABLE),
            std::env::home_dir(),
        )
    }

    fn resolve(
        option: Option<&Path>,
        variable: Option<OsString>,
        account_home: Option<PathBuf>,
    ) -> Result<Self, HomeError> {
        let root = match (option, variable, account_home) {
            (Some(option), _, _) => option.to_path_buf(),
            (None, Some(variable), _) if variable.is_empty() => {
                return Err(HomeError::EmptyVariable);
            }
            (None, Some(variable), _) => PathBuf::from(variable),
            (None, None, Some(account_home)) if !account_home.as_os_str().is_empty() => {
                account_home.join(DEFAULT_FOLDER)
            }
            (None, None, _) => return Err(HomeError::NotFound),
        };
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn security_log(&self) -> PathBuf {
        self.root.join("log")
    }

    pub fn site_key_file(&self) -> PathBuf {
        self.root.join("site.key")
    }

    pub fn access(&self) -> PathBuf {
        self.root.join("access")
    }

    pub fn models(&self) -> PathBuf {
        self.root.join("models")
    }

    pub fn records(&self) -> PathBuf {
        self.root.join("records")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_option_wins_over_the_variable_which_wins_over_the_account_folder() {
        let option = Path::new("/sites/from-option");
        let variable = Some(OsString::from("/sites/from-variable"));
        let account = Some(PathBuf::from("/home/engine"));

        let home = SiteHome::resolve(Some(option), variable.clone(), account.clone()).unwrap();
        assert_eq!(home.root(), option);
        let home = SiteHome::resolve(None, variable, account.clone()).unwrap();
        assert_eq!(home.root(), Path::new("/sites/from-variable"));
        let home = SiteHome::resolve(None, None, account).unwrap();
        assert_eq!(home.root(), Path::new("/home/engine/.anet"));
        assert_eq!(home.records(), Path::new("/home/engine/.anet/records"));
        assert_eq!(
            home.site_key_file(),
            Path::new("/home/engine/.anet/site.key")
        );

        assert!(matches!(
            SiteHome::resolve(None, None, None),
            Err(HomeError::NotFound)
        ));
        assert!(matches!(
            SiteHome::resolve(None, None, Some(PathBuf::new())),
            Err(HomeError::NotFound)
        ));
        assert!(matches!(
            SiteHome::resolve(
                None,
                Some(OsString::new()),
                Some(PathBuf::from("/home/engine"))
            ),
            Err(HomeError::EmptyVariable)
        ));
    }
}

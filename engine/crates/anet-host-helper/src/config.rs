//! What the site allowed when it installed the helper (specs/0039, HHL-3):
//! a root-owned file nobody else may write.

use crate::HelperError;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const MAX_CONFIG_BYTES: u64 = 64 * 1024;

/// How the box's network is managed, which decides the commands an address
/// or DNS change runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NetworkKind {
    Nmcli,
    Netplan,
    None,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HelperConfig {
    /// The only account whose connections the helper serves.
    pub engine_user: String,
    pub network: NetworkKind,
    pub interfaces: Vec<String>,
    pub time: bool,
    pub reboot: bool,
    pub outputs: Vec<u32>,
    /// Where the alarm output pins are; the kernel's GPIO directory unless a
    /// test names a stand-in.
    #[serde(default = "gpio_root_default")]
    pub gpio_root: PathBuf,
}

fn gpio_root_default() -> PathBuf {
    PathBuf::from("/sys/class/gpio")
}

fn is_interface_name(name: &str) -> bool {
    (1..=15).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
}

impl HelperConfig {
    /// Reads the configuration, refusing a file root does not own, that
    /// others may write, that is a link, or that holds a value no change
    /// could use safely.
    pub fn load(path: &Path) -> Result<Self, HelperError> {
        let metadata = std::fs::symlink_metadata(path)
            .map_err(|error| HelperError::Config(format!("{}: {error}", path.display())))?;
        if !metadata.file_type().is_file() || metadata.len() > MAX_CONFIG_BYTES {
            return Err(HelperError::Config(format!(
                "{} is not a regular file of at most {MAX_CONFIG_BYTES} bytes",
                path.display()
            )));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if metadata.uid() != 0 || metadata.mode() & 0o022 != 0 {
                return Err(HelperError::Config(format!(
                    "{} must be owned by root and writable by root alone",
                    path.display()
                )));
            }
        }
        let bytes = std::fs::read(path)
            .map_err(|error| HelperError::Config(format!("{}: {error}", path.display())))?;
        Self::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, HelperError> {
        let config: Self = serde_json::from_slice(bytes).map_err(|error| {
            HelperError::Config(format!("the configuration is not valid: {error}"))
        })?;
        if config.engine_user.is_empty() || config.engine_user == "root" {
            return Err(HelperError::Config(
                "engine_user names the engine's own account, never root".to_string(),
            ));
        }
        if let Some(name) = config
            .interfaces
            .iter()
            .find(|name| !is_interface_name(name))
        {
            return Err(HelperError::Config(format!(
                "{name:?} is not an interface name"
            )));
        }
        if !config.interfaces.is_empty() && config.network == NetworkKind::None {
            return Err(HelperError::Config(
                "interfaces are named but network is none".to_string(),
            ));
        }
        Ok(config)
    }

    pub(crate) fn allow_interface(&self, interface: &str) -> Result<(), HelperError> {
        if self.network == NetworkKind::None
            || !self.interfaces.iter().any(|name| name == interface)
        {
            return Err(HelperError::Refused(format!(
                "the site has not allowed changes to {interface:?}"
            )));
        }
        Ok(())
    }

    pub(crate) fn allow_time(&self) -> Result<(), HelperError> {
        if !self.time {
            return Err(HelperError::Refused(
                "the site has not allowed clock changes".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn allow_reboot(&self) -> Result<(), HelperError> {
        if !self.reboot {
            return Err(HelperError::Refused(
                "the site has not allowed reboots".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn allow_output(&self, pin: u32) -> Result<(), HelperError> {
        if !self.outputs.contains(&pin) {
            return Err(HelperError::Refused(format!(
                "the site has not allowed output pin {pin}"
            )));
        }
        Ok(())
    }
}

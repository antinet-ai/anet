//! Installing the privileged host helper beside the engine (specs/0039,
//! HHL-7): its unit, and the root-owned file of what the site allows.

use super::unit::PREFIX;
use super::{ACCOUNT, ServiceError, UndoLog, io_error, run_command};
use anet_host_helper::HelperConfig;
use anet_host_helper::config::NetworkKind;
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::Path;

pub const UNIT_NAME: &str = "anet-host-helper.service";
const UNIT_PATH: &str = "/etc/systemd/system/anet-host-helper.service";
const EXECUTABLE: &str = "anet-host-helper";

/// What a site names at install; every change is off unless named.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostHelperChoice {
    pub network: Option<String>,
    pub interfaces: Vec<String>,
    pub time: bool,
    pub reboot: bool,
    pub outputs: Vec<u32>,
}

impl HostHelperChoice {
    /// The helper's configuration, checked as the helper itself checks it.
    pub fn config(&self) -> Result<HelperConfig, ServiceError> {
        let network = match self.network.as_deref() {
            None => NetworkKind::None,
            Some("nmcli") => NetworkKind::Nmcli,
            Some("netplan") => NetworkKind::Netplan,
            Some(other) => {
                return Err(ServiceError::HostHelper(format!(
                    "--host-network is nmcli or netplan, not {other:?}"
                )));
            }
        };
        let config = HelperConfig {
            engine_user: ACCOUNT.to_string(),
            network,
            interfaces: self.interfaces.clone(),
            time: self.time,
            reboot: self.reboot,
            outputs: self.outputs.clone(),
            gpio_root: "/sys/class/gpio".into(),
        };
        let text = serde_json::to_vec(&config)
            .map_err(|error| ServiceError::HostHelper(error.to_string()))?;
        HelperConfig::parse(&text).map_err(|error| ServiceError::HostHelper(error.to_string()))
    }
}

pub fn unit_text() -> String {
    format!(
        "# Written by `anet service install --with-host-helper` (specs/0039); `anet service uninstall` removes it.
[Unit]
Description=Antinet host helper
Before=anet.service

[Service]
Type=simple
ExecStart={PREFIX}/current/{EXECUTABLE}
Group={ACCOUNT}
RuntimeDirectory=anet-host-helper
RuntimeDirectoryMode=0750
UMask=0077
Restart=on-failure
RestartSec=3
NoNewPrivileges=yes
ProtectHome=yes
PrivateTmp=yes
RestrictAddressFamilies=AF_UNIX AF_NETLINK
RestrictNamespaces=yes
LockPersonality=yes

[Install]
WantedBy=multi-user.target
"
    )
}

/// Writes the configuration and the unit and starts the helper.
pub fn install(choice: &HostHelperChoice, release_folder: &Path) -> Result<(), ServiceError> {
    let config = choice.config()?;
    if !release_folder.join(EXECUTABLE).is_file() {
        return Err(ServiceError::HostHelper(format!(
            "release folder {} carries no {EXECUTABLE}",
            release_folder.display()
        )));
    }
    let folder = Path::new(anet_host_helper::CONFIG)
        .parent()
        .ok_or_else(|| ServiceError::HostHelper("the configuration has no folder".to_string()))?;
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o755)
        .create(folder)
        .map_err(io_error("create", folder))?;
    let text = serde_json::to_vec_pretty(&config)
        .map_err(|error| ServiceError::HostHelper(error.to_string()))?;
    // A step that fails puts back the ones before it (specs/0144, LCF-15).
    UndoLog::default().run(|undo| {
        write_root_file(Path::new(anet_host_helper::CONFIG), &text)?;
        undo.taken(anet_host_helper::CONFIG, || {
            remove_file(Path::new(anet_host_helper::CONFIG))
        });
        write_root_file(Path::new(UNIT_PATH), unit_text().as_bytes())?;
        undo.taken(UNIT_PATH, || {
            remove_file(Path::new(UNIT_PATH))?;
            run_command("systemctl", &["daemon-reload"]).map(|_| ())
        });
        run_command("systemctl", &["daemon-reload"])?;
        run_command("systemctl", &["enable", "--now", UNIT_NAME]).map(|_| ())
    })?;
    eprintln!(
        "anet: the host helper runs as root and serves {ACCOUNT} on {}; it allows only what {} names.\n\
         Give the vision service `--host-helper {}`.",
        anet_host_helper::SOCKET,
        anet_host_helper::CONFIG,
        anet_host_helper::SOCKET
    );
    Ok(())
}

/// Stops and removes the helper, if it was installed.
pub fn uninstall() -> Result<(), ServiceError> {
    if std::fs::symlink_metadata(UNIT_PATH).is_err() {
        return Ok(());
    }
    run_command("systemctl", &["disable", "--now", UNIT_NAME])?;
    std::fs::remove_file(UNIT_PATH).map_err(io_error("remove", Path::new(UNIT_PATH)))?;
    std::fs::remove_file(anet_host_helper::CONFIG)
        .map_err(io_error("remove", Path::new(anet_host_helper::CONFIG)))?;
    run_command("systemctl", &["daemon-reload"])?;
    Ok(())
}

fn remove_file(path: &Path) -> Result<(), ServiceError> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(io_error("remove", path)(source)),
    }
}

/// Writes a file root owns and only root may change (0644).
fn write_root_file(path: &Path, bytes: &[u8]) -> Result<(), ServiceError> {
    let staged = path.with_extension("next");
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o644)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&staged)
        .map_err(io_error("create", &staged))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(io_error("write", &staged))?;
    std::fs::rename(&staged, path).map_err(io_error("replace", path))
}

#[cfg(test)]
mod tests {
    use super::HostHelperChoice;

    #[test]
    fn the_configuration_holds_only_what_was_named() {
        let none = HostHelperChoice::default().config().unwrap();
        assert!(
            !none.time && !none.reboot && none.outputs.is_empty() && none.interfaces.is_empty()
        );
        let chosen = HostHelperChoice {
            network: Some("nmcli".to_string()),
            interfaces: vec!["eth0".to_string()],
            time: true,
            reboot: false,
            outputs: vec![17],
        }
        .config()
        .unwrap();
        assert_eq!(chosen.interfaces, ["eth0"]);
        assert!(chosen.time && !chosen.reboot);
        assert_eq!(chosen.outputs, [17]);
        assert!(
            HostHelperChoice {
                network: Some("ifupdown".to_string()),
                ..Default::default()
            }
            .config()
            .is_err()
        );
        assert!(
            HostHelperChoice {
                interfaces: vec!["eth0".to_string()],
                ..Default::default()
            }
            .config()
            .is_err()
        );
    }

    #[test]
    fn the_unit_keeps_the_host_network_and_names_the_engine_group() {
        let unit = super::unit_text();
        assert!(unit.contains("Group=anet"));
        assert!(unit.contains("RuntimeDirectoryMode=0750"));
        assert!(!unit.contains("PrivateNetwork"));
    }
}

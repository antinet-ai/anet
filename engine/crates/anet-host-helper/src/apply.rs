//! Making a checked change (specs/0039, HHL-4): fixed programs by absolute
//! path with argument lists, never a shell, and files the helper writes
//! itself.

use crate::HelperError;
use crate::change::{HostChange, StaticAddress, parse_ipv4};
use crate::config::{HelperConfig, NetworkKind};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const COMMAND_DEADLINE: Duration = Duration::from_secs(25);
const ERROR_BYTES: usize = 512;
/// `nmcli`'s exit status when the named connection does not exist.
const NMCLI_NOT_FOUND: i32 = 10;

/// Where the programs and the netplan directory are. `Programs::system()`
/// is the only value the helper itself uses; tests name stand-ins.
#[derive(Clone, Debug)]
pub struct Programs {
    pub nmcli: PathBuf,
    pub netplan: PathBuf,
    pub date: PathBuf,
    pub hwclock: PathBuf,
    pub systemctl: PathBuf,
    pub netplan_directory: PathBuf,
}

impl Programs {
    pub fn system() -> Self {
        Self {
            nmcli: PathBuf::from("/usr/bin/nmcli"),
            netplan: PathBuf::from("/usr/sbin/netplan"),
            date: PathBuf::from("/usr/bin/date"),
            hwclock: PathBuf::from("/usr/sbin/hwclock"),
            systemctl: PathBuf::from("/usr/bin/systemctl"),
            netplan_directory: PathBuf::from("/etc/netplan"),
        }
    }
}

/// Makes `change`, which must already have passed `HostChange::check`.
pub fn apply(
    change: &HostChange,
    config: &HelperConfig,
    programs: &Programs,
) -> Result<(), HelperError> {
    change.check(config)?;
    match change {
        HostChange::Address { interface, .. } => {
            let address = change.static_address()?;
            match config.network {
                NetworkKind::Nmcli => nmcli_address(programs, interface, address.as_ref()),
                NetworkKind::Netplan => {
                    write_private(
                        &programs
                            .netplan_directory
                            .join(format!("90-anet-{interface}.yaml")),
                        &netplan_address(interface, address.as_ref()),
                    )?;
                    run(&programs.netplan, &["apply"], &[])
                }
                NetworkKind::None => unreachable_network(),
            }
        }
        HostChange::Dns { interface, servers } => {
            let servers = servers
                .iter()
                .map(|server| parse_ipv4(server).map(|address| address.to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            match config.network {
                NetworkKind::Nmcli => {
                    let connection = format!("anet-{interface}");
                    run(
                        &programs.nmcli,
                        &[
                            "--wait",
                            "15",
                            "connection",
                            "modify",
                            "id",
                            &connection,
                            "ipv4.dns",
                            &servers.join(","),
                            "ipv4.ignore-auto-dns",
                            "yes",
                        ],
                        &[],
                    )?;
                    run(
                        &programs.nmcli,
                        &["--wait", "15", "connection", "up", "id", &connection],
                        &[],
                    )
                }
                NetworkKind::Netplan => {
                    write_private(
                        &programs
                            .netplan_directory
                            .join(format!("91-anet-{interface}-dns.yaml")),
                        &format!(
                            "network:\n  version: 2\n  ethernets:\n    {interface}:\n      nameservers:\n        addresses: [{}]\n",
                            servers.join(", ")
                        ),
                    )?;
                    run(&programs.netplan, &["apply"], &[])
                }
                NetworkKind::None => unreachable_network(),
            }
        }
        HostChange::Time { unix_seconds } => {
            run(
                &programs.date,
                &["--utc", &format!("--set=@{unix_seconds}")],
                &[],
            )?;
            run(&programs.hwclock, &["--systohc", "--utc"], &[])
        }
        HostChange::Reboot { .. } => run(&programs.systemctl, &["reboot"], &[]),
        HostChange::Output { pin, high } => {
            let value = config.gpio_root.join(format!("gpio{pin}")).join("value");
            write_pin(&value, if *high { b"1" } else { b"0" })
        }
    }
}

fn unreachable_network() -> Result<(), HelperError> {
    Err(HelperError::Refused(
        "the site has not allowed network changes".to_string(),
    ))
}

/// Changes an interface's address with the old profile kept until the new
/// one is up (specs/0120, LCS-22 to LCS-24). `anet-<interface>` is the
/// profile in use; `anet-<interface>-next` exists only inside a change. The
/// new profile is a copy of the old one, so what was set on it beside the
/// address, the DNS servers among it, carries over.
fn nmcli_address(
    programs: &Programs,
    interface: &str,
    address: Option<&StaticAddress>,
) -> Result<(), HelperError> {
    let in_use = format!("anet-{interface}");
    let next = format!("anet-{interface}-next");

    let mut old_profile_exists = nmcli_profile_exists(programs, &in_use)?;
    if nmcli_profile_exists(programs, &next)? {
        if old_profile_exists {
            // An earlier change stopped before its new profile was up.
            nmcli_delete(programs, &next)?;
        } else {
            // An earlier change stopped after it removed the old profile
            // and before it named the new one, which is the one in use.
            nmcli_rename(programs, &next, &in_use)?;
            old_profile_exists = true;
        }
    }

    let prepared = if old_profile_exists {
        nmcli(programs, &["connection", "clone", "id", &in_use, &next]).and_then(|()| {
            let mut arguments = vec!["connection", "modify", "id", next.as_str()];
            let settings = ipv4_settings(address, true);
            arguments.extend(settings.iter().map(String::as_str));
            nmcli(programs, &arguments)
        })
    } else {
        let mut arguments = vec![
            "connection",
            "add",
            "type",
            "ethernet",
            "ifname",
            interface,
            "con-name",
            next.as_str(),
        ];
        let settings = ipv4_settings(address, false);
        arguments.extend(settings.iter().map(String::as_str));
        nmcli(programs, &arguments)
    };
    let brought_up = prepared.and_then(|()| nmcli(programs, &["connection", "up", "id", &next]));
    if let Err(failure) = brought_up {
        return Err(abandon_new_profile(
            programs,
            &next,
            old_profile_exists.then_some(in_use.as_str()),
            failure,
        ));
    }

    if old_profile_exists {
        nmcli_delete(programs, &in_use)?;
    }
    nmcli_rename(programs, &next, &in_use)
}

/// The IPv4 settings of a profile. A copy of an old profile also has the
/// settings it must lose cleared: its addresses when the interface goes to
/// DHCP, its gateway when the new address has none.
fn ipv4_settings(address: Option<&StaticAddress>, clear_old_settings: bool) -> Vec<String> {
    let mut settings = Vec::new();
    let mut set = |name: &str, value: String| {
        settings.push(name.to_string());
        settings.push(value);
    };
    match address {
        None => {
            set("ipv4.method", "auto".to_string());
            if clear_old_settings {
                set("ipv4.addresses", String::new());
                set("ipv4.gateway", String::new());
            }
        }
        Some(address) => {
            set("ipv4.method", "manual".to_string());
            set(
                "ipv4.addresses",
                format!("{}/{}", address.address, address.prefix),
            );
            match address.gateway {
                Some(gateway) => set("ipv4.gateway", gateway.to_string()),
                None if clear_old_settings => set("ipv4.gateway", String::new()),
                None => {}
            }
        }
    }
    settings
}

/// Removes a new profile that could not be made or brought up and puts the
/// old one, where there was one, back in use. Returns the failure to
/// report, with what could not be undone added to it.
fn abandon_new_profile(
    programs: &Programs,
    new_profile: &str,
    old_profile: Option<&str>,
    failure: HelperError,
) -> HelperError {
    let removed = nmcli_delete(programs, new_profile);
    let restored = match old_profile {
        Some(old_profile) => nmcli(programs, &["connection", "up", "id", old_profile]),
        None => Ok(()),
    };
    let not_undone: Vec<String> = [removed, restored]
        .into_iter()
        .filter_map(|undone| undone.err().map(|error| error.to_string()))
        .collect();
    if not_undone.is_empty() {
        return failure;
    }
    HelperError::Failed(format!(
        "{failure}; and the change could not be undone: {}",
        not_undone.join("; ")
    ))
}

fn nmcli(programs: &Programs, arguments: &[&str]) -> Result<(), HelperError> {
    let mut with_wait = vec!["--wait", "15"];
    with_wait.extend_from_slice(arguments);
    run(&programs.nmcli, &with_wait, &[])
}

fn nmcli_profile_exists(programs: &Programs, profile: &str) -> Result<bool, HelperError> {
    let ended = run_to_end(
        &programs.nmcli,
        &["--wait", "15", "connection", "show", "id", profile],
        &[NMCLI_NOT_FOUND],
    )?;
    Ok(ended == Ended::Succeeded)
}

/// Deletes a profile; one that does not exist is already gone.
fn nmcli_delete(programs: &Programs, profile: &str) -> Result<(), HelperError> {
    run(
        &programs.nmcli,
        &["--wait", "15", "connection", "delete", "id", profile],
        &[NMCLI_NOT_FOUND],
    )
}

fn nmcli_rename(programs: &Programs, profile: &str, new_name: &str) -> Result<(), HelperError> {
    nmcli(
        programs,
        &[
            "connection",
            "modify",
            "id",
            profile,
            "connection.id",
            new_name,
        ],
    )
}

/// The netplan file for one interface; every value in it was parsed as a
/// number or an address first, so nothing else can reach the YAML.
fn netplan_address(interface: &str, address: Option<&StaticAddress>) -> String {
    let mut text = format!("network:\n  version: 2\n  ethernets:\n    {interface}:\n");
    match address {
        None => text.push_str("      dhcp4: true\n"),
        Some(address) => {
            text.push_str(&format!(
                "      dhcp4: false\n      addresses: [{}/{}]\n",
                address.address, address.prefix
            ));
            if let Some(gateway) = address.gateway {
                text.push_str(&format!(
                    "      routes:\n        - to: default\n          via: {gateway}\n"
                ));
            }
        }
    }
    text
}

fn write_private(path: &Path, text: &str) -> Result<(), HelperError> {
    let io = |error: std::io::Error| HelperError::Failed(format!("{}: {error}", path.display()));
    let temporary = path.with_extension("yaml.new");
    {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        let mut file = options.open(&temporary).map_err(io)?;
        file.write_all(text.as_bytes()).map_err(io)?;
        file.sync_all().map_err(io)?;
    }
    std::fs::rename(&temporary, path).map_err(io)
}

fn write_pin(path: &Path, value: &[u8]) -> Result<(), HelperError> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = options
        .open(path)
        .map_err(|error| HelperError::Failed(format!("{}: {error}", path.display())))?;
    file.write_all(value)
        .map_err(|error| HelperError::Failed(format!("{}: {error}", path.display())))
}

/// How a program that did not fail ended.
#[derive(Debug, PartialEq, Eq)]
enum Ended {
    Succeeded,
    /// With one of the statuses the caller reads as an answer.
    WithAcceptedStatus,
}

/// Runs `program` with `arguments` and a fixed environment, within the
/// deadline; an exit status in `accepted` counts as success too.
fn run(program: &Path, arguments: &[&str], accepted: &[i32]) -> Result<(), HelperError> {
    run_to_end(program, arguments, accepted).map(|_ended| ())
}

fn run_to_end(program: &Path, arguments: &[&str], accepted: &[i32]) -> Result<Ended, HelperError> {
    let mut child = Command::new(program)
        .args(arguments)
        .env_clear()
        .env("PATH", "/usr/sbin:/usr/bin:/sbin:/bin")
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            HelperError::Failed(format!("{} could not start: {error}", program.display()))
        })?;
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() < COMMAND_DEADLINE => {
                std::thread::sleep(Duration::from_millis(20))
            }
            Ok(None) => {
                child.kill().map_err(|error| {
                    HelperError::Failed(format!(
                        "{} could not be stopped: {error}",
                        program.display()
                    ))
                })?;
                child
                    .wait()
                    .map_err(|error| HelperError::Failed(error.to_string()))?;
                return Err(HelperError::Failed(format!(
                    "{} did not finish within {} seconds",
                    program.display(),
                    COMMAND_DEADLINE.as_secs()
                )));
            }
            Err(error) => {
                return Err(HelperError::Failed(format!(
                    "{}: {error}",
                    program.display()
                )));
            }
        }
    };
    if status.success() {
        return Ok(Ended::Succeeded);
    }
    if status.code().is_some_and(|code| accepted.contains(&code)) {
        return Ok(Ended::WithAcceptedStatus);
    }
    let mut error_output = Vec::new();
    if let Some(stderr) = child.stderr.take() {
        stderr
            .take(ERROR_BYTES as u64)
            .read_to_end(&mut error_output)
            .map_err(|error| HelperError::Failed(error.to_string()))?;
    }
    Err(HelperError::Failed(format!(
        "{} {} ended with {status}: {}",
        program.display(),
        arguments.join(" "),
        String::from_utf8_lossy(&error_output).trim()
    )))
}

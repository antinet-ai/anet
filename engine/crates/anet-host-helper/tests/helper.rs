//! The helper's checks, changes and socket (specs/0039, HHL-1 to HHL-4).
#![cfg(unix)]

use anet_host_helper::apply::{Programs, apply};
use anet_host_helper::config::NetworkKind;
use anet_host_helper::{HelperConfig, HelperError, HostChange};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

fn config(network: NetworkKind, gpio_root: &Path) -> HelperConfig {
    HelperConfig {
        engine_user: "anet".to_string(),
        network,
        interfaces: vec!["eth0".to_string()],
        time: true,
        reboot: true,
        outputs: vec![17],
        gpio_root: gpio_root.to_path_buf(),
    }
}

/// Stand-in programs that append their arguments, one call per line, to a
/// log beside them; `nmcli` answers 10 (no such connection) to `show` and
/// `delete`, as on a machine with no profile of ours.
fn stand_ins(root: &Path) -> (Programs, PathBuf) {
    stand_ins_with_nmcli(
        root,
        "case \"$*\" in *show*|*delete*) exit 10;; esac\nexit 0\n",
    )
}

/// As `stand_ins`, with `nmcli` answering as `nmcli_body` says.
fn stand_ins_with_nmcli(root: &Path, nmcli_body: &str) -> (Programs, PathBuf) {
    let log = root.join("calls.log");
    let make = |name: &str, body: &str| {
        let path = root.join(name);
        std::fs::write(
            &path,
            format!("#!/bin/sh\necho \"{name} $*\" >> {}\n{body}", log.display()),
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    };
    let netplan_directory = root.join("netplan.d");
    std::fs::create_dir(&netplan_directory).unwrap();
    let programs = Programs {
        nmcli: make("nmcli", nmcli_body),
        netplan: make("netplan", "exit 0\n"),
        date: make("date", "exit 0\n"),
        hwclock: make("hwclock", "exit 0\n"),
        systemctl: make("systemctl", "exit 0\n"),
        netplan_directory,
    };
    (programs, log)
}

fn calls(log: &Path) -> Vec<String> {
    std::fs::read_to_string(log)
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect()
}

fn refused(result: Result<(), HelperError>) -> String {
    match result {
        Err(HelperError::Refused(reason)) => reason,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// HHL-2: requests are parsed strictly and every value is checked.
#[test]
fn requests_are_parsed_and_checked_before_anything_runs() {
    let work = anet_test_support::private_temp_dir();
    let config = config(NetworkKind::Nmcli, work.path());
    for text in [
        r#"{"change":"reboot","reason":"x","now":true}"#,
        r#"{"change":"shell","command":"rm -rf /"}"#,
        r#"not json"#,
    ] {
        assert!(HostChange::parse(text.as_bytes()).is_err(), "{text}");
    }
    assert!(HostChange::parse(&vec![b' '; 4097]).is_err());
    let address = |address: &str, prefix: u8| HostChange::Address {
        interface: "eth0".to_string(),
        dhcp: false,
        address: Some(address.to_string()),
        prefix: Some(prefix),
        gateway: None,
    };
    for change in [
        address("10.0.0.300", 24),
        address("10.0.0.01", 24),
        address("10.0.0.2; reboot", 24),
        address("127.0.0.1", 8),
        address("10.0.0.2", 33),
        HostChange::Address {
            interface: "eth0".to_string(),
            dhcp: true,
            address: Some("10.0.0.2".to_string()),
            prefix: None,
            gateway: None,
        },
        HostChange::Dns {
            interface: "eth0".to_string(),
            servers: vec![],
        },
        HostChange::Dns {
            interface: "eth0".to_string(),
            servers: vec![
                "1.1.1.1".into(),
                "8.8.8.8".into(),
                "9.9.9.9".into(),
                "1.0.0.1".into(),
            ],
        },
        HostChange::Time { unix_seconds: 0 },
        HostChange::Time {
            unix_seconds: 5_000_000_000,
        },
        HostChange::Reboot {
            reason: String::new(),
        },
        HostChange::Reboot {
            reason: "line\nbreak".to_string(),
        },
        HostChange::Reboot {
            reason: "r".repeat(65),
        },
    ] {
        refused(change.check(&config));
    }
    assert!(address("10.0.0.2", 24).check(&config).is_ok());
}

/// HHL-3: what the site did not allow is refused, and the configuration
/// itself must be root's.
#[test]
fn changes_the_site_did_not_allow_are_refused() {
    let work = anet_test_support::private_temp_dir();
    let mut config = config(NetworkKind::Nmcli, work.path());
    config.time = false;
    config.reboot = false;
    let other_interface = HostChange::Dns {
        interface: "wlan0".to_string(),
        servers: vec!["1.1.1.1".to_string()],
    };
    assert!(refused(other_interface.check(&config)).contains("wlan0"));
    assert!(
        refused(
            HostChange::Time {
                unix_seconds: 1_800_000_000
            }
            .check(&config)
        )
        .contains("clock")
    );
    assert!(
        refused(
            HostChange::Reboot {
                reason: "nightly".to_string()
            }
            .check(&config)
        )
        .contains("reboot")
    );
    assert!(
        refused(
            HostChange::Output {
                pin: 18,
                high: true
            }
            .check(&config)
        )
        .contains("18")
    );

    for text in [
        r#"{"engine_user":"root","network":"none","interfaces":[],"time":false,"reboot":false,"outputs":[]}"#,
        r#"{"engine_user":"anet","network":"none","interfaces":["eth0"],"time":false,"reboot":false,"outputs":[]}"#,
        r#"{"engine_user":"anet","network":"nmcli","interfaces":["eth0;x"],"time":false,"reboot":false,"outputs":[]}"#,
        r#"{"engine_user":"anet","network":"nmcli","interfaces":[],"time":false,"reboot":false,"outputs":[],"shell":true}"#,
    ] {
        assert!(HelperConfig::parse(text.as_bytes()).is_err(), "{text}");
    }
    // A file this test's account wrote is not root's, so it is refused.
    let file = work.path().join("host-helper.json");
    std::fs::write(&file, r#"{"engine_user":"anet","network":"none","interfaces":[],"time":false,"reboot":false,"outputs":[]}"#).unwrap();
    let is_root = std::fs::metadata(&file)
        .map(|metadata| std::os::unix::fs::MetadataExt::uid(&metadata))
        .unwrap()
        == 0;
    if !is_root {
        assert!(matches!(
            HelperConfig::load(&file),
            Err(HelperError::Config(_))
        ));
    }
}

/// HHL-4: each change runs its fixed programs with checked argument lists.
#[test]
fn changes_run_their_fixed_programs_with_checked_arguments() {
    let work = anet_test_support::private_temp_dir();
    let (programs, log) = stand_ins(work.path());
    let pins = work.path().join("gpio");
    std::fs::create_dir_all(pins.join("gpio17")).unwrap();
    std::fs::write(pins.join("gpio17/value"), b"0").unwrap();
    let nmcli = config(NetworkKind::Nmcli, &pins);

    apply(
        &HostChange::Address {
            interface: "eth0".to_string(),
            dhcp: false,
            address: Some("192.0.2.10".to_string()),
            prefix: Some(24),
            gateway: Some("192.0.2.1".to_string()),
        },
        &nmcli,
        &programs,
    )
    .unwrap();
    apply(
        &HostChange::Dns {
            interface: "eth0".to_string(),
            servers: vec!["192.0.2.53".to_string()],
        },
        &nmcli,
        &programs,
    )
    .unwrap();
    apply(
        &HostChange::Time {
            unix_seconds: 1_800_000_000,
        },
        &nmcli,
        &programs,
    )
    .unwrap();
    apply(
        &HostChange::Reboot {
            reason: "nightly restart".to_string(),
        },
        &nmcli,
        &programs,
    )
    .unwrap();
    apply(
        &HostChange::Output {
            pin: 17,
            high: true,
        },
        &nmcli,
        &programs,
    )
    .unwrap();
    assert_eq!(
        calls(&log),
        [
            "nmcli --wait 15 connection show id anet-eth0",
            "nmcli --wait 15 connection show id anet-eth0-next",
            "nmcli --wait 15 connection add type ethernet ifname eth0 con-name anet-eth0-next ipv4.method manual ipv4.addresses 192.0.2.10/24 ipv4.gateway 192.0.2.1",
            "nmcli --wait 15 connection up id anet-eth0-next",
            "nmcli --wait 15 connection modify id anet-eth0-next connection.id anet-eth0",
            "nmcli --wait 15 connection modify id anet-eth0 ipv4.dns 192.0.2.53 ipv4.ignore-auto-dns yes",
            "nmcli --wait 15 connection up id anet-eth0",
            "date --utc --set=@1800000000",
            "hwclock --systohc --utc",
            "systemctl reboot",
        ]
    );
    assert_eq!(std::fs::read(pins.join("gpio17/value")).unwrap(), b"1");

    let netplan = config(NetworkKind::Netplan, &pins);
    apply(
        &HostChange::Address {
            interface: "eth0".to_string(),
            dhcp: true,
            address: None,
            prefix: None,
            gateway: None,
        },
        &netplan,
        &programs,
    )
    .unwrap();
    let written = programs.netplan_directory.join("90-anet-eth0.yaml");
    assert_eq!(
        std::fs::read_to_string(&written).unwrap(),
        "network:\n  version: 2\n  ethernets:\n    eth0:\n      dhcp4: true\n"
    );
    assert_eq!(
        std::fs::metadata(&written).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(calls(&log).last().unwrap(), "netplan apply");

    // A program that fails is reported with its status and error output.
    std::fs::write(
        &programs.date,
        "#!/bin/sh\necho 'clock is locked' >&2\nexit 3\n",
    )
    .unwrap();
    let failed = apply(
        &HostChange::Time {
            unix_seconds: 1_800_000_000,
        },
        &nmcli,
        &programs,
    );
    match failed {
        Err(HelperError::Failed(reason)) => assert!(reason.contains("clock is locked"), "{reason}"),
        other => panic!("expected a failure, got {other:?}"),
    }
}

fn static_address() -> HostChange {
    HostChange::Address {
        interface: "eth0".to_string(),
        dhcp: false,
        address: Some("192.0.2.10".to_string()),
        prefix: Some(24),
        gateway: None,
    }
}

/// specs/0120 LCS-22, LCS-24: with a profile in use, the new one is a copy of
/// it, so its other settings carry over, and it is up before the old one is
/// removed.
#[test]
fn an_address_change_brings_the_new_profile_up_before_it_removes_the_old() {
    let work = anet_test_support::private_temp_dir();
    let (programs, log) = stand_ins_with_nmcli(
        work.path(),
        "case \"$*\" in *'show id anet-eth0-next'*) exit 10;; esac\nexit 0\n",
    );
    let nmcli = config(NetworkKind::Nmcli, work.path());

    apply(&static_address(), &nmcli, &programs).unwrap();
    assert_eq!(
        calls(&log),
        [
            "nmcli --wait 15 connection show id anet-eth0",
            "nmcli --wait 15 connection show id anet-eth0-next",
            "nmcli --wait 15 connection clone id anet-eth0 anet-eth0-next",
            "nmcli --wait 15 connection modify id anet-eth0-next ipv4.method manual ipv4.addresses 192.0.2.10/24 ipv4.gateway ",
            "nmcli --wait 15 connection up id anet-eth0-next",
            "nmcli --wait 15 connection delete id anet-eth0",
            "nmcli --wait 15 connection modify id anet-eth0-next connection.id anet-eth0",
        ]
    );

    std::fs::remove_file(&log).unwrap();
    apply(
        &HostChange::Address {
            interface: "eth0".to_string(),
            dhcp: true,
            address: None,
            prefix: None,
            gateway: None,
        },
        &nmcli,
        &programs,
    )
    .unwrap();
    assert_eq!(
        calls(&log)[3],
        "nmcli --wait 15 connection modify id anet-eth0-next ipv4.method auto ipv4.addresses  ipv4.gateway "
    );
}

/// specs/0120 LCS-23: a new profile that does not come up is removed and the
/// old one is brought up again; the old one is never deleted.
#[test]
fn a_new_profile_that_does_not_come_up_is_undone() {
    let work = anet_test_support::private_temp_dir();
    let (programs, log) = stand_ins_with_nmcli(
        work.path(),
        "case \"$*\" in *'show id anet-eth0-next'*) exit 10;; *'up id anet-eth0-next'*) echo 'no carrier' >&2; exit 4;; esac\nexit 0\n",
    );
    let nmcli = config(NetworkKind::Nmcli, work.path());

    match apply(&static_address(), &nmcli, &programs) {
        Err(HelperError::Failed(reason)) => assert!(reason.contains("no carrier"), "{reason}"),
        other => panic!("expected a failure, got {other:?}"),
    }
    let calls = calls(&log);
    assert_eq!(
        calls[4..],
        [
            "nmcli --wait 15 connection up id anet-eth0-next",
            "nmcli --wait 15 connection delete id anet-eth0-next",
            "nmcli --wait 15 connection up id anet-eth0",
        ]
    );
    assert!(!calls.contains(&"nmcli --wait 15 connection delete id anet-eth0".to_string()));
}

/// specs/0120 LCS-23: with no profile of ours to go back to, a failed new one
/// is still removed.
#[test]
fn a_first_profile_that_does_not_come_up_is_removed() {
    let work = anet_test_support::private_temp_dir();
    let (programs, log) = stand_ins_with_nmcli(
        work.path(),
        "case \"$*\" in *show*) exit 10;; *' up id '*) exit 4;; esac\nexit 0\n",
    );
    let nmcli = config(NetworkKind::Nmcli, work.path());

    assert!(matches!(
        apply(&static_address(), &nmcli, &programs),
        Err(HelperError::Failed(_))
    ));
    assert_eq!(
        calls(&log)[3..],
        [
            "nmcli --wait 15 connection up id anet-eth0-next",
            "nmcli --wait 15 connection delete id anet-eth0-next",
        ]
    );
}

/// specs/0120 LCS-22: a change that stopped between removing the old profile
/// and naming the new one is finished first, so the profile in use is never
/// the one deleted.
#[test]
fn a_change_that_stopped_before_its_rename_is_finished_first() {
    let work = anet_test_support::private_temp_dir();
    let (programs, log) = stand_ins_with_nmcli(
        work.path(),
        "case \"$*\" in *'show id anet-eth0-next'*) exit 0;; *'show id anet-eth0'*) exit 10;; esac\nexit 0\n",
    );
    let nmcli = config(NetworkKind::Nmcli, work.path());

    apply(&static_address(), &nmcli, &programs).unwrap();
    assert_eq!(
        calls(&log)[..4],
        [
            "nmcli --wait 15 connection show id anet-eth0",
            "nmcli --wait 15 connection show id anet-eth0-next",
            "nmcli --wait 15 connection modify id anet-eth0-next connection.id anet-eth0",
            "nmcli --wait 15 connection clone id anet-eth0 anet-eth0-next",
        ]
    );
}

/// HHL-1: the socket serves the engine's account only.
#[test]
fn only_the_engine_account_is_served() {
    use anet_host_helper::server::{bind, handle, peer_uid};
    let work = anet_test_support::private_temp_dir();
    let (programs, log) = stand_ins(work.path());
    let config = config(NetworkKind::Nmcli, work.path());
    let socket = work.path().join("socket");
    // SAFETY: getuid and getgid have no preconditions.
    let (uid, gid) = unsafe { (libc::getuid(), libc::getgid()) };
    let listener = bind(&socket, gid).unwrap();
    assert_eq!(
        std::fs::metadata(&socket).unwrap().permissions().mode() & 0o777,
        0o660
    );

    for (engine_uid, answered) in [(uid.wrapping_add(1), false), (uid, true)] {
        let path = socket.clone();
        let client = std::thread::spawn(move || {
            anet_host_helper::client::request(
                &path,
                &HostChange::Reboot {
                    reason: "test".to_string(),
                },
                std::time::Duration::from_secs(5),
            )
        });
        let (stream, _) = listener.accept().unwrap();
        assert_eq!(peer_uid(&stream).unwrap(), uid);
        handle(stream, engine_uid, &config, &programs);
        let result = client.join().unwrap();
        assert_eq!(result.is_ok(), answered, "{result:?}");
    }
    assert_eq!(calls(&log), ["systemctl reboot"]);
}

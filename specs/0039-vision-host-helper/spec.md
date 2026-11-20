# 0039 The privileged host helper

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The host changes refused since specs/0033 (network, time, reboot, reset, restart schedule, run mode, alarm outputs), brought back through a separate root process. AGENTS.md section 2 (each program has only the permissions it needs; log security events; secure defaults), section 6 (Antinet never triggers machine actions by itself: the alarm outputs stay the site's wiring and choice) |
| Affects | New crate `engine/crates/anet-host-helper` (the helper binary and its request types); `anet-serve` (`vision/protocol.rs`: the host messages; `vision/supervisor.rs`: forwarding to the helper and recording; `config.rs`: `--host-helper`); `anet-cli` (`serve --host-helper`; `service install --host-helper`, the helper's unit and configuration); `anet-trust` (`security_log.rs`: an event kind); `vision/src` (`platform`: network, time, reboot and alarm outputs asking the service instead of the host; `network/channel/ServiceChannel`: the host messages; `util/RefusedFeatures.h`); tests; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-20 ("finish the rest") |

## Problem and outcome

A box on a site is set up through its console: its address, its DNS servers, its clock, a nightly restart, a reboot after a change, and alarm outputs wired to a light or a relay. Since specs/0033 every one of these is refused, because the worker runs under the engine's account, which may not and should not change the host. A site therefore has to log in to the box's shell for each of them, which most sites cannot do and should not need to.

The outcome: a site that installs the host helper gets these changes back from the console, each one checked against what the site allowed when it installed the helper, done by a small root process that does nothing else, and recorded with who asked for it; a site that does not install it keeps today's refusals.

## Intent

Add a root helper with a closed set of typed host changes, reachable only from the engine's account over a local socket, configured by the site at install, and route the worker's host changes to it through the service, which authorises and records each one.

## Context

Checked on 2026-11-20.

- Read from source: the worker's host changes are network addresses and DNS (`nmcli` on Rockchip builds, `netplan` plus `ip`/`ifconfig`/`dhclient` and `/etc/resolv.conf` on Sophon builds), the clock (`settimeofday` and `hwclock -wu`), reboot (`reboot`) and factory reset (the worker's data, then reboot), a restart schedule and a run mode that both end in a reboot, alarm outputs (writing `/sys/class/gpio/gpio<N>/value`) and a watchdog (`/dev/watchdog`). Every command runs through `Exec(argv)` without a shell; the netplan writer puts the address, gateway and DNS into YAML without checking them.
- Read from source: each is refused by `kHostChangesAllowed` in the worker; the console routes are refused by name and need `ManageVisionSystem` in the service.
- Read from our code: the installed service runs as `anet` with no capabilities, `ProtectSystem=strict`, `PrivateDevices=yes`, `ProtectClock=yes` and a private network, so the host refuses these changes too, whatever the worker tried. The engine has no privileged process today; it checks peers on its own socket by their credentials (`peer.rs`).
- Decided: the worker's own operating-system account (moved here from specs/0033) is not part of this spec. Starting the worker as another account needs either `CAP_SETUID` in the service, with which a compromised service could become any account including root, or a root process that starts the worker, which is a second supervisor; both are worse than today's shared account. It stays in TODO.md with that reason.

## Scope

In: the helper binary, its configuration, its unit and socket; the typed changes `address`, `dns`, `time`, `reboot` and `output`; the service's forwarding, authorisation and records; the worker's platform calls asking the service; install with `--host-helper`.

Out: the worker's own account (Context); the watchdog, which belongs to the service manager and the board, not to a console route; NTP synchronisation, which belongs to the host's own time service; Windows.

## Requirements

| ID | Requirement |
|---|---|
| HHL-1 | `anet-host-helper` SHALL run as root under its own systemd unit, listen only on `/run/anet-host-helper/socket` (directory `0750` root and the engine's group, socket `0660`), and serve a connection only when its peer's uid is the engine's account; any other peer SHALL be closed without reading. |
| HHL-2 | A request SHALL be one JSON object of at most 4 KiB naming one change, parsed with unknown fields refused: `address {interface, dhcp, address, prefix, gateway}`, `dns {interface, servers}`, `time {unix_seconds}`, `reboot {reason}`, `output {pin, high}`. Every value SHALL be checked before any command runs: interface names and pins only from the configuration, IPv4 addresses as four decimal octets, a prefix from 1 to 32, at most three DNS servers, a time between 2020 and 2100, a reason of at most 64 printable characters. |
| HHL-3 | The helper SHALL read `/etc/anet/host-helper.json`, owned by root and not writable by others, naming `network` (`nmcli`, `netplan` or `none`), the `interfaces` it may change, `time` (true or false), `reboot` (true or false) and `outputs` (pin numbers); a change the file does not allow SHALL be refused with the reason, and no change SHALL run any command not named in this spec, always as an argument list without a shell. |
| HHL-4 | The helper SHALL make each change with fixed programs by absolute path: `nmcli`, or `netplan` with a file it writes itself with the checked values and mode `0600`; `date` and `hwclock` for the clock; `systemctl reboot`; and a write of `0` or `1` to the configured pin's `value` file under `/sys/class/gpio`. It SHALL answer with success or the command's exit status and its first 512 bytes of error output, and write each request and outcome to its journal. |
| HHL-5 | `anet serve --host-helper <socket>` SHALL forward the worker's host requests to the helper, each with a deadline of 30 seconds, and record a `vision_host_change` security event with the change, its values, who asked (the person behind the console request, or `worker` for a scheduled restart and an alarm output) and the outcome; without `--host-helper` every host request SHALL be refused with a text naming `anet service install --host-helper`. |
| HHL-6 | The worker SHALL ask the service for every host change it makes today (address, DNS, time, reboot, factory reset's reboot, scheduled restart, run mode's reboot, alarm output) through a `host` message carrying the change and the console request it serves, if any, and SHALL change nothing on the host itself; the console routes SHALL no longer be refused by name. |
| HHL-7 | `anet service install --with-host-helper` SHALL install the helper's unit from the release, create its configuration with every change off unless the matching options name them (`--host-network nmcli|netplan --host-interface <name>`, `--host-time`, `--host-reboot`, `--host-output <pin>`), checked before anything is installed, and name the `--host-helper <socket>` the vision service is to be given; `anet service uninstall` SHALL remove the helper with the engine. Linux releases SHALL carry `anet-host-helper`. |
| HHL-8 | `security/threat-model.md` SHALL describe the helper, its socket, its configuration and its records. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| HHL-1 | Linux test as root: a peer of another uid is closed; the socket's and directory's modes. | Run 2026-11-21 in the systemd container (`anet-systemd`, Debian 12) from a signed release built by `release.sh`: `host-helper.sh` passed: the helper runs as root; the socket is root:anet 0660 in a root:anet 0750 folder; an account outside the group cannot connect, and one inside the group but not `anet` is closed unanswered. `only_the_engine_account_is_served` passed on Linux. |
| HHL-2 | Unit tests of the parser: each refusal, unknown fields, oversize. | `requests_are_parsed_and_checked_before_anything_runs` passed on Linux 2026-11-21 (`anet-host-helper`, 4 of 4); the systemd run refuses an unknown field. |
| HHL-3 | Unit tests: a change the configuration does not allow is refused; a configuration writable by others is refused. | `changes_the_site_did_not_allow_are_refused` passed; in the systemd run a reboot and pin 4 are refused with their reason by a configuration that names only pin 17. |
| HHL-4 | Linux test in a container with stand-in `nmcli`, `netplan`, `ip`, `date`, `hwclock` and `systemctl` programs that record their arguments and a stand-in pin directory: the argument lists, the netplan file and the pin's value. | `changes_run_their_fixed_programs_with_checked_arguments` passed on Linux against stand-in `nmcli`, `netplan`, `ip`, `date`, `hwclock` and `systemctl` and a stand-in pin directory; in the systemd run the allowed pin reaches its `gpio17/value` path and the journal holds each request. |
| HHL-5 | Linux stub test: a host request through the service reaches a stand-in helper, is recorded with person and outcome, and is refused without `--host-helper`. | Run on Linux arm64 container (`anet-linux-build`, privileged, own cgroup), 2026-11-21: `a_host_change_reaches_the_helper_and_is_recorded` passed: with `--host-helper` a console clock change reaches a stand-in helper as `{"change":"time","unix_seconds":1800000000}` and is recorded done with the person who asked; `the_real_worker_listens_on_nothing_and_refuses_what_waits` records the same change refused, naming `--with-host-helper`, without a helper. |
| HHL-6 | Catch2: each platform call sends its `host` message and runs nothing; the routes answer through the service. | Run on the native arm64 RV1126B build (`anet-vision-native-arm64`), 2026-11-21: `[platform][host-helper]`, `[time]` and `[network-config]` passed: each platform call sends its `host` message, runs nothing, and a refusal commits nothing; the routes are no longer refused by name (`[ApiRouter]`). |
| HHL-7 | The systemd end-to-end check: `install --host-helper` starts both units, the configuration holds only what was named, uninstall removes both. | Same systemd run: an install naming a network kind the helper refuses changes nothing; `--with-host-helper --host-output 17` starts both units, names `--host-helper /run/anet-host-helper/socket`, and writes a root 0644 configuration with only pin 17; `anet service uninstall` stops and removes the helper. Found and fixed here: the release check listed a Linux release's files without `anet-host-helper`, so a release carrying it was refused. |
| HHL-8 | The threat model's diff. | The threat model's helper rows and attack surface 22, committed in a0e8dfc. |

## Design

**A helper that only knows five changes.** The helper takes typed changes, not commands: nothing the worker or the console sends becomes an argument without being checked as an address, a name from the configuration, a number or a time. It has no network, no routes and no state beyond its configuration.

**The service stands between the worker and the helper.** The worker never reaches the helper's socket (only the engine's account may, and the service is the only process of that account that talks to it), so a compromised worker can ask only what the service forwards, and every request carries the person who asked or is marked as the worker's own.

**The site decides at install.** Which interfaces, which pins, whether the clock or a reboot may change: the root-owned configuration says so, and a console never widens it.

**Alternatives considered.** *Give the service capabilities.* `CAP_NET_ADMIN`, `CAP_SYS_TIME` and `CAP_SYS_BOOT` in the engine's unit would put host power in the process that parses every request; rejected. *polkit rules for the engine's account.* Ties the product to polkit and to command-line tools' own policy names; rejected. *setuid programs.* Rejected outright.

**Trade-offs.** A second unit to install and update, and one more root process on the box. Reversible: without `--host-helper` nothing changes.

## Risks and open questions

1. **The commands themselves.** `nmcli`, `netplan` and `hwclock` behave as their distributions ship them; the tests check the argument lists against stand-ins, and a run on a real Rockchip board and an Ubuntu box is owed (TODO.md).

## Status log

- 2026-11-20: Drafted and approved by Ibrahim Rayamah by delegation ("finish the rest"). Decided under that delegation, as the strictest option verifiable here: typed changes only, each allowed by a root-owned file written at install; the service, not the worker, talks to the helper and records every change; the worker's own account deferred because both ways to start it under another account widen what a compromise reaches; watchdog and NTP left to the host.
- 2026-11-20: Amended under the same delegation while building it: the install option is `--with-host-helper`, since `--host-helper <socket>` is the service's; a DNS change names its interface, which both `nmcli` and `netplan` need; the installed engine's unit does not start the vision tier yet (found here and recorded in TODO.md), so install names the `--host-helper` flag for whoever starts `anet serve --vision` rather than writing it into that unit.
- 2026-11-21: Implemented. Evidence as above. Owed in TODO.md: the commands on a real Rockchip board and an Ubuntu box.

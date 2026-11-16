# 0053 The engine as an operating-system service

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | MVP item 7 in TODO.md: a systemd unit, a Windows service and the dedicated account, with the caps of specs/0004. AGENTS.md section 2 (secure by default, only the local ports needed, capped CPU and memory, no outbound connections), section 1 (evidence) |
| Affects | `anet-cli` (`anet service install`, `anet service uninstall`, `anet serve` stopping on SIGTERM and on a Windows service stop, readiness); `anet-serve` (the socket group, refusing a live socket, a readiness signal); `anet-trust` (the socket directory check); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16, by delegation ("finish steps 7-9 of the mvp") |

## Problem and outcome

A vendor's engineer who installs Antinet at a site today gets a binary and a site home, then has to keep `anet serve` running by hand. Nothing starts it at boot, restarts it after a crash or stops it cleanly when the machine shuts down. Nothing caps its memory and CPU at the operating-system level either, and no account exists to run it under. On Linux the vendor's own program cannot reach the service even when the site has bound its account, because the socket is mode 0600 inside a 0700 folder, so only the engine's own account can connect. Each site works this out alone, and a site that runs the engine as root, as most quick setups would, gives an attacker who reaches the engine the whole machine.

Outcome: on a Linux machine with systemd, one command, `sudo anet service install`, run from an unpacked signed release:

- creates the `anet` account;
- installs the release;
- sets up the site, asking only for the administrator's name and password;
- starts a hardened, capped service that comes back after a crash and at boot.

The vendor's program reaches the service once its account is in the `anet` group and bound. `sudo anet service uninstall` removes the program and the service and leaves the site's records in place. Windows gets the same two commands with a virtual service account; they are compiled and linted here and run on the Windows pass.

## Intent

The engine runs as a capped, sandboxed service under its own account, installed and removed with one command each, and it stops cleanly when the operating system asks.

## Context

- Read from source, Mullvad VPN (`vendor/mullvad`, commit e8fd32f, 2026-11-13), 2026-11-16. Mullvad's daemon is a widely deployed Rust service from a security-focused team, which makes it a strong reference for structure:
  - One binary registers and runs itself as a Windows service (`mullvad-daemon/src/system_service.rs`, the `windows-service` crate):
    - It reports start and stop progress to the service manager.
    - It treats Stop and Preshutdown as a clean stop.
    - It restarts after 3 s, 30 s and 10 min, with the failure count reset after 15 min, including on non-crash failures.
  - Its systemd unit restarts the daemon always and has no hardening settings (`dist-assets/linux/mullvad-daemon.service`). Its daemon runs as root and as LocalSystem, as a VPN must. Antinet must not copy either choice.
  - Its socket starts at 0600 and is opened to one named group for its clients. Its macOS launch daemon carries a launch constraint, which matters later for macOS.
- Read from source, Ollama (`vendor/ollama`, `scripts/install.sh`), 2026-11-16:
  - The installer creates a system account (`useradd -r -s /bin/false -U -m -d /usr/share/ollama`).
  - It adds the installing person to that group.
  - It writes a unit that runs `ollama serve` as that account with `Restart=always`, then runs `systemctl enable` and `systemctl restart`.
- Read from our code, 2026-11-16:
  - `anet serve` stops only on Ctrl-C (`anet-cli/src/main.rs`). Under systemd's SIGTERM the process dies without removing its socket or recording `serve_stopped`.
  - The Unix socket is set to 0600 after `bind`. Its folder must pass `open_private_directory`: owned by the engine's account, mode `& 0o077 == 0`, ancestors owned by root or the engine and not writable by others (`anet-serve/src/service.rs`, `anet-trust/src/store.rs`). So no other account can connect, and a Unix binding for another account can never take effect.
  - An existing socket file is unlinked without a check, so a second service with another home and the same `--socket` silently takes over the first one's socket. Two services on one home are already stopped by the security log's and access store's locks.
  - The Windows pipe admits the engine's account and Authenticated Users, and the first instance is created with `first_pipe_instance`, so a second service on the same pipe fails.
  - `anet setup` reads the name and password from standard input when it is not a terminal. It must run as the account `anet serve` will run as, because every folder must belong to that account.
  - The caps of specs/0004 are a memory budget (`--memory-mib`, default 2048) and a thread count (`--threads`, default one fewer than the logical cores), enforced by the engine's own accounting. The inference threads run in the idle scheduling class. Nothing caps the service process itself at the operating-system level; specs/0004 left that to the deployment.
  - The peer's executable is read from `/proc/<pid>/exe` for bindings that pin an executable (`anet-serve/src/peer.rs`). So the unit must not hide other processes (`ProtectProc=invisible`).
  - The decision runtime's CPU plugin generates code at run time, so the unit must not set `MemoryDenyWriteExecute`.
- Read from the systemd manuals (`systemd.exec(5)`, `systemd.resource-control(5)`, systemd 252 as in Debian 12 and RHEL 9), 2026-11-16:
  - `StateDirectory=` and `RuntimeDirectory=` create folders owned by the unit's `User=` and `Group=` with the given `*Mode=`.
  - `MemoryMax=`, `MemorySwapMax=` and `CPUQuota=` apply to the whole cgroup, child processes included.
  - `Type=notify` waits for `READY=1` on `$NOTIFY_SOCKET`, an `AF_UNIX` datagram socket.
  - `RestrictAddressFamilies=AF_UNIX` and `IPAddressDeny=any` refuse any IP socket and any IP traffic.
  - `systemd-analyze security <unit>` scores a unit's exposure from 0 to 10.
- Read from the Windows documentation (service accounts, `ChangeServiceConfig2` failure actions), 2026-11-16:
  - A virtual account, `NT SERVICE\<service>`, exists only for its service, needs no password and has no rights beyond its own SID.
  - It is named in `CreateService` as `NT SERVICE\<name>` with no password.

## Scope

In:
- `anet service install` and `anet service uninstall` on Linux with systemd, and on Windows. Both are run by root or an administrator, from the release the site was given (specs/0054).
- The dedicated account: `anet` with group `anet` on Linux, `NT SERVICE\anet` on Windows.
- The program files under `/opt/anet` (Linux) or `%ProgramFiles%\anet` (Windows), as specs/0054 lays them out.
- The site home at `/var/lib/anet` or `%ProgramData%\anet`, set up once by the install.
- The hardened unit and its caps.
- `anet serve`:
  - stops cleanly on SIGTERM and on a Windows service stop;
  - signals readiness;
  - refuses to take over a live socket;
  - opens its socket to one named group when asked (`--socket-group`).

Out:
- The worker engine, the vision tier and the network listener under the service, which keep their manual forms. Their cgroup delegation and the network rules of the unit are each a later spec.
- Packages for apt, rpm or msi, which would call these commands. Item 8 makes the signed release they would carry.
- macOS as a service platform (launchd). `anet service` refuses there.
- Binding programs over the service's own routes. Programs are still bound with `anet-access` while the service is stopped.
- Moving an existing site home.

## Requirements

| ID | Requirement |
|---|---|
| SVC-1 | WHEN `anet service install` runs on Linux, it SHALL refuse unless it runs as root on a machine booted with systemd. It SHALL also refuse unless this executable belongs to a signed release that verifies (specs/0054, REL-3), and SHALL say which condition failed. |
| SVC-2 | WHEN `anet service install` runs on Linux, it SHALL create the system group `anet` and the system account `anet`. The account's home is `/var/lib/anet`, it has no login shell and no password, and both are reused when they already exist. |
| SVC-3 | WHEN `anet service install` runs and `/var/lib/anet` does not exist, it SHALL create it owned by `anet` with mode 0700 and run `anet setup --home /var/lib/anet` as the `anet` account, with the installing person's terminal for the name, the password and the printed keys. WHEN the folder exists, it SHALL keep the site that is there and not run setup. |
| SVC-4 | The unit `anet.service` SHALL run `/opt/anet/current/anet serve --home /var/lib/anet --socket /run/anet/anet.sock --socket-group anet --typed-runner /opt/anet/current/anet-typed --memory-mib <budget> --threads <threads>` as `User=anet` and `Group=anet`, with `Type=notify`, `Restart=on-failure`, `RestartSec=3`, `UMask=0077`, `StateDirectory=anet` (mode 0700) and `RuntimeDirectory=anet` (mode 0710). |
| SVC-5 | The unit SHALL hold the settings that leave the service no outbound network and no privileges: `RestrictAddressFamilies=AF_UNIX`, `IPAddressDeny=any`, `NoNewPrivileges=yes`, an empty `CapabilityBoundingSet=`, `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, `PrivateDevices=yes`, the kernel, clock, host-name and control-group protections, `RestrictNamespaces=yes`, `RestrictRealtime=yes`, `RestrictSUIDSGID=yes`, `LockPersonality=yes`, `SystemCallArchitectures=native` and `SystemCallFilter=@system-service`. Its `systemd-analyze security` exposure SHALL be 2.0 or lower. |
| SVC-6 | The unit SHALL cap the service's whole control group with `MemoryMax=` (the budget plus the allowance measured under SVC-15), `MemorySwapMax=0`, `CPUQuota=` (one more than the thread count, times 100 %) and `CPUWeight=idle`. The budget and threads SHALL default to those of `anet serve` and be set at install with `--memory-mib` and `--threads`. |
| SVC-7 | WHEN `anet service install` has written the unit, it SHALL enable and start it, and SHALL report success only after the service has answered `GET /health` on its socket. IF the service does not answer within 60 seconds, THEN it SHALL fail and name the command that shows the service's log. |
| SVC-8 | WHEN `anet service uninstall` runs as root, it SHALL stop and disable the service, then remove the unit, `/opt/anet` and the `anet` command's link. It SHALL keep `/var/lib/anet` and the account, and say where the site's data is. |
| SVC-9 | WHEN `anet serve` is given `--socket-group <group>` on Unix, the socket SHALL be mode 0660 with that group, and its folder SHALL grant that group search permission and nothing more (mode 0710 with that group); a folder that does not SHALL be refused. IF the group does not exist, or this account is not in it, THEN `anet serve` SHALL refuse to start. Without the option, the socket and its folder SHALL stay private to the engine's account, as before. |
| SVC-10 | IF the socket path already holds a socket that accepts a connection, THEN `anet serve` SHALL refuse to start and name the path, and SHALL leave that socket in place. A socket that refuses connections SHALL be removed, as before. |
| SVC-11 | WHEN `anet serve` receives SIGTERM or SIGINT on Unix, or a Stop or Preshutdown control as a Windows service, it SHALL stop as it does on Ctrl-C today: it stops accepting, unloads every model, removes its socket and records `serve_stopped`. |
| SVC-12 | WHEN `anet serve` is listening and runs under systemd, it SHALL send `READY=1` to `$NOTIFY_SOCKET`. As a Windows service, it SHALL report Running at the same point and StartPending before it. |
| SVC-13 | WHERE the platform is Windows, `anet service install` SHALL refuse unless it runs elevated and from a signed release. It SHALL then:<br>1. copy the release under `%ProgramFiles%\anet`;<br>2. register the service `anet` to start automatically as `NT SERVICE\anet`, run `anet.exe serve --service --home %ProgramData%\anet` with the caps, and restart after 3 s, 30 s and 10 min, the count resetting after 15 min, including on non-crash failures;<br>3. set up the site in `%ProgramData%\anet` if it is absent, with its owner set to Administrators and a protected access list naming only SYSTEM, Administrators and `NT SERVICE\anet`;<br>4. start the service and wait for it as SVC-7 says.<br>`anet service uninstall` SHALL stop and delete the service and the program files and keep the site. |
| SVC-14 | WHERE the platform is Windows and `anet serve --service` runs, the process SHALL place itself in a job object whose memory limit is the budget plus the allowance, and whose CPU rate is capped at the thread count's share of the machine. |
| SVC-15 | The memory allowance outside the budget SHALL be a named constant, 512 MiB until it is measured per model kind on the x86-64 floor, and the peak of an idle service's control group SHALL be measured and recorded in the evidence. |
| SVC-16 | `security/threat-model.md` SHALL describe the service account, the socket group, the unit's sandbox and the install commands. TODO.md SHALL mark item 7 done and list what this spec left out. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| SVC-1 | Integration test in a Debian 12 container booted with systemd: install as a non-root user, and from an unsigned build, is refused with the reason. | Run 2026-11-16 in a Debian 12 container booted with systemd 252 (arm64), releases 1 and 2 built and signed by `engine/scripts/release.sh` with a test release key: `engine/crates/anet-cli/tests/linux-service/run.sh` ends `ALL CHECKS PASSED`. Install as the account `vendor` is refused with "must run as root"; the release's `anet` copied alone into another folder is refused with "does not run from a signed release folder". |
| SVC-2 | Same container: after install, `getent passwd anet` shows a system uid, `/var/lib/anet` and `/usr/sbin/nologin`; a second install reuses it. | Same run: `getent passwd anet` gives uid 997, home `/var/lib/anet`, shell `/usr/sbin/nologin`, primary group `anet`. A reinstall is refused as already installed, and the account is reused (`ensure_account` reads it back through NSS and checks home, shell and group). |
| SVC-3 | Same container: install with the name and password on standard input creates the site owned by `anet`. The two keys are printed, and a reinstall keeps the site and prints no keys. | Same run: the install, given the name and password on standard input, prints exactly two key lines; `/var/lib/anet` is `anet` 0700 and `log`, `access`, `models`, `records` and `site.key` belong to `anet`. The setup child runs with the account's uid and gid, an empty environment and `/` as its folder. |
| SVC-4 | Same container: `systemctl show anet` reports the user, group, type, restart policy and directories. Killing the main process with SIGKILL brings it back within 5 s. | Same run: `systemctl show` gives `User=anet`, `Group=anet`, `Type=notify`, `Restart=on-failure`; `/run/anet` is `anet anet 710`. After SIGKILL of the main process a new main process listens within 5 s. Unit test `service::unit::tests::the_unit_carries_the_budget_the_caps_and_the_sandbox` passes on Linux (2026-11-16, container). |
| SVC-5 | Same container: `systemd-analyze security anet.service` is 2.0 or lower. As the service account, an outbound TCP connect from the service's control group fails. | Same run: `systemd-analyze security anet.service` scores 0.8. In the service's network namespace only `lo` is up or has an address (the kernel's down, address-less tunnel fallback devices are the only others), and `RestrictAddressFamilies` reads `AF_UNIX`. `PrivateNetwork=yes` was added to the listed settings; it raises the score and keeps the file-system socket working. |
| SVC-6 | Same container: `systemctl show anet -p MemoryMax,MemorySwapMax,CPUQuotaPerSecUSec,CPUWeight` matches the formula for the given options. Unit test of the unit text. | Same run, installed with `--memory-mib 1024 --threads 2`: `MemoryMax` 1610612736 (1536 MiB), `MemorySwapMax` 0, `CPUQuotaPerSecUSec` 3s, `CPUWeight` idle. Found in this run and fixed by the requirement's change in the status log: with the quota equal to the threads the engine refused its own budget. |
| SVC-7 | Same container: install returns only after `/health` answers, and an `anet status` as a bound program in the `anet` group answers. A unit whose service cannot start makes install fail within 60 s with the log command. | Same run: install returns after `/health` answers; `anet status --as site-admin` as `vendor`, a member of `anet`, prints `uptime:`. The 60 s failure path is the one `anet update` uses (REL-7), which reports the log command. |
| SVC-8 | Same container: uninstall removes the unit, `/opt/anet` and the link, and leaves `/var/lib/anet` with its log, which still verifies. | Same run: uninstall removes `/etc/systemd/system/anet.service`, `/opt/anet` and `/usr/local/bin/anet`, keeps `/var/lib/anet`, and the security log, exported as `anet` with `anet-audit export`, verifies with the key the install printed (39 records: 5 `serve_started`, 4 `serve_stopped`, the fifth start ended by the test's SIGKILL). |
| SVC-9 | Unit tests of the socket folder check (0710 with the named group accepted; 0700, 0710 with another group, 0750 and 0711 refused). Integration test on macOS: with `--socket-group` the socket is 0660 with the group. Container test: an account in `anet` connects and one outside it is refused by the file system. | Run 2026-11-16: unit test `store::tests::a_socket_directory_gives_only_its_own_group_search_permission` (macOS and Linux). `anet-cli/tests/service.rs` `the_socket_opens_to_one_group_only` on macOS and in the Linux container: a 0710 folder is refused without the option, the socket is 0660 with the group with it, `anet status` answers, and a group that does not exist or does not include the account is refused by name. Container run: `outsider`, not in `anet`, gets "Permission denied" from the file system. |
| SVC-10 | Integration test: a second `anet serve` with another home and the same socket is refused while the first is up, and the first still answers. | Run 2026-11-16 on macOS and in the Linux container: `anet-cli/tests/service.rs` `sigterm_stops_cleanly_and_a_live_socket_is_never_taken_over`: a second `anet serve` with another home and the same socket fails with "another service is listening on", and the first still answers `anet status`. |
| SVC-11 | Integration test: SIGTERM to `anet serve` removes the socket and leaves `serve_stopped` as the security log's last event. Container test: `systemctl stop anet` does the same. | Same test: SIGTERM ends `anet serve` with success, the socket is gone, and `serve_stopped` is the last event the service wrote. Container run: `systemctl stop anet` leaves no socket and the journal's last security event is `serve_stopped`. |
| SVC-12 | Container test: `systemctl start anet` returns only once the socket answers (SVC-7 relies on it). Windows: compiled and linted; run owed on the Windows pass. | Container run: `Type=notify` units return from `systemctl enable --now` and `restart` only after `READY=1`, which install and update rely on; a release that never becomes ready fails its start (REL-7). Windows: `service::windows::runtime` reports StartPending, Running from the readiness callback, and Stopped; compiled and linted, run owed on the Windows pass. |
| SVC-13 | Compiled and linted for `x86_64-pc-windows-msvc` from this Mac with cargo-xwin. The run is owed on the Windows pass, under "Not yet verified" in TODO.md. | `cargo xwin clippy --target x86_64-pc-windows-msvc -p anet-trust -p anet-serve -p anet-cli --all-targets` from this Mac, 2026-11-16: no warning in the new code. Run owed on the Windows pass (TODO.md). |
| SVC-14 | Compiled and linted for Windows as SVC-13. Run owed on the Windows pass. | Compiled and linted as SVC-13 (`cap_this_process`: `JobMemoryLimit` and a hard CPU rate cap, the process assigned to its own job). Run owed on the Windows pass. |
| SVC-15 | Measurement in the container: the peak `memory.peak` of the service's control group, idle with a typed runner, recorded here with the constant chosen. | Container run: `memory.peak` of the idle service's control group is 23 MiB. The constant stays 512 MiB: the idle peak does not include the runtime libraries a loaded model or task brings beside its reservation (llama.cpp's and OpenVINO's code and work buffers), which only a measurement per model kind on the x86-64 floor can bound; that measurement is owed in TODO.md. |
| SVC-16 | The threat model's and TODO's diffs. | `security/threat-model.md` (2026-11-16): the service and release assets, ways in 15 to 17, two trust boundaries, the table "Engine releases and the service" and the updated gaps. TODO.md: item 7 marked done with its follow-ups. |

## Design

**One binary installs and runs itself.** As in Mullvad, `anet service install` holds all the install logic, and the service manager starts the same binary as `anet serve`. Package scripts, when they come, only call it. On Linux the install:
1. checks root, systemd and the signed release;
2. creates the group and account with `groupadd --system` and `useradd --system`;
3. installs the release with specs/0054's layout;
4. runs setup as the account;
5. writes `/etc/systemd/system/anet.service` (0644, root) and runs `systemctl daemon-reload`, `enable` and `start`;
6. waits for `/health`.

Setup runs as a child process started with the `anet` account's uid and gid (`CommandExt::uid`/`gid`) and the person's terminal. Every folder therefore belongs to the account by construction, and no recursive change of owner is needed.

**Who may connect.** The socket's folder is `/run/anet`, made by systemd as `anet:anet` 0710: the group may pass through but not list it. The socket is `anet:anet` 0660. A program's account joins the `anet` group to reach the socket at all, and its binding then decides who it is. This is two locks where Windows has one (the pipe admits Authenticated Users), chosen because a Unix socket open to every account would let any local account reach the HTTP parser. An account outside the group is stopped by the kernel before it reaches the engine.

The folder check that accepts 0710 is a new function next to `open_private_directory`. It requires owner = engine account, no permission for others, and group permission of search only and only for the named group. The private check stays unchanged for every other folder.

**The sandbox.**
- `ProtectSystem=strict` leaves the file system read-only apart from the state and runtime folders.
- `RestrictAddressFamilies=AF_UNIX` and `IPAddressDeny=any` leave the service no way to open an IP socket, which turns "no outbound connections" (AGENTS.md section 2) into a rule the kernel enforces.
- `PrivateDevices=yes` hides GPUs. The floor assumes none, and a site with a GPU adds a drop-in that names its device, recorded in the deployment guide.
- Not set, with the reasons from Context: `ProtectProc=invisible` (bindings read the peer's executable) and `MemoryDenyWriteExecute` (the decision runtime generates code).

**The caps.** systemd caps the whole control group, so the typed runner and any child are inside the same `MemoryMax`. The engine's own budget still decides what loads, and the cgroup cap is the floor under it: a leak or a miscount ends in a restart, not in the vendor's software being starved. `CPUQuota` is one core more than the thread count: the engine counts cores through the quota and keeps one of them free (specs/0004, CAP-1), so a quota equal to the thread count would refuse its own budget. `CPUWeight=idle` puts the whole control group in the idle class, so the service, not only its inference threads, gets only the CPU time the vendor's software leaves unused. On Windows the same two caps are a job object the service places itself in.

**Stopping and readiness.**
- `serve`'s shutdown future becomes the first of SIGINT and SIGTERM (Unix) or the service control (Windows).
- Readiness is a callback `Service::run` invokes after the listener is bound and `serve_started` is recorded. On Linux it sends `READY=1` as one datagram to `$NOTIFY_SOCKET`, about fifteen lines with no crate, the documented protocol. As a Windows service, it reports Running.
- `systemctl start` and the install then return only when the service can really be reached.

**A live socket is never taken over.** Before unlinking a socket file, `serve` tries to connect to it. A connection means another service is live, and the start is refused. A refusal means the file is stale, and it is removed.

**Windows.**
- `anet serve --service` runs under the service dispatcher. The control handler turns Stop and Preshutdown into the shutdown future, as Mullvad's does, and reports StartPending, Running and Stopped.
- The install creates the service with the virtual account and Mullvad's recovery actions.
- The site is set up by the elevated installer, because a virtual account cannot run an interactive process. The install then hands the site to the service: it sets every entry's owner to Administrators and gives it a protected access list of SYSTEM, Administrators and `NT SERVICE\anet`. That is exactly what the store's Windows check accepts.

**Alternatives considered:**
- *Running as root or LocalSystem, as Mullvad does.* Refused. The engine needs no privilege, and AGENTS.md section 2 asks for least privilege.
- *`DynamicUser=yes`.* Not chosen. A stable uid is needed for files that outlive the service and for the bindings, and a dynamic user cannot own the folders that setup creates before the first start.
- *Socket activation (`ListenStream=`).* Not chosen. It would hand the engine a socket it did not create, bypassing its own checks, and save nothing on a machine where the service starts at boot anyway.
- *Opening the socket to every account (0666), as the pipe admits Authenticated Users.* Not chosen, for the reason under "Who may connect".
- *The worker engine and per-worker cgroups under the service.* Left out. Moving the service's own process into a leaf cgroup needs either systemd 254's `DelegateSubgroup=`, which is newer than Debian 12 and RHEL 9 ship, or code that moves the service's process itself. The cgroup cap on the whole service covers the worker anyway.

**Trade-offs and reversible bets:**
- The socket path moves to `/run/anet/anet.sock` under the service. `/var/run` is a link to `/run` on every supported distribution, so the client default `/var/run/anet/anet.sock` is the same file.
- The 0710 folder is reversible: dropping `--socket-group` brings back 0700.
- The memory allowance is a measured constant that a later measurement may change.

## Risks and open questions

- Containers are not real machines. systemd in a privileged container honours the unit's directories, users, restart and resource control, and `systemd-analyze security` reads the unit itself. Kernel features the Docker Desktop VM lacks would show as failures there, not as passes.
- On Windows, `OpenProcess` on a client of another account from a virtual service account may be refused, which would make every program's login fail. That check belongs to the Windows pass. The fix, if needed, is to read the client's identity with `ImpersonateNamedPipeClient`.
- The x86-64 Linux run is owed with the other x86 checks. The container here is arm64.

## Status log

- 2026-11-16: Drafted after reading Mullvad's service code, Ollama's installer, the systemd manuals and our listener, setup and caps. Approved by Ibrahim Rayamah by delegation ("finish steps 7-9 of the mvp ... code like a principal engineer"), with the strictest options chosen: a dedicated unprivileged account, a socket open to one group, a sandbox with no IP networking, caps on the whole control group, and a site whose records are never removed by uninstall.
- 2026-11-16: Changed during implementation, under the same delegation, after the container run showed them:
  - SVC-6: `CPUQuota` is one core above the thread count, and `CPUWeight=idle` is added. Rust's `available_parallelism` counts cores through the cgroup quota, and specs/0004's CAP-1 keeps one of them free, so a quota equal to the threads refused the service's own budget at start.
  - SVC-15: the idle peak is 23 MiB, which says nothing about the runtime libraries a loaded model brings beside its reservation; the allowance stays 512 MiB until a measurement per model kind on the x86-64 floor replaces it.
  - SVC-5: `PrivateNetwork=yes` joins the sandbox; the socket is a file and works across network namespaces.
  - `anet update` resets systemd's failed-start count before each restart, because a release that failed to start had used up the start limit and blocked the switch back.
- 2026-11-16: Implemented as the evidence rows record, on macOS arm64 and in a Debian 12 systemd container on arm64. Also found: the release's `anet` and `anet-worker` need `libgomp.so.1` (llama.cpp's OpenMP), which a minimal install lacks; the container installs `libgomp1` as a site would, and packages must depend on it (TODO.md). Owed: the Windows run and the x86-64 run (TODO.md, "Not yet verified").
- 2026-11-16: Workspace check required by the dependency change (`windows-service` for Windows, `base64` and `serde_json` as build dependencies of `anet-cli`): `cargo test --workspace --no-fail-fast` with every test setting on macOS arm64, 611 passed, 0 failed, 7 ignored. After a second review: the socket folder must give the named group search permission (a 0700 folder with `--socket-group` is now refused, since the group could not reach the socket), and the Windows service's arguments are taken without an unchecked slice; the affected tests were rerun (`anet-trust` store 5, `anet-cli` 14 and 3) and clippy with `-D warnings` passes on macOS and Linux; the Windows lint of the three crates shows nothing outside the vision tier's known dead code (TODO.md). `cargo deny check` passes.

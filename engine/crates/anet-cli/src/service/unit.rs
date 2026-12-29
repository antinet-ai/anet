//! The systemd unit of the engine (specs/0053, SVC-4 to SVC-6): the
//! command line, the sandbox and the caps, written from the install's
//! budget so the unit and the engine's own accounting always agree.

use super::{ACCOUNT, MEMORY_ALLOWANCE_MIB};

pub const UNIT_NAME: &str = "anet.service";
pub const PREFIX: &str = "/opt/anet";
pub const SITE_HOME: &str = "/var/lib/anet";
pub const SOCKET: &str = "/run/anet/anet.sock";

/// The unit for a budget of `memory_mib` and `threads` (SVC-4 to SVC-6).
pub fn unit_text(memory_mib: u64, threads: u32) -> String {
    let memory_max_mib = memory_mib.saturating_add(MEMORY_ALLOWANCE_MIB);
    // The engine keeps one of the cores it can see free (specs/0194, OCS-1),
    // and it counts cores through the quota, so the quota is one core above
    // its threads; CPUWeight=idle then gives the whole service only the CPU
    // time other software leaves unused. That weight counts only against the
    // groups beside the service's, so the service stands beside the slices:
    // inside system.slice it took half a core from logged-in people's
    // programs (specs/0194, OCS-10).
    let cpu_quota_percent = (u64::from(threads) + 1) * 100;
    format!(
        "# Written by `anet service install` (specs/0053); `anet service install`
# rewrites it and `anet service uninstall` removes it.
[Unit]
Description=Antinet engine
After=local-fs.target

[Service]
Type=notify
User={ACCOUNT}
Group={ACCOUNT}
ExecStart={PREFIX}/current/anet serve --home {SITE_HOME} --socket {SOCKET} --socket-group {ACCOUNT} --typed-runner {PREFIX}/current/anet-typed --memory-mib {memory_mib} --threads {threads}
Restart=on-failure
RestartSec=3
TimeoutStopSec=60
UMask=0077
StateDirectory=anet
StateDirectoryMode=0700
RuntimeDirectory=anet
RuntimeDirectoryMode=0710

# The caps cover the whole control group, child processes included.
Slice=-.slice
MemoryMax={memory_max_mib}M
MemorySwapMax=0
CPUQuota={cpu_quota_percent}%
CPUWeight=idle

# No network: the socket is a file, and no IP socket can be opened.
PrivateNetwork=yes
RestrictAddressFamilies=AF_UNIX
IPAddressDeny=any

# No privilege of any kind.
NoNewPrivileges=yes
CapabilityBoundingSet=
AmbientCapabilities=
RestrictSUIDSGID=yes
LockPersonality=yes
RestrictRealtime=yes
RestrictNamespaces=yes
SystemCallArchitectures=native
# @sandbox lets the process that reads a connected database give up its own rights.
SystemCallFilter=@system-service @sandbox
SystemCallErrorNumber=EPERM
RemoveIPC=yes

# A read-only system, no homes, no devices beyond the basic ones.
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
# Not set, on purpose: ProtectProc=invisible and PrivateUsers=yes would hide
# a client's process and account, which bindings read; MemoryDenyWriteExecute
# would stop the decision runtime's generated code.

[Install]
WantedBy=multi-user.target
"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_unit_carries_the_budget_the_caps_and_the_sandbox() {
        let unit = unit_text(2048, 3);
        assert!(unit.contains(
            "ExecStart=/opt/anet/current/anet serve --home /var/lib/anet --socket /run/anet/anet.sock --socket-group anet --typed-runner /opt/anet/current/anet-typed --memory-mib 2048 --threads 3\n"
        ));
        assert!(unit.contains(&format!("MemoryMax={}M\n", 2048 + MEMORY_ALLOWANCE_MIB)));
        assert!(unit.contains("CPUQuota=400%\nCPUWeight=idle\n"));
        assert!(unit.contains("Slice=-.slice\n"));
        assert!(unit.contains("MemorySwapMax=0\n"));
        assert!(unit.contains("User=anet\nGroup=anet\n"));
        for setting in [
            "Type=notify",
            "RestrictAddressFamilies=AF_UNIX",
            "IPAddressDeny=any",
            "NoNewPrivileges=yes",
            "CapabilityBoundingSet=\n",
            "ProtectSystem=strict",
            "RuntimeDirectoryMode=0710",
            "StateDirectoryMode=0700",
        ] {
            assert!(unit.contains(setting), "{setting} is missing");
        }
        for refused in [
            "\nProtectProc=",
            "\nPrivateUsers=",
            "\nMemoryDenyWriteExecute=",
        ] {
            assert!(!unit.contains(refused), "{refused} is set");
        }
    }
}

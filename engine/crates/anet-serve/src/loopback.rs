//! The personal site's loopback listener (specs/0147, TWI-2, TWI-7): the
//! address desktop apps expect a local model service on. Each connection
//! is the account the kernel says opened it, found from the kernel's own
//! table of connections, so it is answered as that account's binding allows
//! and no token is needed; another account's connection has no binding and
//! is refused. A request naming another host or sent from a web page is
//! refused before any route reads it.

use crate::listener::{Accepting, TrackedStream, accept_without_delay};
use crate::peer::{ConnectionInfo, Entry};
use anet_trust::{PeerAccount, PeerIdentity};
use axum::extract::connect_info::Connected;
use axum::serve::{IncomingStream, Listener};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};

/// Where the listener is: loopback only, at the port the apps expect.
pub const LOOPBACK_ADDRESS: SocketAddrV4 = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 11434);
/// Where this listener's connection ids start (see `Accepting::new`).
pub const FIRST_CONNECTION_ID: u64 = 1 << 62;

/// The address for local apps and whether this service holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppsAddress {
    pub address: SocketAddrV4,
    pub is_open: bool,
}

pub struct LoopbackListener {
    inner: tokio::net::TcpListener,
    local: SocketAddr,
    accepting: Accepting,
}

impl LoopbackListener {
    pub async fn bind(address: SocketAddrV4, accepting: Accepting) -> std::io::Result<Self> {
        if !address.ip().is_loopback() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the local API listens on loopback only",
            ));
        }
        let inner = tokio::net::TcpListener::bind(address).await?;
        let local = inner.local_addr()?;
        Ok(Self {
            inner,
            local,
            accepting,
        })
    }

    pub fn address(&self) -> SocketAddr {
        self.local
    }
}

impl Listener for LoopbackListener {
    type Io = TrackedStream<tokio::net::TcpStream>;
    type Addr = ConnectionInfo;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match accept_without_delay(&self.inner).await {
                Ok((stream, remote)) => match connection_owner(remote, self.local) {
                    Ok(account) => {
                        let peer = PeerIdentity {
                            account,
                            pid: None,
                            network_address: None,
                        };
                        return self.accepting.track(stream, peer, Entry::LocalPort);
                    }
                    Err(error) => {
                        self.accepting.refuse(&error);
                        drop(stream);
                    }
                },
                Err(error) => crate::listener::accept_backoff(error).await,
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Err(std::io::Error::other(
            "a loopback listener's address is read with address()",
        ))
    }
}

impl Connected<IncomingStream<'_, LoopbackListener>> for ConnectionInfo {
    fn connect_info(stream: IncomingStream<'_, LoopbackListener>) -> Self {
        stream.remote_addr().clone()
    }
}

/// The account of the process at the client end of the loopback connection
/// from `remote` to `local`.
pub(crate) fn connection_owner(
    remote: SocketAddr,
    local: SocketAddr,
) -> std::io::Result<PeerAccount> {
    let (SocketAddr::V4(remote), SocketAddr::V4(local)) = (remote, local) else {
        return Err(std::io::Error::other(
            "the loopback listener takes IPv4 only",
        ));
    };
    platform::connection_owner(remote, local)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod platform {
    use anet_trust::PeerAccount;
    use std::net::SocketAddrV4;

    pub(super) fn connection_owner(
        remote: SocketAddrV4,
        local: SocketAddrV4,
    ) -> std::io::Result<PeerAccount> {
        let owner = match owner_in_table(&std::fs::read_to_string("/proc/net/tcp")?, remote, local)
        {
            Some(uid) => Some(uid),
            None => owner_in_table(&table_of_ipv6_sockets()?, remote, local),
        };
        owner.map(|uid| PeerAccount::Unix { uid }).ok_or_else(|| {
            std::io::Error::other(format!(
                "no connection from {remote} is in the kernel's table"
            ))
        })
    }

    /// A program that opened a socket for both versions of IP is listed
    /// here, with the address it connects to written as `::ffff:127.0.0.1`.
    fn table_of_ipv6_sockets() -> std::io::Result<String> {
        match std::fs::read_to_string("/proc/net/tcp6") {
            // The kernel runs without IPv6.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
            table => table,
        }
    }

    pub(super) fn as_ipv4(address: SocketAddrV4) -> String {
        format!(
            "{:08X}:{:04X}",
            u32::from_ne_bytes(address.ip().octets()),
            address.port()
        )
    }

    pub(super) fn as_ipv6(address: SocketAddrV4) -> String {
        let marker = u32::from_ne_bytes([0, 0, 0xff, 0xff]);
        format!("{:016X}{marker:08X}{}", 0, as_ipv4(address))
    }

    /// The kernel prints each address as words of 32 bits in the machine's
    /// byte order and each port in hex; the client's row has the client's
    /// address as its own and the listener's as its remote.
    pub(super) fn owner_in_table(
        table: &str,
        remote: SocketAddrV4,
        local: SocketAddrV4,
    ) -> Option<u32> {
        let ends = [as_ipv4, as_ipv6].map(|encode| [encode(remote), encode(local)]);
        table.lines().skip(1).find_map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let row = [*fields.get(1)?, *fields.get(2)?];
            ends.iter()
                .any(|ends| row == [ends[0].as_str(), ends[1].as_str()])
                .then(|| fields.get(7)?.parse().ok())
                .flatten()
        })
    }
}

#[cfg(windows)]
mod platform {
    use anet_trust::PeerAccount;
    use std::net::SocketAddrV4;
    use windows_sys::Win32::NetworkManagement::IpHelper::{
        GetExtendedTcpTable, MIB_TCPROW_OWNER_PID, MIB_TCPTABLE_OWNER_PID,
        TCP_TABLE_OWNER_PID_CONNECTIONS,
    };
    use windows_sys::Win32::Networking::WinSock::AF_INET;

    pub(super) fn connection_owner(
        remote: SocketAddrV4,
        local: SocketAddrV4,
    ) -> std::io::Result<PeerAccount> {
        let mut size = 0u32;
        // The first call only measures the table; it grows between calls,
        // so the measurement is retried until the table fits.
        let mut buffer: Vec<u64> = Vec::new();
        loop {
            let result = unsafe {
                GetExtendedTcpTable(
                    buffer.as_mut_ptr().cast(),
                    &mut size,
                    0,
                    u32::from(AF_INET),
                    TCP_TABLE_OWNER_PID_CONNECTIONS,
                    0,
                )
            };
            const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
            match result {
                0 => break,
                ERROR_INSUFFICIENT_BUFFER => {
                    buffer = vec![0u64; (size as usize).div_ceil(8)];
                }
                code => return Err(std::io::Error::from_raw_os_error(code as i32)),
            }
        }
        let table = unsafe { &*buffer.as_ptr().cast::<MIB_TCPTABLE_OWNER_PID>() };
        let rows: &[MIB_TCPROW_OWNER_PID] = unsafe {
            std::slice::from_raw_parts(table.table.as_ptr(), table.dwNumEntries as usize)
        };
        let address = |value: u32| std::net::Ipv4Addr::from(value.to_ne_bytes());
        let port = |value: u32| u16::from_be(value as u16);
        let row = rows
            .iter()
            .find(|row| {
                address(row.dwLocalAddr) == *remote.ip()
                    && port(row.dwLocalPort) == remote.port()
                    && address(row.dwRemoteAddr) == *local.ip()
                    && port(row.dwRemotePort) == local.port()
            })
            .ok_or_else(|| {
                std::io::Error::other(format!(
                    "no connection from {remote} is in the kernel's table"
                ))
            })?;
        Ok(PeerAccount::Windows {
            sid: anet_trust::windows_security::process_account_sid(row.dwOwningPid)?,
        })
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use crate::macos_tcp_table::{owner_in_table, read_table};
    use anet_trust::PeerAccount;
    use std::net::SocketAddrV4;

    pub(super) fn connection_owner(
        remote: SocketAddrV4,
        local: SocketAddrV4,
    ) -> std::io::Result<PeerAccount> {
        owner_in_table(&read_table()?, remote, local)
            .map(|uid| PeerAccount::Unix { uid })
            .map_err(std::io::Error::other)
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
mod platform {
    use anet_trust::PeerAccount;
    use std::net::SocketAddrV4;

    pub(super) fn connection_owner(
        _remote: SocketAddrV4,
        _local: SocketAddrV4,
    ) -> std::io::Result<PeerAccount> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "the loopback listener names a connection's account on Linux, macOS and Windows only",
        ))
    }
}

/// Whether the loopback listener can name its callers' accounts here.
pub const SUPPORTED: bool = cfg!(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
));

/// Whether a request on the loopback listener is one a local program sent:
/// it names a loopback host, and comes from no web page other than a local
/// one or a desktop app's own (TWI-7).
pub fn request_is_local(host: Option<&str>, origin: Option<&str>) -> bool {
    let host_is_local = host.is_some_and(|host| is_loopback_name(strip_port(host)));
    let origin_is_local = match origin {
        None => true,
        Some(origin) => {
            const APP_SCHEMES: [&str; 5] = [
                "app://",
                "file://",
                "tauri://",
                "vscode-webview://",
                "vscode-file://",
            ];
            if APP_SCHEMES.iter().any(|scheme| origin.starts_with(scheme)) {
                true
            } else {
                let rest = origin
                    .strip_prefix("http://")
                    .or_else(|| origin.strip_prefix("https://"));
                rest.is_some_and(|rest| !rest.contains('/') && is_loopback_name(strip_port(rest)))
            }
        }
    };
    host_is_local && origin_is_local
}

fn strip_port(host: &str) -> &str {
    if let Some(rest) = host.strip_prefix('[') {
        return rest.split_once(']').map_or(host, |(inside, _)| inside);
    }
    host.rsplit_once(':').map_or(host, |(name, _)| name)
}

fn is_loopback_name(name: &str) -> bool {
    matches!(name, "localhost" | "127.0.0.1" | "::1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_local_hosts_and_origins_pass() {
        assert!(request_is_local(Some("127.0.0.1:11434"), None));
        assert!(request_is_local(
            Some("localhost"),
            Some("http://localhost:3000")
        ));
        assert!(request_is_local(
            Some("[::1]:11434"),
            Some("tauri://localhost")
        ));
        assert!(!request_is_local(Some("evil.example:11434"), None));
        assert!(!request_is_local(None, None));
        assert!(!request_is_local(
            Some("127.0.0.1:11434"),
            Some("https://evil.example")
        ));
        assert!(!request_is_local(
            Some("127.0.0.1:11434"),
            Some("http://localhost.evil.example")
        ));
        assert!(!request_is_local(Some("127.0.0.1:11434"), Some("null")));
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn the_clients_row_names_its_owner() {
        let remote: SocketAddrV4 = "127.0.0.1:51000".parse().unwrap();
        let local: SocketAddrV4 = "127.0.0.1:11434".parse().unwrap();
        for encode in [platform::as_ipv4, platform::as_ipv6] {
            let table = format!(
                "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n   0: {} {} 01 00000000:00000000 00:00000000 00000000  1001        0 1 1\n   1: {} {} 01 00000000:00000000 00:00000000 00000000   999        0 2 1\n",
                encode(local),
                encode(remote),
                encode(remote),
                encode(local),
            );
            assert_eq!(platform::owner_in_table(&table, remote, local), Some(999));
        }
        #[cfg(target_endian = "little")]
        assert_eq!(
            platform::as_ipv6(local),
            "0000000000000000FFFF00000100007F:2CAA"
        );
    }
}

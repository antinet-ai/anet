//! What the operating system says about a connecting process (specs/0015,
//! SRV-2), and the hash of its executable when a binding pins one (SRV-5).

use crate::errors::ServeError;
use anet_trust::{PeerIdentity, Sha256Digest};
use std::fs::File;
use std::path::PathBuf;

/// One accepted connection: its number in this process and its peer.
#[derive(Clone, Debug)]
pub struct ConnectionInfo {
    pub id: u64,
    pub peer: PeerIdentity,
    pub entry: Entry,
}

/// The listener a connection came in on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    /// The site's own socket or named pipe.
    OwnSocket,
    /// The personal site's port for local apps (specs/0147, TWI-7), whose
    /// requests must name a local host and page.
    LocalPort,
    /// The port a personal site's owner opened for editors (specs/0172,
    /// FIM-36).
    EditorPort,
    Network,
}

impl ConnectionInfo {
    pub fn is_over_own_socket(&self) -> bool {
        self.entry == Entry::OwnSocket
    }

    /// Whether the connection answers under a session that others of its
    /// account share, since such clients open a connection for each request
    /// (specs/0172, FIM-42, FIM-43).
    pub fn shares_session(&self) -> bool {
        matches!(self.entry, Entry::LocalPort | Entry::EditorPort)
    }
}

#[cfg(unix)]
pub fn unix_peer(stream: &tokio::net::UnixStream) -> std::io::Result<PeerIdentity> {
    let credentials = stream.peer_cred()?;
    Ok(PeerIdentity {
        account: anet_trust::PeerAccount::Unix {
            uid: credentials.uid(),
        },
        pid: credentials.pid().map(|pid| pid as u32),
        network_address: None,
    })
}

/// The SHA-256 of the connecting process's executable, read through the
/// kernel's own record of it, never through a path the peer supplied.
pub fn executable_sha256(pid: u32) -> Result<Sha256Digest, ServeError> {
    let path = executable_path(pid)?;
    let mut file = File::open(&path).map_err(ServeError::io("open", &path))?;
    let (digest, _) =
        Sha256Digest::of_reader(&mut file, u64::MAX).map_err(ServeError::io("hash", &path))?;
    Ok(digest)
}

#[cfg(target_os = "linux")]
fn executable_path(pid: u32) -> Result<PathBuf, ServeError> {
    let link = PathBuf::from(format!("/proc/{pid}/exe"));
    std::fs::read_link(&link).map_err(ServeError::io("read", link))
}

#[cfg(target_os = "macos")]
fn executable_path(pid: u32) -> Result<PathBuf, ServeError> {
    const PROC_PIDPATHINFO_MAXSIZE: usize = 4096;
    let mut buffer = vec![0u8; PROC_PIDPATHINFO_MAXSIZE];
    let length = unsafe {
        libc::proc_pidpath(
            pid as libc::c_int,
            buffer.as_mut_ptr().cast(),
            buffer.len() as u32,
        )
    };
    if length <= 0 {
        return Err(ServeError::io(
            "resolve the executable of",
            format!("pid {pid}"),
        )(std::io::Error::last_os_error()));
    }
    buffer.truncate(length as usize);
    Ok(PathBuf::from(String::from_utf8_lossy(&buffer).into_owned()))
}

#[cfg(windows)]
fn executable_path(pid: u32) -> Result<PathBuf, ServeError> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
    };
    let os_error =
        |source| ServeError::io("resolve the executable of", format!("pid {pid}"))(source);
    let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if process.is_null() {
        return Err(os_error(std::io::Error::last_os_error()));
    }
    let process = unsafe { OwnedHandle::from_raw_handle(process) };
    let mut buffer = vec![0u16; 32_768];
    let mut length = buffer.len() as u32;
    if unsafe {
        QueryFullProcessImageNameW(
            std::os::windows::io::AsRawHandle::as_raw_handle(&process),
            0,
            buffer.as_mut_ptr(),
            &mut length,
        )
    } == 0
    {
        return Err(os_error(std::io::Error::last_os_error()));
    }
    buffer.truncate(length as usize);
    Ok(PathBuf::from(String::from_utf16_lossy(&buffer)))
}

#[cfg(test)]
mod entry_tests {
    use super::*;

    #[test]
    fn only_the_own_socket_is_the_sites_own_and_only_the_two_ports_share() {
        for (entry, own, shares) in [
            (Entry::OwnSocket, true, false),
            (Entry::LocalPort, false, true),
            (Entry::EditorPort, false, true),
            (Entry::Network, false, false),
        ] {
            let connection = ConnectionInfo {
                id: 1,
                peer: PeerIdentity {
                    account: anet_test_support::current_peer_account(),
                    pid: None,
                    network_address: None,
                },
                entry,
            };
            assert_eq!(connection.is_over_own_socket(), own, "{entry:?}");
            assert_eq!(connection.shares_session(), shares, "{entry:?}");
        }
    }
}

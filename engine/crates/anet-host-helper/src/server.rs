//! The helper's socket (specs/0039, HHL-1): one change per connection, from
//! the engine's account only, answered and written to the journal.

use crate::HelperError;
use crate::apply::{Programs, apply};
use crate::change::{HostAnswer, HostChange, MAX_REQUEST_BYTES};
use crate::config::HelperConfig;
use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::time::Duration;

const READ_DEADLINE: Duration = Duration::from_secs(5);

/// The uid and gid of `user`, from the system's account database.
pub fn account(user: &str) -> Result<(u32, u32), HelperError> {
    let name = std::ffi::CString::new(user)
        .map_err(|_| HelperError::Config(format!("{user:?} is not an account name")))?;
    let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
    let mut buffer = vec![0 as libc::c_char; 4096];
    let mut found: *mut libc::passwd = std::ptr::null_mut();
    // SAFETY: every pointer is to a live local of the size given; the result
    // points into `entry` and `buffer`, which outlive its use here.
    let status = unsafe {
        libc::getpwnam_r(
            name.as_ptr(),
            &mut entry,
            buffer.as_mut_ptr(),
            buffer.len(),
            &mut found,
        )
    };
    if status != 0 || found.is_null() {
        return Err(HelperError::Config(format!(
            "the account {user:?} does not exist"
        )));
    }
    Ok((entry.pw_uid, entry.pw_gid))
}

/// The uid of the process at the other end of `stream`.
pub fn peer_uid(stream: &UnixStream) -> Result<u32, HelperError> {
    use std::os::fd::AsRawFd;
    let refused =
        |error: std::io::Error| HelperError::Connection(format!("the peer is unknown: {error}"));
    #[cfg(target_os = "linux")]
    {
        let mut credentials: libc::ucred = unsafe { std::mem::zeroed() };
        let mut length = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        // SAFETY: `credentials` and `length` are live locals of the sizes given.
        let status = unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&mut credentials as *mut libc::ucred).cast(),
                &mut length,
            )
        };
        if status != 0 {
            return Err(refused(std::io::Error::last_os_error()));
        }
        Ok(credentials.uid)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut uid: libc::uid_t = 0;
        let mut gid: libc::gid_t = 0;
        // SAFETY: `uid` and `gid` are live locals.
        if unsafe { libc::getpeereid(stream.as_raw_fd(), &mut uid, &mut gid) } != 0 {
            return Err(refused(std::io::Error::last_os_error()));
        }
        Ok(uid)
    }
}

/// Binds the socket, readable and writable by root and the engine's group.
pub fn bind(socket: &Path, engine_gid: u32) -> Result<UnixListener, HelperError> {
    let io =
        |error: std::io::Error| HelperError::Connection(format!("{}: {error}", socket.display()));
    if std::fs::symlink_metadata(socket).is_ok() {
        std::fs::remove_file(socket).map_err(io)?;
    }
    let listener = UnixListener::bind(socket).map_err(io)?;
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o660)).map_err(io)?;
    let path = std::ffi::CString::new(socket.as_os_str().as_encoded_bytes())
        .map_err(|_| HelperError::Connection("the socket path holds a NUL".to_string()))?;
    // SAFETY: `path` is a live NUL-terminated string; -1 keeps the owner.
    if unsafe { libc::chown(path.as_ptr(), u32::MAX, engine_gid) } != 0 {
        return Err(io(std::io::Error::last_os_error()));
    }
    Ok(listener)
}

/// Serves connections until the listener fails.
pub fn serve(
    listener: &UnixListener,
    engine_uid: u32,
    config: &HelperConfig,
    programs: &Programs,
) -> Result<(), HelperError> {
    for stream in listener.incoming() {
        let stream = stream.map_err(|error| HelperError::Connection(error.to_string()))?;
        handle(stream, engine_uid, config, programs);
    }
    Ok(())
}

/// Answers one connection. A peer of another account is closed unread.
pub fn handle(mut stream: UnixStream, engine_uid: u32, config: &HelperConfig, programs: &Programs) {
    match peer_uid(&stream) {
        Ok(uid) if uid == engine_uid => {}
        Ok(uid) => {
            eprintln!(
                "anet-host-helper: closed a connection from uid {uid}, which is not the engine's"
            );
            return;
        }
        Err(error) => {
            eprintln!("anet-host-helper: {error}");
            return;
        }
    }
    let outcome = read_change(&mut stream).and_then(|change| {
        eprintln!(
            "anet-host-helper: {} requested: {}",
            change.name(),
            serde_json::to_string(&change).unwrap_or_default()
        );
        apply(&change, config, programs).map(|()| change)
    });
    let answer = match &outcome {
        Ok(change) => {
            eprintln!("anet-host-helper: {} done", change.name());
            HostAnswer {
                ok: true,
                error: None,
            }
        }
        Err(error) => {
            eprintln!("anet-host-helper: refused or failed: {error}");
            HostAnswer {
                ok: false,
                error: Some(error.to_string()),
            }
        }
    };
    match serde_json::to_vec(&answer) {
        Ok(bytes) => {
            if let Err(error) = stream.write_all(&bytes) {
                eprintln!("anet-host-helper: the answer could not be sent: {error}");
            }
        }
        Err(error) => eprintln!("anet-host-helper: the answer could not be written: {error}"),
    }
}

fn read_change(stream: &mut UnixStream) -> Result<HostChange, HelperError> {
    stream
        .set_read_timeout(Some(READ_DEADLINE))
        .map_err(|error| HelperError::Connection(error.to_string()))?;
    let mut bytes = Vec::new();
    (&mut *stream)
        .take(MAX_REQUEST_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| HelperError::Connection(error.to_string()))?;
    HostChange::parse(&bytes)
}

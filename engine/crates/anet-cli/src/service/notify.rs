//! Readiness for systemd (specs/0053, SVC-12): one `READY=1` datagram to
//! `$NOTIFY_SOCKET`, the documented protocol of `sd_notify(3)`. Outside
//! systemd the variable is unset and nothing is sent.

use std::os::unix::net::UnixDatagram;

pub fn ready() -> std::io::Result<()> {
    let Some(path) = std::env::var_os("NOTIFY_SOCKET") else {
        return Ok(());
    };
    let socket = UnixDatagram::unbound()?;
    let path_bytes = std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str());
    match path_bytes.split_first() {
        // A leading `@` names a socket in the abstract namespace.
        Some((b'@', name)) => {
            use std::os::linux::net::SocketAddrExt;
            let address = std::os::unix::net::SocketAddr::from_abstract_name(name)?;
            socket.send_to_addr(b"READY=1", &address)?;
        }
        Some((b'/', _)) => {
            socket.send_to(b"READY=1", &path)?;
        }
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("NOTIFY_SOCKET {path:?} is neither a path nor an abstract name"),
            ));
        }
    }
    Ok(())
}

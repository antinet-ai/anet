//! Whose a loopback connection is on macOS (specs/0196, LAM-2 to LAM-4):
//! read from the kernel's table of TCP connections, `net.inet.tcp.pcblist64`,
//! which an ordinary account may read for every account's connections.

use std::net::{Ipv4Addr, SocketAddrV4};

/// The table as `<netinet/tcp_var.h>` and `<netinet/in_pcb.h>` lay it out,
/// packed to four bytes: a header, one row for each connection, and a trailer
/// of the header's size. A row is an `xtcpcb64`, which holds an `xinpcb64`,
/// which holds an `xsocket64`. The row and the `xsocket64` state their
/// lengths, so a system with another layout is noticed and not misread; the
/// kernel leaves the length of the `xinpcb64` at zero.
mod layout {
    pub const HEADER_BYTES: usize = 24;
    pub const ROW_BYTES: usize = 472;
    pub const SOCKET_BYTES: u32 = 108;

    pub const REMOTE_PORT: usize = 20;
    pub const LOCAL_PORT: usize = 22;
    pub const REMOTE_IPV4: usize = 112;
    pub const LOCAL_IPV4: usize = 128;
    pub const SOCKET_LENGTH: usize = 148;
    pub const OWNER: usize = 252;
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum TableError {
    #[error("the kernel's table of connections has a layout this release does not know")]
    UnknownLayout,
    #[error("no connection from {0} is in the kernel's table")]
    NoRow(SocketAddrV4),
    #[error("more than one connection from {0} is in the kernel's table")]
    SeveralRows(SocketAddrV4),
}

/// The account that opened the socket at the client's end, whose own address
/// is `client` and whose peer is `listener`.
pub fn owner_in_table(
    table: &[u8],
    client: SocketAddrV4,
    listener: SocketAddrV4,
) -> Result<u32, TableError> {
    let header_bytes = length_at(table, 0)?;
    if header_bytes != layout::HEADER_BYTES {
        return Err(TableError::UnknownLayout);
    }
    let mut rows = table.get(header_bytes..).ok_or(TableError::UnknownLayout)?;
    let mut owner = None;
    loop {
        let row_bytes = length_at(rows, 0)?;
        if row_bytes == layout::HEADER_BYTES {
            return owner.ok_or(TableError::NoRow(client));
        }
        if row_bytes != layout::ROW_BYTES {
            return Err(TableError::UnknownLayout);
        }
        let (row, rest) = rows
            .split_at_checked(row_bytes)
            .ok_or(TableError::UnknownLayout)?;
        if u32::from_ne_bytes(bytes_at(row, layout::SOCKET_LENGTH)?) != layout::SOCKET_BYTES {
            return Err(TableError::UnknownLayout);
        }
        // A socket for both versions of IP has the IPv4 address in the last
        // four bytes of its IPv6 one, which is where an IPv4 socket has it.
        let local = address_at(row, layout::LOCAL_IPV4, layout::LOCAL_PORT)?;
        let remote = address_at(row, layout::REMOTE_IPV4, layout::REMOTE_PORT)?;
        if (local, remote) == (client, listener) {
            let uid = u32::from_ne_bytes(bytes_at(row, layout::OWNER)?);
            if owner.replace(uid).is_some() {
                return Err(TableError::SeveralRows(client));
            }
        }
        rows = rest;
    }
}

fn address_at(row: &[u8], address: usize, port: usize) -> Result<SocketAddrV4, TableError> {
    Ok(SocketAddrV4::new(
        Ipv4Addr::from(bytes_at::<4>(row, address)?),
        u16::from_be_bytes(bytes_at(row, port)?),
    ))
}

fn length_at(bytes: &[u8], place: usize) -> Result<usize, TableError> {
    usize::try_from(u32::from_ne_bytes(bytes_at(bytes, place)?))
        .map_err(|_| TableError::UnknownLayout)
}

fn bytes_at<const COUNT: usize>(bytes: &[u8], place: usize) -> Result<[u8; COUNT], TableError> {
    bytes
        .get(place..)
        .and_then(|from| from.first_chunk::<COUNT>())
        .copied()
        .ok_or(TableError::UnknownLayout)
}

#[cfg(target_os = "macos")]
pub fn read_table() -> std::io::Result<Vec<u8>> {
    use std::io::Error;
    const NAME: &std::ffi::CStr = c"net.inet.tcp.pcblist64";
    /// The table can grow between the call that asks for its size and the
    /// one that reads it, by this much without a further try.
    const ROOM_TO_GROW: usize = 64 * layout::ROW_BYTES;
    const TRIES: usize = 4;

    let mut last_error = None;
    for _ in 0..TRIES {
        let mut bytes = 0;
        // SAFETY: the name ends in a zero byte, and with no buffer the call
        // only writes the size.
        let asked = unsafe {
            libc::sysctlbyname(
                NAME.as_ptr(),
                std::ptr::null_mut(),
                &raw mut bytes,
                std::ptr::null_mut(),
                0,
            )
        };
        if asked != 0 {
            return Err(Error::last_os_error());
        }
        bytes += ROOM_TO_GROW;
        let mut table = vec![0u8; bytes];
        // SAFETY: the buffer has the `bytes` bytes the call is told of, and
        // the call sets `bytes` to how many it wrote.
        let read = unsafe {
            libc::sysctlbyname(
                NAME.as_ptr(),
                table.as_mut_ptr().cast(),
                &raw mut bytes,
                std::ptr::null_mut(),
                0,
            )
        };
        if read == 0 {
            table.truncate(bytes);
            return Ok(table);
        }
        let error = Error::last_os_error();
        if error.raw_os_error() != Some(libc::ENOMEM) {
            return Err(error);
        }
        last_error = Some(error);
    }
    Err(last_error.unwrap_or_else(|| Error::other("the table of connections was not read")))
}

#[cfg(test)]
#[path = "macos_tcp_table_tests.rs"]
mod tests;

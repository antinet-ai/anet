use super::*;

const CLIENT: SocketAddrV4 = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 51_000);
const LISTENER: SocketAddrV4 = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 11_434);
const OWNER: u32 = 501;

fn put(row: &mut [u8], place: usize, bytes: &[u8]) {
    row[place..place + bytes.len()].copy_from_slice(bytes);
}

fn row(local: SocketAddrV4, remote: SocketAddrV4, uid: u32) -> Vec<u8> {
    let mut row = vec![0; layout::ROW_BYTES];
    put(&mut row, 0, &(layout::ROW_BYTES as u32).to_ne_bytes());
    put(
        &mut row,
        layout::SOCKET_LENGTH,
        &layout::SOCKET_BYTES.to_ne_bytes(),
    );
    put(&mut row, layout::LOCAL_IPV4, &local.ip().octets());
    put(&mut row, layout::LOCAL_PORT, &local.port().to_be_bytes());
    put(&mut row, layout::REMOTE_IPV4, &remote.ip().octets());
    put(&mut row, layout::REMOTE_PORT, &remote.port().to_be_bytes());
    put(&mut row, layout::OWNER, &uid.to_ne_bytes());
    row
}

fn end() -> Vec<u8> {
    let mut end = vec![0; layout::HEADER_BYTES];
    put(&mut end, 0, &(layout::HEADER_BYTES as u32).to_ne_bytes());
    end
}

fn table(rows: &[Vec<u8>]) -> Vec<u8> {
    [end(), rows.concat(), end()].concat()
}

fn owner(table: &[u8]) -> Result<u32, TableError> {
    owner_in_table(table, CLIENT, LISTENER)
}

#[test]
fn the_clients_row_names_its_owner_and_the_listeners_does_not() {
    let rows = [
        row(LISTENER, CLIENT, 0),
        row(CLIENT, LISTENER, OWNER),
        row(
            SocketAddrV4::new(Ipv4Addr::LOCALHOST, 51_001),
            LISTENER,
            502,
        ),
        row(
            SocketAddrV4::new(Ipv4Addr::new(10, 0, 0, 1), 51_000),
            LISTENER,
            503,
        ),
    ];
    assert_eq!(owner(&table(&rows)), Ok(OWNER));
}

#[test]
fn a_connection_that_is_missing_or_there_twice_has_no_owner() {
    assert_eq!(owner(&table(&[])), Err(TableError::NoRow(CLIENT)));
    let only_the_listeners = [row(LISTENER, CLIENT, OWNER)];
    assert_eq!(
        owner(&table(&only_the_listeners)),
        Err(TableError::NoRow(CLIENT))
    );
    let twice = [row(CLIENT, LISTENER, OWNER), row(CLIENT, LISTENER, 0)];
    assert_eq!(owner(&table(&twice)), Err(TableError::SeveralRows(CLIENT)));
}

#[test]
fn a_table_that_ends_early_is_never_read_as_whole() {
    let whole = table(&[row(CLIENT, LISTENER, OWNER), row(LISTENER, CLIENT, 0)]);
    let last_needed = whole.len() - layout::HEADER_BYTES + size_of::<u32>();
    for bytes in 0..last_needed {
        assert_eq!(
            owner(&whole[..bytes]),
            Err(TableError::UnknownLayout),
            "{bytes} bytes"
        );
    }
    assert_eq!(owner(&whole), Ok(OWNER));
}

#[test]
fn another_layout_is_noticed_wherever_a_length_differs() {
    for (place, length) in [
        (0, 0u32),
        (0, 4),
        (0, layout::ROW_BYTES as u32 + 4),
        (0, u32::MAX),
        (layout::SOCKET_LENGTH, 112),
    ] {
        let mut changed = row(CLIENT, LISTENER, OWNER);
        put(&mut changed, place, &length.to_ne_bytes());
        assert_eq!(
            owner(&table(&[changed])),
            Err(TableError::UnknownLayout),
            "{length} at {place}"
        );
    }
    let mut other_header = table(&[row(CLIENT, LISTENER, OWNER)]);
    put(&mut other_header, 0, &32u32.to_ne_bytes());
    assert_eq!(owner(&other_header), Err(TableError::UnknownLayout));
}

#[cfg(target_os = "macos")]
mod on_this_mac {
    use super::*;
    use std::net::{SocketAddr, TcpListener, TcpStream};

    fn owner_of(client: &TcpStream, listener: &TcpListener) -> Result<u32, TableError> {
        let (SocketAddr::V4(client), SocketAddr::V4(listener)) =
            (client.local_addr().unwrap(), listener.local_addr().unwrap())
        else {
            panic!("both ends are IPv4");
        };
        owner_in_table(&read_table().unwrap(), client, listener)
    }

    #[test]
    fn the_kernel_names_the_account_of_every_client_at_once() {
        // SAFETY: the call takes nothing and cannot fail.
        let this_account = unsafe { libc::getuid() };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let clients: Vec<_> = (0..64)
            .map(|_| TcpStream::connect(address).unwrap())
            .collect();
        for client in &clients {
            assert_eq!(owner_of(client, &listener), Ok(this_account));
        }
    }
}

#![no_main]

use anet_serve::macos_tcp_table::owner_in_table;
use libfuzzer_sys::fuzz_target;
use std::net::{Ipv4Addr, SocketAddrV4};

// The kernel's table of connections decides who is answered on the address
// for local apps (specs/0196, LAM-4), so no bytes may make its reader fail
// in another way than with an error.
fuzz_target!(|table: &[u8]| {
    let end = |port| SocketAddrV4::new(Ipv4Addr::LOCALHOST, port);
    let _ = owner_in_table(table, end(51_000), end(11_434));
});

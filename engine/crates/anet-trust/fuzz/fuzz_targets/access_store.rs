#![no_main]

use anet_trust::access::fuzzing::{client_authority, store_contents, tagged_file};
use libfuzzer_sys::fuzz_target;

// The access store's files sit on the site's disk, where a damaged disk or
// an account that slipped past the folder checks can change them, so every
// reader must survive arbitrary bytes (specs/0067, TMF-13).
fuzz_target!(|data: &[u8]| {
    tagged_file(data);
    store_contents(data);
    client_authority(data);
});

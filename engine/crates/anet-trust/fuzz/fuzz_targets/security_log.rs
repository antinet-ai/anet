#![no_main]

use anet_trust::security_log::{InitialKey, fuzz_key_state, verify};
use libfuzzer_sys::fuzz_target;
use std::sync::LazyLock;

static KEY: LazyLock<InitialKey> =
    LazyLock::new(|| InitialKey::from_hex(&"07".repeat(32)).expect("a fixed key parses"));

// An auditor verifies exported records that came from another machine, and
// the service reads its log back on every start (specs/0067, TMF-13).
fuzz_target!(|data: &[u8]| {
    let _ = verify(std::io::Cursor::new(data), &KEY, None);
    fuzz_key_state(data);
});

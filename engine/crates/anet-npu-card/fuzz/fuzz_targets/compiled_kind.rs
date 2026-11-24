#![no_main]

use libfuzzer_sys::fuzz_target;
use std::io::Cursor;

// The model list reads each card bundle's header, description and configuration in the service
// process (specs/0099 SPL-6), so the reader must survive arbitrary bytes without panicking.
fuzz_target!(|data: &[u8]| {
    let _ = anet_npu_card::compiled::compiled_kind_from(&mut Cursor::new(data), data.len() as u64);
});

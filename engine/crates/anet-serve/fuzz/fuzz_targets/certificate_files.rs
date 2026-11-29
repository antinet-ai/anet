#![no_main]

mod fuzzer_entry;

use libfuzzer_sys::fuzz_target;

// The running listener reads its certificate chain and key again whenever
// the files change (specs/0119), and a platform that renews them writes
// them, so the reader must survive arbitrary bytes and refuse them with an
// error, never a panic.
fuzz_target!(|data: &[u8]| {
    anet_serve::certificate_reload::fuzz_certificate_files(data);
});

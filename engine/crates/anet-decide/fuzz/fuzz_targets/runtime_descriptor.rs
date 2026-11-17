#![no_main]

use anet_decide::runtime::fuzz_runtime_descriptor;
use libfuzzer_sys::fuzz_target;

// `runtime.json` comes inside a signed runtime bundle, but its parser runs
// on whatever a signer put there (specs/0067, TMF-13).
fuzz_target!(|data: &[u8]| {
    fuzz_runtime_descriptor(data);
});

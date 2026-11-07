#![no_main]

mod shared;

use libfuzzer_sys::fuzz_target;

// An ONNX file is brought on site from outside. The guard runs first, as in
// production, and whatever it passes goes to OpenVINO's reader, which must
// refuse or accept it without a crash, a hang or a leak (specs/0024,
// FMT-11).
fuzz_target!(|data: &[u8]| {
    if anet_onnx::inspect(data).is_err() {
        return;
    }
    shared::HARNESS.with(|harness| {
        let _ = harness.read(data, None);
    });
});

#![no_main]

use libfuzzer_sys::fuzz_target;

// An ONNX file is brought on site from outside, so the guard that walks it
// must survive arbitrary bytes without panicking, reading past the input or
// allocating from a length the input states (specs/0024, FMT-4).
fuzz_target!(|data: &[u8]| {
    let _ = anet_onnx::inspect(data);
});

#![no_main]

use libfuzzer_sys::fuzz_target;

// An ONNX file is brought on site from outside, so the readers that walk it
// must survive arbitrary bytes without panicking, reading past the input or
// allocating from a length the input states (specs/0024, FMT-4; specs/0047, TSV-6).
fuzz_target!(|data: &[u8]| {
    let _ = anet_onnx::inspect(data);
    let _ = anet_onnx::external_initializers(data);
});

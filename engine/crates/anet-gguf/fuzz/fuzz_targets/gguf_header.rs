#![no_main]

use libfuzzer_sys::fuzz_target;

// A GGUF file is brought on site from outside, so its header reader must
// survive arbitrary bytes without panicking, reading past the input or
// allocating from a length the input states (specs/0022, MEM-9).
fuzz_target!(|data: &[u8]| {
    let _ = anet_gguf::parse(data);
});

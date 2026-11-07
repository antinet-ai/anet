#![no_main]

mod shared;

use libfuzzer_sys::fuzz_target;

/// Separates the XML from the weights in one input.
const WEIGHTS_MARKER: &[u8] = b"--anet-weights--";

// An IR model is two files brought on site from outside; the input carries
// both around a marker, so the fuzzer can change either (specs/0024,
// FMT-11).
fuzz_target!(|data: &[u8]| {
    let (xml, weights) = match data
        .windows(WEIGHTS_MARKER.len())
        .position(|window| window == WEIGHTS_MARKER)
    {
        Some(at) => (&data[..at], &data[at + WEIGHTS_MARKER.len()..]),
        None => (data, &[][..]),
    };
    shared::HARNESS.with(|harness| {
        let _ = harness.read(xml, Some(weights));
    });
});

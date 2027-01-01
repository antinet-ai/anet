#![no_main]

use libfuzzer_sys::fuzz_target;

// A GGUF file is brought on site from outside, so its header reader must
// survive arbitrary bytes without panicking, reading past the input or
// allocating from a length the input states (specs/0022, MEM-9). An expert
// layout it accepts must pass every assert the pinned runtime makes on the
// expert counts, which would otherwise abort the process (specs/0126, MOE-6).
// The sampling keys are read from whatever the header holds under them
// (specs/0202, SMP-6).
fuzz_target!(|data: &[u8]| {
    let Ok(header) = anet_gguf::parse(data) else {
        return;
    };
    let _ = anet_gguf::sampling::SamplingKeys::of_header(&header);
    let Ok(Some(layout)) = anet_gguf::experts::expert_layout(&header) else {
        return;
    };
    assert!(layout.count <= anet_gguf::experts::MAX_EXPERTS);
    assert!(layout.used >= 1 && layout.used <= layout.count);
    assert!(layout.groups < layout.count);
    if layout.groups > 1 {
        assert_eq!(layout.count % layout.groups, 0);
        assert!(layout.groups_used > 0 && layout.groups_used < layout.groups);
    }
});

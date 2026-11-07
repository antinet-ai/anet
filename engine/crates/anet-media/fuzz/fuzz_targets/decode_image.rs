#![no_main]

use anet_media::ImageBounds;
use libfuzzer_sys::fuzz_target;

// An image arrives inline in a chat request from outside the engine, so
// the PNG and JPEG decoders must survive arbitrary bytes without panicking
// or allocating for a size the header states (specs/0026, VIS-2).
fuzz_target!(|data: &[u8]| {
    let bounds = ImageBounds {
        max_pixels: 4_000_000,
    };
    let _ = anet_media::decode_image(data, &bounds);
});

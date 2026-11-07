#![no_main]

use anet_media::AudioBounds;
use libfuzzer_sys::fuzz_target;

// A WAV clip arrives inline in a chat request from outside the engine, so
// the decoder must survive arbitrary bytes without panicking or reading
// samples for a length the header states (specs/0026, VIS-2).
fuzz_target!(|data: &[u8]| {
    let bounds = AudioBounds {
        max_seconds: 30.0,
        required_sample_rate: Some(16_000),
    };
    let _ = anet_media::decode_wav(data, &bounds);
});

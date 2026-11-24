#![no_main]

use anet_media::AudioBounds;
use libfuzzer_sys::fuzz_target;

// An audio clip arrives in a chat request or a transcription upload from
// outside the engine, so the decoder must survive arbitrary bytes without
// panicking or decoding past the duration bound (specs/0026, specs/0099 SPL-2).
fuzz_target!(|data: &[u8]| {
    let bounds = AudioBounds { max_seconds: 30.0 };
    let _ = anet_media::decode_audio(data, &bounds);
});

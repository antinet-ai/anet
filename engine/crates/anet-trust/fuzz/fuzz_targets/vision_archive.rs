#![no_main]

use anet_trust::vision_archive::{ArchiveEntry, VisionArchiveError, read_archive};
use libfuzzer_sys::fuzz_target;
use std::io::Read;

// `anet update` reads the vision archive of a release before it unpacks it
// (specs/0036, VRL-11).
fuzz_target!(|data: &[u8]| {
    let _ = read_archive(data, |_: &ArchiveEntry, content: &mut dyn Read| {
        std::io::copy(content, &mut std::io::sink())
            .map(|_| ())
            .map_err(|error| VisionArchiveError::Refused {
                entry: "fuzz".to_string(),
                reason: error.to_string(),
            })
    });
});

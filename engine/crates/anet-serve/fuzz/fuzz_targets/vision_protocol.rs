#![no_main]

mod fuzzer_entry;

use anet_serve::vision::protocol::{
    VisionServiceMessage, VisionWorkerMessage, read_message,
};
use libfuzzer_sys::fuzz_target;

// The service reads these bytes from anet-vision, which parses camera video
// and is trusted less than the service (specs/0031, VW-3), so the frame
// reader and the message decoders must survive arbitrary bytes without
// panicking or allocating from a length the input states.
fuzz_target!(|data: &[u8]| {
    let mut worker_side = std::io::Cursor::new(data);
    while read_message::<VisionWorkerMessage>(&mut worker_side).is_ok() {}
    let mut service_side = std::io::Cursor::new(data);
    while read_message::<VisionServiceMessage>(&mut service_side).is_ok() {}
});

#![no_main]

mod fuzzer_entry;

use anet_serve::worker::protocol::{
    PacketLimits, ServiceMessage, WorkerMessage, decode_completion, read_packet,
    samples_from_bytes,
};
use libfuzzer_sys::fuzz_target;

const LIMITS: PacketLimits = PacketLimits {
    max_bytes: 1 << 20,
    max_parts: 4,
};

// The service reads these bytes from a process that runs model code, which
// it trusts less than itself (specs/0028, WRK-7), so the frame reader and
// both message decoders must survive arbitrary bytes without panicking,
// reading past the input or allocating from a length the input states.
fuzz_target!(|data: &[u8]| {
    let mut reader = std::io::Cursor::new(data);
    while let Ok(packet) = read_packet(&mut reader, &LIMITS) {
        if let Ok(WorkerMessage::Embedded { .. }) = packet.parse::<WorkerMessage>() {
            for blob in &packet.blobs {
                let _ = samples_from_bytes(blob);
            }
        }
        if let Ok(ServiceMessage::Complete { request, .. }) = packet.parse::<ServiceMessage>() {
            let _ = decode_completion(*request, packet.blobs);
        }
    }
});

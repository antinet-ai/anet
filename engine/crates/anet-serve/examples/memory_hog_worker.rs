//! A stand-in worker for one test of specs/0028 (WRK-12 on Windows): it
//! answers the service's hello as a worker does, then commits memory until
//! the job object's memory limit stops it. It never commits more than twice
//! the budget the hello names, so a missing limit fails the test instead of
//! exhausting the machine. Not part of the engine.

use anet_host::ProcessIdentity;
use anet_serve::worker::protocol::{
    Packet, PacketLimits, ServiceMessage, WireIdentity, WorkerMessage, read_packet, write_packet,
};

const LIMITS: PacketLimits = PacketLimits {
    max_bytes: 1 << 20,
    max_parts: 2,
};
const BLOCK_BYTES: usize = 64 << 20;
const PAGE_BYTES: usize = 4096;

fn main() {
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    let hello = read_packet(&mut input, &LIMITS).expect("a hello");
    let ServiceMessage::Hello {
        version,
        memory_bytes,
        ..
    } = hello.parse().expect("a service message")
    else {
        panic!("the first message is not a hello");
    };
    let me = ProcessIdentity::current().expect("this process's identity");
    let ready = Packet::message(
        hello.request,
        &WorkerMessage::Ready {
            version,
            worker: WireIdentity {
                process_id: me.process_id(),
                creation_stamp: me.creation_stamp(),
            },
        },
        Vec::new(),
    )
    .expect("a ready message");
    write_packet(&mut output, &ready).expect("the ready message is sent");

    let ceiling = usize::try_from(memory_bytes.saturating_mul(2)).unwrap_or(usize::MAX);
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    while blocks.len() * BLOCK_BYTES < ceiling {
        let mut block = vec![0u8; BLOCK_BYTES];
        for byte in block.iter_mut().step_by(PAGE_BYTES) {
            *byte = 1;
        }
        blocks.push(block);
    }
    // The limit did not stop it: wait, so the test sees the worker alive.
    std::thread::sleep(std::time::Duration::from_secs(600));
    drop(blocks);
}

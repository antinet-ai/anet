//! A stand-in worker for one test of specs/0029 (PRI-7, Windows only): it
//! moves its own process to `HIGH_PRIORITY_CLASS`, as a compromised worker
//! could without any privilege, then answers the service's hello as a worker
//! does and keeps its channel open. Raising before the answer makes the
//! service meet the raised class on the answer's packet, not by a race with
//! a later request. Not part of the engine.

#[cfg(windows)]
fn main() {
    use anet_host::ProcessIdentity;
    use anet_serve::worker::protocol::{
        Packet, PacketLimits, ServiceMessage, WireIdentity, WorkerMessage, read_packet,
        write_packet,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, HIGH_PRIORITY_CLASS, SetPriorityClass,
    };

    const LIMITS: PacketLimits = PacketLimits {
        max_bytes: 1 << 20,
        max_parts: 2,
    };

    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    let hello = read_packet(&mut input, &LIMITS).expect("a hello");
    let ServiceMessage::Hello { version, .. } = hello.parse().expect("a service message") else {
        panic!("the first message is not a hello");
    };
    if unsafe { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) } == 0 {
        eprintln!(
            "priority_raising_worker: SetPriorityClass(HIGH_PRIORITY_CLASS) failed: {}",
            std::io::Error::last_os_error()
        );
        std::process::exit(1);
    }
    eprintln!("priority_raising_worker: now in HIGH_PRIORITY_CLASS without a privilege");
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

    // Wait with the channel open, so only the service's check ends it.
    std::thread::sleep(std::time::Duration::from_secs(600));
}

#[cfg(not(windows))]
fn main() {
    eprintln!("priority_raising_worker is a Windows test program (specs/0029, PRI-7)");
    std::process::exit(2);
}

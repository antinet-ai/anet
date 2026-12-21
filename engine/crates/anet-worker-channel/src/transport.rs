//! The private channel between the service and a worker (specs/0028,
//! WRK-2; specs/0047, TSV-13): a Unix socket pair whose far end is the worker's standard
//! input, or the worker's standard input and output pipes on Windows. It
//! has no name, so no other process can find it. On Unix a packet may
//! carry open descriptors (WRK-5).

use crate::framing::{Packet, PacketLimits, ProtocolError, read_packet};

/// The most descriptors one packet may carry: a model and its projector, the files of an
/// OpenVINO IR language model, twelve as `anet-convert-lm` writes them (specs/0100), or
/// every part of a split model, at most 64 (specs/0154, SPL-8), with its projector.
/// Only Unix packets carry descriptors.
#[cfg(unix)]
pub const MAX_DESCRIPTORS_PER_PACKET: usize = 72;

pub struct Received {
    pub packet: Packet,
    pub descriptors: Vec<ReceivedDescriptor>,
}

#[cfg(unix)]
pub use platform::service_channel;
#[cfg(windows)]
pub use platform::service_channel_from_pipes;
pub use platform::{
    ChannelReader, ChannelWriter, ReceivedDescriptor, SentDescriptor, inherited_channel,
};

impl ChannelReader {
    pub fn receive(&mut self, limits: &PacketLimits) -> Result<Received, ProtocolError> {
        match read_packet(self, limits) {
            Ok(packet) => Ok(Received {
                packet,
                descriptors: self.take_descriptors(),
            }),
            Err(error) => {
                drop(self.take_descriptors());
                Err(error)
            }
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::MAX_DESCRIPTORS_PER_PACKET;
    use crate::framing::Packet;
    use std::io::{self, Read, Write};
    use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
    use std::os::unix::net::UnixStream;

    pub type SentDescriptor<'descriptor> = BorrowedFd<'descriptor>;
    pub type ReceivedDescriptor = OwnedFd;

    const DESCRIPTOR_BYTES: usize = std::mem::size_of::<libc::c_int>();

    /// Room for the control message of one packet, aligned as the kernel's
    /// control headers need.
    #[repr(C, align(8))]
    struct ControlBuffer([u8; 512]);

    fn control_space() -> usize {
        let payload = u32::try_from(MAX_DESCRIPTORS_PER_PACKET * DESCRIPTOR_BYTES)
            .expect("72 descriptors are a few bytes");
        let space = unsafe { libc::CMSG_SPACE(payload) } as usize;
        assert!(space <= std::mem::size_of::<ControlBuffer>());
        space
    }

    pub struct ChannelReader {
        stream: UnixStream,
        descriptors: Vec<OwnedFd>,
    }

    pub struct ChannelWriter {
        stream: UnixStream,
    }

    /// The service's two halves and the end the worker inherits.
    pub fn service_channel() -> io::Result<(ChannelReader, ChannelWriter, OwnedFd)> {
        let (service_end, worker_end) = UnixStream::pair()?;
        let reader = ChannelReader {
            stream: service_end.try_clone()?,
            descriptors: Vec::new(),
        };
        let writer = ChannelWriter {
            stream: service_end,
        };
        Ok((reader, writer, OwnedFd::from(worker_end)))
    }

    /// The worker's two halves of the channel it was started with.
    pub fn inherited_channel() -> io::Result<(ChannelReader, ChannelWriter)> {
        let inherited = io::stdin().as_fd().try_clone_to_owned()?;
        let stream = UnixStream::from(inherited);
        Ok((
            ChannelReader {
                stream: stream.try_clone()?,
                descriptors: Vec::new(),
            },
            ChannelWriter { stream },
        ))
    }

    #[cfg(test)]
    pub fn reader_over(stream: UnixStream) -> ChannelReader {
        ChannelReader {
            stream,
            descriptors: Vec::new(),
        }
    }

    impl ChannelReader {
        pub fn take_descriptors(&mut self) -> Vec<OwnedFd> {
            std::mem::take(&mut self.descriptors)
        }
    }

    impl Read for ChannelReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let mut control = ControlBuffer([0; 512]);
            let mut data = libc::iovec {
                iov_base: buffer.as_mut_ptr().cast::<libc::c_void>(),
                iov_len: buffer.len(),
            };
            let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
            message.msg_iov = &mut data;
            message.msg_iovlen = 1;
            message.msg_control = control.0.as_mut_ptr().cast::<libc::c_void>();
            message.msg_controllen = control_space() as _;
            #[cfg(any(target_os = "linux", target_os = "android"))]
            let flags = libc::MSG_CMSG_CLOEXEC;
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            let flags = 0;
            let received = unsafe { libc::recvmsg(self.stream.as_raw_fd(), &mut message, flags) };
            if received < 0 {
                return Err(io::Error::last_os_error());
            }
            let mut header = unsafe { libc::CMSG_FIRSTHDR(&message) };
            while !header.is_null() {
                let (level, kind, length) = unsafe {
                    (
                        (*header).cmsg_level,
                        (*header).cmsg_type,
                        (*header).cmsg_len,
                    )
                };
                if level == libc::SOL_SOCKET && kind == libc::SCM_RIGHTS {
                    let payload = unsafe { libc::CMSG_DATA(header) };
                    let header_bytes = payload as usize - header as usize;
                    let count = control_message_length(length).saturating_sub(header_bytes)
                        / DESCRIPTOR_BYTES;
                    for index in 0..count {
                        let descriptor = unsafe {
                            std::ptr::read_unaligned(
                                payload.add(index * DESCRIPTOR_BYTES).cast::<libc::c_int>(),
                            )
                        };
                        self.descriptors
                            .push(unsafe { OwnedFd::from_raw_fd(descriptor) });
                    }
                }
                header = unsafe { libc::CMSG_NXTHDR(&message, header) };
            }
            if message.msg_flags & libc::MSG_CTRUNC != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "more descriptors arrived than one packet may carry",
                ));
            }
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            for descriptor in &self.descriptors {
                if unsafe { libc::fcntl(descriptor.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) }
                    < 0
                {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(usize::try_from(received).expect("a successful recvmsg returns a byte count"))
        }
    }

    impl ChannelWriter {
        /// Sends the packet whole, with `descriptors` attached to its first
        /// byte.
        pub fn send(
            &mut self,
            packet: &Packet,
            descriptors: &[SentDescriptor<'_>],
        ) -> io::Result<()> {
            let encoded = packet.encode();
            let already_sent = if descriptors.is_empty() {
                0
            } else {
                self.send_with_descriptors(&encoded, descriptors)?
            };
            self.stream.write_all(&encoded[already_sent..])?;
            self.stream.flush()
        }

        fn send_with_descriptors(
            &mut self,
            bytes: &[u8],
            descriptors: &[SentDescriptor<'_>],
        ) -> io::Result<usize> {
            if descriptors.len() > MAX_DESCRIPTORS_PER_PACKET {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a packet carries at most 72 descriptors",
                ));
            }
            let payload_bytes = descriptors.len() * DESCRIPTOR_BYTES;
            let payload_length =
                u32::try_from(payload_bytes).expect("72 descriptors are a few bytes");
            let mut control = ControlBuffer([0; 512]);
            let mut data = libc::iovec {
                iov_base: bytes.as_ptr().cast_mut().cast::<libc::c_void>(),
                iov_len: bytes.len(),
            };
            let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
            message.msg_iov = &mut data;
            message.msg_iovlen = 1;
            message.msg_control = control.0.as_mut_ptr().cast::<libc::c_void>();
            message.msg_controllen = unsafe { libc::CMSG_SPACE(payload_length) } as _;
            let header = unsafe { libc::CMSG_FIRSTHDR(&message) };
            unsafe {
                (*header).cmsg_level = libc::SOL_SOCKET;
                (*header).cmsg_type = libc::SCM_RIGHTS;
                (*header).cmsg_len = libc::CMSG_LEN(payload_length) as _;
                let payload = libc::CMSG_DATA(header);
                for (index, descriptor) in descriptors.iter().enumerate() {
                    std::ptr::write_unaligned(
                        payload.add(index * DESCRIPTOR_BYTES).cast::<libc::c_int>(),
                        descriptor.as_raw_fd(),
                    );
                }
            }
            loop {
                let sent = unsafe { libc::sendmsg(self.stream.as_raw_fd(), &message, 0) };
                if sent >= 0 {
                    return Ok(
                        usize::try_from(sent).expect("a successful sendmsg returns a byte count")
                    );
                }
                let error = io::Error::last_os_error();
                if error.kind() != io::ErrorKind::Interrupted {
                    return Err(error);
                }
            }
        }
    }

    // `cmsg_len` is a `size_t` in glibc and bionic and a `socklen_t` in the
    // other C libraries the `libc` crate describes, such as macOS's.
    #[cfg(any(all(target_os = "linux", target_env = "gnu"), target_os = "android"))]
    fn control_message_length(length: libc::size_t) -> usize {
        length
    }

    #[cfg(not(any(all(target_os = "linux", target_env = "gnu"), target_os = "android")))]
    fn control_message_length(length: libc::socklen_t) -> usize {
        length as usize
    }
}

#[cfg(windows)]
mod platform {
    use crate::framing::Packet;
    use std::io::{self, Read, Write};
    use std::os::windows::io::AsHandle;
    use std::process::{ChildStdin, ChildStdout};

    /// Windows hands files over as handles duplicated into the worker,
    /// named in the message, so no packet carries a descriptor.
    #[derive(Debug)]
    pub enum NoDescriptor {}

    /// A borrow, like the Unix `BorrowedFd`, so types holding one keep the
    /// lifetime of what they would lend; no value of it can exist.
    pub type SentDescriptor<'descriptor> = &'descriptor NoDescriptor;
    pub type ReceivedDescriptor = NoDescriptor;

    pub struct ChannelReader {
        input: Box<dyn Read + Send>,
    }

    pub struct ChannelWriter {
        output: Box<dyn Write + Send>,
    }

    pub fn service_channel_from_pipes(
        worker_output: ChildStdout,
        worker_input: ChildStdin,
    ) -> (ChannelReader, ChannelWriter) {
        (
            ChannelReader {
                input: Box::new(worker_output),
            },
            ChannelWriter {
                output: Box::new(worker_input),
            },
        )
    }

    /// The worker's two halves: its standard input and output, taken as
    /// plain files so nothing buffers or translates them.
    pub fn inherited_channel() -> io::Result<(ChannelReader, ChannelWriter)> {
        let input = std::fs::File::from(io::stdin().as_handle().try_clone_to_owned()?);
        let output = std::fs::File::from(io::stdout().as_handle().try_clone_to_owned()?);
        Ok((
            ChannelReader {
                input: Box::new(input),
            },
            ChannelWriter {
                output: Box::new(output),
            },
        ))
    }

    impl ChannelReader {
        pub fn take_descriptors(&mut self) -> Vec<NoDescriptor> {
            Vec::new()
        }
    }

    impl Read for ChannelReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.input.read(buffer)
        }
    }

    impl ChannelWriter {
        pub fn send(
            &mut self,
            packet: &Packet,
            _descriptors: &[SentDescriptor<'_>],
        ) -> io::Result<()> {
            self.output.write_all(&packet.encode())?;
            self.output.flush()
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::os::fd::AsFd;
    use std::os::unix::net::UnixStream;

    const LIMITS: PacketLimits = PacketLimits {
        max_bytes: 1 << 22,
        max_parts: 4,
    };

    fn small_packet(request: u64) -> Packet {
        Packet {
            request,
            body: b"{}".to_vec(),
            blobs: Vec::new(),
        }
    }

    #[test]
    fn a_packet_carries_its_descriptors_and_the_next_one_none() {
        let (mut service_reader, mut service_writer, worker_end) =
            service_channel().expect("Failed to make the channel");
        let worker_stream = UnixStream::from(worker_end);
        let mut worker_writer = worker_stream.try_clone().unwrap();
        let mut worker_reader = platform::reader_over(worker_stream);

        let mut first = tempfile::tempfile().unwrap();
        first.write_all(b"first file").unwrap();
        let mut second = tempfile::tempfile().unwrap();
        second.write_all(b"second file").unwrap();
        let large = Packet {
            request: 3,
            body: vec![b'x'; 200_000],
            blobs: vec![vec![1; 70_000]],
        };
        let sender = std::thread::spawn(move || {
            service_writer
                .send(&large, &[first.as_fd(), second.as_fd()])
                .unwrap();
            service_writer.send(&small_packet(4), &[]).unwrap();
            service_writer
        });

        let received = worker_reader.receive(&LIMITS).unwrap();
        assert_eq!(received.packet.request, 3);
        assert_eq!(received.packet.body.len(), 200_000);
        assert_eq!(received.packet.blobs, [vec![1; 70_000]]);
        let mut contents = Vec::new();
        for descriptor in received.descriptors {
            let mut file = std::fs::File::from(descriptor);
            file.seek(SeekFrom::Start(0)).unwrap();
            let mut text = String::new();
            file.read_to_string(&mut text).unwrap();
            contents.push(text);
        }
        assert_eq!(contents, ["first file", "second file"]);
        let next = worker_reader.receive(&LIMITS).unwrap();
        assert_eq!(next.packet.request, 4);
        assert!(next.descriptors.is_empty());
        let service_writer = sender.join().unwrap();

        worker_writer.write_all(&small_packet(9).encode()).unwrap();
        assert_eq!(service_reader.receive(&LIMITS).unwrap().packet.request, 9);
        drop(worker_writer);
        drop(worker_reader);
        drop(service_writer);
        assert!(matches!(
            service_reader.receive(&LIMITS),
            Err(ProtocolError::Closed)
        ));
    }

    #[test]
    fn more_descriptors_than_a_packet_may_carry_are_refused() {
        let (_service_reader, mut service_writer, _worker_end) = service_channel().unwrap();
        let file = tempfile::tempfile().unwrap();
        let too_many = vec![file.as_fd(); super::MAX_DESCRIPTORS_PER_PACKET + 1];
        let error = service_writer
            .send(&small_packet(1), &too_many)
            .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    }
}

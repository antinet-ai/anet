#![no_main]

use std::io::{Read, Write};

use anet_micro_link::frame::{Parsed, Parser};
use anet_micro_link::{Link, chat, records};
use libfuzzer_sys::fuzz_target;

/// A board whose answers are the fuzzer's bytes; what the host writes is dropped. When the bytes
/// run out the port reports the end, so no request waits for a deadline.
struct Board<'a> {
    answers: &'a [u8],
}

impl Read for Board<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let Some((&byte, rest)) = self.answers.split_first() else {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        };
        buffer[0] = byte;
        self.answers = rest;
        Ok(1)
    }
}

impl Write for Board<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

// The service reads what a board sends (specs/0073, DGW-11): every record decoder, the frame
// parser and the link's requests must survive arbitrary bytes without panicking or reading past
// them. The first byte picks which.
fuzz_target!(|data: &[u8]| {
    let Some((&which, rest)) = data.split_first() else {
        return;
    };
    match which % 3 {
        0 => {
            let _ = chat::decode_chat_info(rest);
            let _ = chat::decode_chat_load(rest);
            let _ = chat::decode_chat_record(rest);
            let _ = records::decode_info(rest);
            let _ = records::decode_load(rest);
            let _ = records::decode_answer(rest);
            let _ = records::decode_error(rest);
        }
        1 => {
            let mut parser = Parser::default();
            for byte in rest {
                parser.push(*byte);
                while let Some(parsed) = parser.next_found() {
                    if let Parsed::Frame(frame) = parsed {
                        let _ = chat::decode_chat_record(&frame.payload);
                    }
                }
            }
        }
        _ => {
            let mut link = Link::new(Board { answers: rest });
            let _ = link.device_info();
            let _ = link.chat(b"Hi", |_| {}, |_| {}, || false);
            let _ = link.chat_reset();
            let _ = link.take_device_log();
        }
    }
});

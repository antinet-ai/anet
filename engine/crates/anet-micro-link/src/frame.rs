//! The link's frames (micro/src/link/frames.h): magic `A5 4E`, type, a zero byte, sequence (u32),
//! payload length (u32), payload, CRC-32 of everything before it. All numbers little-endian.

use std::collections::VecDeque;

use crate::LinkError;

pub const HEADER_BYTES: usize = 12;
pub const CRC_BYTES: usize = 4;
pub const MAX_PAYLOAD: usize = 36 * 1024;
pub const ANSWER_BIT: u8 = 0x80;
const MAGIC: [u8; 2] = [0xA5, 0x4E];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RequestType {
    Info = 0x01,
    PutBegin = 0x02,
    PutChunk = 0x03,
    PutEnd = 0x04,
    Infer = 0x05,
    Rollback = 0x06,
    Chat = 0x07,
    ChatReset = 0x08,
}

pub const ERROR_TYPE: u8 = 0x7F;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub frame_type: u8,
    pub sequence: u32,
    pub payload: Vec<u8>,
}

pub fn encode(frame_type: u8, sequence: u32, payload: &[u8]) -> Result<Vec<u8>, LinkError> {
    if payload.len() > MAX_PAYLOAD {
        return Err(LinkError::PayloadTooLong {
            size: payload.len(),
        });
    }
    let mut bytes = Vec::with_capacity(HEADER_BYTES + payload.len() + CRC_BYTES);
    bytes.extend_from_slice(&MAGIC);
    bytes.push(frame_type);
    bytes.push(0);
    bytes.extend_from_slice(&sequence.to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    bytes.extend_from_slice(payload);
    let crc = crc32fast::hash(&bytes);
    bytes.extend_from_slice(&crc.to_le_bytes());
    Ok(bytes)
}

/// What the parser found in the bytes it was given.
#[derive(Debug, PartialEq, Eq)]
pub enum Parsed {
    Frame(Frame),
    /// Bytes outside any frame: the device's log lines and noise.
    Outside(u8),
    /// A frame whose header or CRC is wrong; the device sent it damaged.
    Damaged(&'static str),
}

/// Takes bytes from the device one at a time and gives back what they make, in order, through
/// [`Parser::next_found`]. After a broken frame it starts again at the next start marker inside
/// that frame's bytes, so a frame that began there is not lost with it.
#[derive(Debug, Default)]
pub struct Parser {
    held: Vec<u8>,
    found: VecDeque<Parsed>,
}

impl Parser {
    pub fn push(&mut self, byte: u8) {
        let mut to_read = VecDeque::from([byte]);
        while let Some(next) = to_read.pop_front() {
            self.read_byte(next, &mut to_read);
        }
    }

    /// The oldest thing found that was not yet taken.
    pub fn next_found(&mut self) -> Option<Parsed> {
        self.found.pop_front()
    }

    fn read_byte(&mut self, byte: u8, to_read: &mut VecDeque<u8>) {
        if self.held.is_empty() {
            if byte == MAGIC[0] {
                self.held.push(byte);
            } else {
                self.found.push_back(Parsed::Outside(byte));
            }
            return;
        }
        if self.held.len() == 1 && byte != MAGIC[1] {
            // The held byte was not a frame's start; this one may be.
            self.held.clear();
            self.found.push_back(Parsed::Outside(MAGIC[0]));
            to_read.push_front(byte);
            return;
        }
        self.held.push(byte);
        if self.held.len() < HEADER_BYTES {
            return;
        }
        if self.held.len() == HEADER_BYTES {
            if self.held[3] != 0 {
                return self.broken("a frame's reserved byte is not zero", to_read);
            }
            if payload_length(&self.held) > MAX_PAYLOAD {
                return self.broken("a frame's payload is longer than the limit", to_read);
            }
        }
        let payload_size = payload_length(&self.held);
        let covered = HEADER_BYTES + payload_size;
        if self.held.len() < covered + CRC_BYTES {
            return;
        }
        let crc = u32::from_le_bytes([
            self.held[covered],
            self.held[covered + 1],
            self.held[covered + 2],
            self.held[covered + 3],
        ]);
        if crc32fast::hash(&self.held[..covered]) != crc {
            return self.broken("a frame's CRC does not match", to_read);
        }
        let bytes = std::mem::take(&mut self.held);
        self.found.push_back(Parsed::Frame(Frame {
            frame_type: bytes[2],
            sequence: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            payload: bytes[HEADER_BYTES..covered].to_vec(),
        }));
    }

    /// Reports the broken frame and reads its bytes again from the next start marker after its
    /// own; the bytes before that marker belonged to the broken frame and are dropped.
    fn broken(&mut self, reason: &'static str, to_read: &mut VecDeque<u8>) {
        self.found.push_back(Parsed::Damaged(reason));
        let bytes = std::mem::take(&mut self.held);
        let after_start = &bytes[1..];
        let next_start = after_start
            .windows(2)
            .position(|pair| pair == MAGIC)
            .or_else(|| (after_start.last() == Some(&MAGIC[0])).then(|| after_start.len() - 1));
        if let Some(start) = next_start {
            for byte in after_start[start..].iter().rev() {
                to_read.push_front(*byte);
            }
        }
    }
}

fn payload_length(header: &[u8]) -> usize {
    u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_all(bytes: &[u8]) -> Vec<Parsed> {
        let mut parser = Parser::default();
        let mut found = Vec::new();
        for byte in bytes {
            parser.push(*byte);
            while let Some(parsed) = parser.next_found() {
                found.push(parsed);
            }
        }
        found
    }

    #[test]
    fn a_frame_round_trips_after_noise() {
        let mut bytes = b"log line\n".to_vec();
        bytes.extend(encode(0x81, 9, &[1, 2, 3]).expect("encodes"));
        let parsed = parse_all(&bytes);
        assert_eq!(parsed.len(), 10);
        assert_eq!(
            parsed[9],
            Parsed::Frame(Frame {
                frame_type: 0x81,
                sequence: 9,
                payload: vec![1, 2, 3]
            })
        );
    }

    #[test]
    fn the_crc_is_the_standard_one() {
        // CRC-32 (IEEE) of "123456789" is 0xCBF43926; the device's C code computes the same.
        assert_eq!(crc32fast::hash(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn damage_is_reported() {
        let mut bytes = encode(0x81, 1, &[7]).expect("encodes");
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        assert_eq!(
            parse_all(&bytes),
            vec![Parsed::Damaged("a frame's CRC does not match")]
        );
        let mut reserved = encode(0x81, 1, &[]).expect("encodes");
        reserved[3] = 1;
        assert!(matches!(parse_all(&reserved)[0], Parsed::Damaged(_)));
        assert!(matches!(
            encode(1, 1, &vec![0; MAX_PAYLOAD + 1]),
            Err(LinkError::PayloadTooLong { .. })
        ));
    }

    #[test]
    fn a_start_byte_before_a_frame_does_not_hide_it() {
        let mut bytes = vec![0xA5];
        bytes.extend(encode(0x81, 4, &[9]).expect("encodes"));
        let parsed = parse_all(&bytes);
        assert_eq!(parsed[0], Parsed::Outside(0xA5));
        assert_eq!(
            parsed[1..],
            [Parsed::Frame(Frame {
                frame_type: 0x81,
                sequence: 4,
                payload: vec![9]
            })]
        );
    }

    #[test]
    fn a_frame_inside_a_broken_one_is_found() {
        // A header that claims 40 payload bytes, cut off by the board after 6 of them; the whole
        // frame that follows is read once the claimed length is reached and its CRC fails.
        let mut bytes = vec![
            0xA5, 0x4E, 0x81, 0, 1, 0, 0, 0, 40, 0, 0, 0, 1, 2, 3, 4, 5, 6,
        ];
        let whole = encode(0x85, 2, &[7, 8]).expect("encodes");
        bytes.extend(&whole);
        bytes.extend([0u8; 40]);
        let parsed = parse_all(&bytes);
        assert_eq!(parsed[0], Parsed::Damaged("a frame's CRC does not match"));
        assert_eq!(
            parsed[1],
            Parsed::Frame(Frame {
                frame_type: 0x85,
                sequence: 2,
                payload: vec![7, 8]
            })
        );
        assert!(
            parsed[2..]
                .iter()
                .all(|item| matches!(item, Parsed::Outside(0)))
        );
    }
}

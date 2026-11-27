//! The link's frames (micro/src/link/frames.h): magic `A5 4E`, type, a zero byte, sequence (u32),
//! payload length (u32), payload, CRC-32 of everything before it. All numbers little-endian.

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

/// What one call to [`Parser::push`] found.
#[derive(Debug, PartialEq, Eq)]
pub enum Parsed {
    Frame(Frame),
    /// Bytes outside any frame: the device's log lines and noise.
    Outside(u8),
    /// A frame whose header or CRC is wrong; the device sent it damaged.
    Damaged(&'static str),
}

/// Takes bytes from the device one at a time and gives back what they make.
#[derive(Debug, Default)]
pub struct Parser {
    held: Vec<u8>,
}

impl Parser {
    pub fn push(&mut self, byte: u8) -> Option<Parsed> {
        if self.held.is_empty() && byte != MAGIC[0] {
            return Some(Parsed::Outside(byte));
        }
        if self.held.len() == 1 && byte != MAGIC[1] {
            self.held.clear();
            return Some(Parsed::Outside(byte));
        }
        self.held.push(byte);
        if self.held.len() < HEADER_BYTES {
            return None;
        }
        if self.held.len() == HEADER_BYTES {
            if self.held[3] != 0 {
                self.held.clear();
                return Some(Parsed::Damaged("a frame's reserved byte is not zero"));
            }
            if payload_length(&self.held) > MAX_PAYLOAD {
                self.held.clear();
                return Some(Parsed::Damaged(
                    "a frame's payload is longer than the limit",
                ));
            }
        }
        let payload_size = payload_length(&self.held);
        if self.held.len() < HEADER_BYTES + payload_size + CRC_BYTES {
            return None;
        }
        let bytes = std::mem::take(&mut self.held);
        let covered = HEADER_BYTES + payload_size;
        let crc = u32::from_le_bytes([
            bytes[covered],
            bytes[covered + 1],
            bytes[covered + 2],
            bytes[covered + 3],
        ]);
        if crc32fast::hash(&bytes[..covered]) != crc {
            return Some(Parsed::Damaged("a frame's CRC does not match"));
        }
        Some(Parsed::Frame(Frame {
            frame_type: bytes[2],
            sequence: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            payload: bytes[HEADER_BYTES..covered].to_vec(),
        }))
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
        bytes.iter().filter_map(|byte| parser.push(*byte)).collect()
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
}

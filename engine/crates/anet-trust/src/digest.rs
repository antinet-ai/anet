use crate::errors::DigestError;
use aws_lc_rs::digest::{Context, SHA256, SHA256_OUTPUT_LEN};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::io::{Read, Write};
use std::str::FromStr;

const COPY_BUFFER_BYTES: usize = 1 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Sha256Digest([u8; SHA256_OUTPUT_LEN]);

impl Sha256Digest {
    pub fn of_bytes(bytes: &[u8]) -> Self {
        let digest = aws_lc_rs::digest::digest(&SHA256, bytes);
        Self::from_aws_lc(digest)
    }

    pub(crate) fn from_aws_lc(digest: aws_lc_rs::digest::Digest) -> Self {
        let mut bytes = [0u8; SHA256_OUTPUT_LEN];
        bytes.copy_from_slice(digest.as_ref());
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; SHA256_OUTPUT_LEN] {
        &self.0
    }
}

/// A SHA-256 taken piece by piece, for bytes that arrive over a connection
/// and are written as they come, so the file need not be read again to
/// hash it.
pub struct Sha256Stream {
    context: Context,
    byte_count: u64,
}

impl Sha256Stream {
    pub fn new() -> Self {
        Self {
            context: Context::new(&SHA256),
            byte_count: 0,
        }
    }

    pub fn update(&mut self, piece: &[u8]) {
        self.context.update(piece);
        self.byte_count += piece.len() as u64;
    }

    /// The digest and the number of bytes hashed.
    pub fn finish(self) -> (Sha256Digest, u64) {
        (
            Sha256Digest::from_aws_lc(self.context.finish()),
            self.byte_count,
        )
    }
}

impl Default for Sha256Stream {
    fn default() -> Self {
        Self::new()
    }
}

/// At most `byte_limit` bytes are read, so a file that grows beyond its
/// declared size is caught without reading all of it.
pub(crate) fn copy_and_hash(
    reader: &mut impl Read,
    writer: &mut impl Write,
    byte_limit: u64,
) -> std::io::Result<(Sha256Digest, u64)> {
    let mut context = Context::new(&SHA256);
    let mut limited_reader = reader.take(byte_limit);
    let mut buffer = vec![0u8; COPY_BUFFER_BYTES];
    let mut bytes_copied = 0u64;
    loop {
        let bytes_read = limited_reader.read(&mut buffer)?;
        if bytes_read == 0 {
            break;
        }
        let chunk = &buffer[..bytes_read];
        context.update(chunk);
        writer.write_all(chunk)?;
        bytes_copied += bytes_read as u64;
    }
    Ok((Sha256Digest::from_aws_lc(context.finish()), bytes_copied))
}

impl Sha256Digest {
    /// Hashes everything a reader yields up to `byte_limit` bytes and
    /// returns the digest with the number of bytes read, so a file that is
    /// larger than its declared size is caught without reading all of it.
    pub fn of_reader(reader: &mut impl Read, byte_limit: u64) -> std::io::Result<(Self, u64)> {
        hash_reader(reader, byte_limit)
    }

    /// `of_reader` that also writes every byte it hashes to `writer`, so
    /// the bytes that were checked are the bytes that were copied.
    pub fn copy_from(
        reader: &mut impl Read,
        writer: &mut impl Write,
        byte_limit: u64,
    ) -> std::io::Result<(Self, u64)> {
        copy_and_hash(reader, writer, byte_limit)
    }
}

pub(crate) fn hash_reader(
    reader: &mut impl Read,
    byte_limit: u64,
) -> std::io::Result<(Sha256Digest, u64)> {
    copy_and_hash(reader, &mut std::io::sink(), byte_limit)
}

impl fmt::Display for Sha256Digest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Sha256Digest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Sha256Digest({self})")
    }
}

impl FromStr for Sha256Digest {
    type Err = DigestError;

    /// Accepts only the 64-character lowercase hex form that `Display`
    /// writes, so every digest has exactly one textual spelling.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let invalid = || DigestError::InvalidHex(text.to_string());
        if text.len() != SHA256_OUTPUT_LEN * 2 {
            return Err(invalid());
        }
        let mut bytes = [0u8; SHA256_OUTPUT_LEN];
        let (hex_pairs, _) = text.as_bytes().as_chunks::<2>();
        for (byte, [high_character, low_character]) in bytes.iter_mut().zip(hex_pairs) {
            let high = lowercase_hex_value(*high_character).ok_or_else(invalid)?;
            let low = lowercase_hex_value(*low_character).ok_or_else(invalid)?;
            *byte = (high << 4) | low;
        }
        Ok(Self(bytes))
    }
}

pub fn encode_hex(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push_str(&format!("{byte:02x}"));
    }
    text
}

/// Fills `output` from exactly its length in lowercase hex, the only
/// spelling `encode_hex` writes, and returns `None` for anything else.
pub fn decode_hex(text: &str, output: &mut [u8]) -> Option<()> {
    if text.len() != output.len() * 2 {
        return None;
    }
    let (hex_pairs, _) = text.as_bytes().as_chunks::<2>();
    for (byte, [high_character, low_character]) in output.iter_mut().zip(hex_pairs) {
        let high = lowercase_hex_value(*high_character)?;
        let low = lowercase_hex_value(*low_character)?;
        *byte = (high << 4) | low;
    }
    Some(())
}

fn lowercase_hex_value(character: u8) -> Option<u8> {
    match character {
        b'0'..=b'9' => Some(character - b'0'),
        b'a'..=b'f' => Some(character - b'a' + 10),
        _ => None,
    }
}

impl Serialize for Sha256Digest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Sha256Digest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_digest_round_trips_through_hex() {
        let digest = Sha256Digest::of_bytes(b"abc");
        let hex = digest.to_string();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(hex.parse::<Sha256Digest>().unwrap(), digest);
    }

    #[test]
    fn uppercase_and_short_hex_are_rejected() {
        let uppercase = "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD";
        assert!(uppercase.parse::<Sha256Digest>().is_err());
        assert!("ba78".parse::<Sha256Digest>().is_err());
    }

    #[test]
    fn hashing_stops_at_the_byte_limit() {
        let data = vec![7u8; 100];
        let (_, bytes_read) = hash_reader(&mut data.as_slice(), 40).unwrap();
        assert_eq!(bytes_read, 40);
    }
}

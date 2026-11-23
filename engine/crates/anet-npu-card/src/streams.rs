//! The tensors that cross between the service and the card worker (specs/0088 NPC-5): float32
//! values, little-endian, one binary part per stream, every stream of the model once and in the
//! model's order.

use crate::protocol::StreamDescription;

const FLOAT_BYTES: usize = std::mem::size_of::<f32>();

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum StreamError {
    #[error("{count} tensors were sent for a model with {expected} input streams")]
    WrongCount { count: usize, expected: usize },
    #[error("tensor {position} is named {found:?}, but the model's stream there is {expected:?}")]
    WrongName {
        position: usize,
        found: String,
        expected: String,
    },
    #[error("tensor {name:?} holds {bytes} bytes; the stream takes {elements} float32 values")]
    WrongSize {
        name: String,
        bytes: usize,
        elements: u64,
    },
    #[error("{count} names were sent with {parts} binary parts")]
    PartsUnmatched { count: usize, parts: usize },
}

pub fn encode_f32(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * FLOAT_BYTES);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// The values of a part whose length `check` already matched to its stream.
pub fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<FLOAT_BYTES>();
    chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// Checks that `names` and `parts` give every stream of `streams` once, in its order, with the
/// bytes of one float32 frame.
pub fn check(
    streams: &[StreamDescription],
    names: &[String],
    parts: &[Vec<u8>],
) -> Result<(), StreamError> {
    if names.len() != parts.len() {
        return Err(StreamError::PartsUnmatched {
            count: names.len(),
            parts: parts.len(),
        });
    }
    if names.len() != streams.len() {
        return Err(StreamError::WrongCount {
            count: names.len(),
            expected: streams.len(),
        });
    }
    for (position, ((stream, name), part)) in streams.iter().zip(names).zip(parts).enumerate() {
        if &stream.name != name {
            return Err(StreamError::WrongName {
                position,
                found: name.clone(),
                expected: stream.name.clone(),
            });
        }
        let expected_bytes = stream.elements.checked_mul(FLOAT_BYTES as u64);
        if expected_bytes != Some(part.len() as u64) {
            return Err(StreamError::WrongSize {
                name: name.clone(),
                bytes: part.len(),
                elements: stream.elements,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(name: &str, elements: u64) -> StreamDescription {
        StreamDescription {
            name: name.to_string(),
            shape: vec![elements],
            elements,
            native: "UINT8".to_string(),
        }
    }

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|name| name.to_string()).collect()
    }

    #[test]
    fn values_come_back_as_encoded() {
        let values = [0.0, -1.5, f32::MAX, 3.25];
        assert_eq!(decode_f32(&encode_f32(&values)), values);
    }

    #[test]
    fn matching_tensors_pass() {
        let streams = [stream("a", 2), stream("b", 1)];
        let parts = vec![encode_f32(&[1.0, 2.0]), encode_f32(&[3.0])];
        assert_eq!(check(&streams, &names(&["a", "b"]), &parts), Ok(()));
    }

    #[test]
    fn each_mismatch_is_named() {
        let streams = [stream("a", 2), stream("b", 1)];
        let two = vec![encode_f32(&[1.0, 2.0]), encode_f32(&[3.0])];
        assert_eq!(
            check(&streams, &names(&["a"]), &two[..1]),
            Err(StreamError::WrongCount {
                count: 1,
                expected: 2
            })
        );
        assert_eq!(
            check(&streams, &names(&["b", "a"]), &two),
            Err(StreamError::WrongName {
                position: 0,
                found: "b".to_string(),
                expected: "a".to_string()
            })
        );
        let short = vec![encode_f32(&[1.0]), encode_f32(&[3.0])];
        assert_eq!(
            check(&streams, &names(&["a", "b"]), &short),
            Err(StreamError::WrongSize {
                name: "a".to_string(),
                bytes: 4,
                elements: 2
            })
        );
        assert_eq!(
            check(&streams, &names(&["a", "b"]), &two[..1]),
            Err(StreamError::PartsUnmatched { count: 2, parts: 1 })
        );
    }
}

//! The small GGUF files this crate's tests download.

use crate::{DigestSource, PinnedFile};
use aws_lc_rs::digest::{SHA256, digest};

/// A small GGUF file as a split writer makes one: `split.no`,
/// `split.count`, and on the first part `split.tensors.count`, then
/// tensors of four f32 values each, but no model metadata. One without
/// tensors ends with its metadata, unpadded.
pub(crate) fn gguf(split: Option<(u16, u16, i32)>, tensors: &[&str]) -> Vec<u8> {
    fn string(out: &mut Vec<u8>, text: &str) {
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }
    let mut key_values = Vec::new();
    let mut key_value_count: u64 = 0;
    if let Some((number, count, tensor_count)) = split {
        for (key, value) in [("split.no", number), ("split.count", count)] {
            string(&mut key_values, key);
            key_values.extend_from_slice(&2u32.to_le_bytes());
            key_values.extend_from_slice(&value.to_le_bytes());
            key_value_count += 1;
        }
        if number == 0 {
            string(&mut key_values, "split.tensors.count");
            key_values.extend_from_slice(&5u32.to_le_bytes());
            key_values.extend_from_slice(&tensor_count.to_le_bytes());
            key_value_count += 1;
        }
    }
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&key_value_count.to_le_bytes());
    out.extend_from_slice(&key_values);
    for (index, name) in tensors.iter().enumerate() {
        string(&mut out, name);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(index as u64 * 32).to_le_bytes());
    }
    if tensors.is_empty() {
        return out;
    }
    let data_offset = out.len().div_ceil(32) * 32;
    out.resize(data_offset + tensors.len() * 32, 0);
    out
}

/// `bytes` as the hub would list them.
pub(crate) fn pinned_as(bytes: &[u8]) -> PinnedFile {
    PinnedFile {
        repository: "o/r".to_string(),
        revision: "0".repeat(40),
        file: "m.gguf".to_string(),
        sha256: digest(&SHA256, bytes)
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
        size: bytes.len() as u64,
        licence: None,
        digest_source: DigestSource::Publisher,
    }
}

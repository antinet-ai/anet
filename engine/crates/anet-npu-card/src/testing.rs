//! A file the compiled-model reader takes as a card language model, for tests of the service
//! that run a stub worker in place of the card (specs/0099 SPL-6).

use crate::compiled::{CONFIGURATION_RESOURCE, HEADER_MAGIC, HEADER_V3_BYTES};

/// The configurations the worker and the reader classify by (specs/0096 CVL-2, 0097 CST-2).
pub const TEXT_CONFIGURATION: &str = r#"{"chat_template":"{{ messages }}"}"#;
pub const VISION_CONFIGURATION: &str =
    r#"{"chat_template":"{{ messages }}","image_pad":"<|image_pad|>"}"#;
pub const SPEECH_CONFIGURATION: &str = r#"{"num_mel_bins":80,"task_transcribe_token_id":50359}"#;

fn varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// A version-3 compiled model of `total_bytes` bytes whose only external resource is
/// `configuration`, followed by `filler` bytes up to the size.
pub fn compiled_model_bytes(configuration: &str, total_bytes: usize, filler: u8) -> Vec<u8> {
    let mut entry = Vec::new();
    varint(2 << 3, &mut entry);
    varint(configuration.len() as u64, &mut entry);
    varint(3 << 3 | 2, &mut entry);
    varint(CONFIGURATION_RESOURCE.len() as u64, &mut entry);
    entry.extend_from_slice(CONFIGURATION_RESOURCE.as_bytes());
    let mut proto = Vec::new();
    varint(7 << 3 | 2, &mut proto);
    varint(entry.len() as u64, &mut proto);
    proto.extend_from_slice(&entry);

    let mut file = Vec::with_capacity(total_bytes);
    file.extend_from_slice(&HEADER_MAGIC.to_be_bytes());
    file.extend_from_slice(&3u32.to_be_bytes());
    file.extend_from_slice(&(proto.len() as u32).to_be_bytes());
    file.resize(HEADER_V3_BYTES, 0);
    file.extend_from_slice(&proto);
    file.extend_from_slice(configuration.as_bytes());
    assert!(
        file.len() <= total_bytes,
        "the compiled model is larger than {total_bytes} bytes"
    );
    file.resize(total_bytes, filler);
    file
}

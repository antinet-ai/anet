use super::*;
use std::io::Cursor;
use std::path::PathBuf;

const PADDING: usize = 13;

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

fn length_delimited(field: u64, bytes: &[u8], out: &mut Vec<u8>) {
    varint(field << 3 | 2, out);
    varint(bytes.len() as u64, out);
    out.extend_from_slice(bytes);
}

fn resource_entry(offset: u64, size: u64, name: &str, xxhash: u64) -> Vec<u8> {
    let mut entry = Vec::new();
    varint(1 << 3, &mut entry);
    varint(offset, &mut entry);
    varint(2 << 3, &mut entry);
    varint(size, &mut entry);
    length_delimited(3, name.as_bytes(), &mut entry);
    varint(4 << 3, &mut entry);
    varint(xxhash, &mut entry);
    entry
}

struct Crafted {
    version: u32,
    configuration: Option<Vec<u8>>,
    checksum: Option<u64>,
    offset_past_end: bool,
}

impl Crafted {
    fn with(configuration: &str) -> Self {
        Self {
            version: 3,
            configuration: Some(configuration.as_bytes().to_vec()),
            checksum: None,
            offset_past_end: false,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let tokenizer = b"{\"model\":{}}".to_vec();
        let mut proto = Vec::new();
        // Fields the reader skips: a header message, a fixed64 and a fixed32.
        length_delimited(1, b"network header", &mut proto);
        varint(5 << 3 | 1, &mut proto);
        proto.extend_from_slice(&[0; 8]);
        varint(6 << 3 | 5, &mut proto);
        proto.extend_from_slice(&[0; 4]);
        let mut resources = Vec::new();
        resources.extend_from_slice(&tokenizer);
        length_delimited(
            7,
            &resource_entry(0, tokenizer.len() as u64, "tokenizer.json", 0),
            &mut proto,
        );
        if let Some(configuration) = &self.configuration {
            let offset = if self.offset_past_end {
                1 << 20
            } else {
                resources.len() as u64
            };
            let checksum = self
                .checksum
                .unwrap_or_else(|| twox_hash::XxHash3_64::oneshot(configuration));
            length_delimited(
                7,
                &resource_entry(
                    offset,
                    configuration.len() as u64,
                    CONFIGURATION_RESOURCE,
                    checksum,
                ),
                &mut proto,
            );
            resources.extend_from_slice(configuration);
        }
        let mut file = Vec::new();
        file.extend_from_slice(&HEADER_MAGIC.to_be_bytes());
        file.extend_from_slice(&self.version.to_be_bytes());
        file.extend_from_slice(&(proto.len() as u32).to_be_bytes());
        file.resize(HEADER_V3_BYTES, 0);
        file[PADDING_SIZE_OFFSET..PADDING_SIZE_OFFSET + 4]
            .copy_from_slice(&(PADDING as u32).to_be_bytes());
        file.extend_from_slice(&proto);
        file.extend(std::iter::repeat_n(0, PADDING));
        file.extend_from_slice(&resources);
        file
    }
}

fn kind_of(bytes: &[u8]) -> Result<CompiledKind, CompiledModelError> {
    compiled_kind_from(&mut Cursor::new(bytes), bytes.len() as u64)
}

#[test]
fn the_configuration_names_the_kind() {
    let text = Crafted::with(r#"{"chat_template":"x","eos_token_id":1}"#).bytes();
    assert_eq!(kind_of(&text).unwrap(), CompiledKind::Text);
    let vision = Crafted::with(r#"{"chat_template":"x","image_pad":"<|image_pad|>"}"#).bytes();
    assert_eq!(kind_of(&vision).unwrap(), CompiledKind::Vision);
    let speech = Crafted::with(r#"{"num_mel_bins":80,"task_transcribe_token_id":50359}"#).bytes();
    assert_eq!(kind_of(&speech).unwrap(), CompiledKind::Speech);
    let half_speech = Crafted::with(r#"{"num_mel_bins":80}"#).bytes();
    assert_eq!(kind_of(&half_speech).unwrap(), CompiledKind::Text);
}

#[test]
fn a_wrong_checksum_is_refused() {
    let mut crafted = Crafted::with(r#"{"image_pad":"p"}"#);
    crafted.checksum = Some(0x1234);
    let error = kind_of(&crafted.bytes()).unwrap_err();
    assert!(
        matches!(error, CompiledModelError::Configuration(_)),
        "{error}"
    );
    assert!(error.to_string().contains("checksum"), "{error}");
}

#[test]
fn a_configuration_past_the_end_is_refused() {
    let mut crafted = Crafted::with(r#"{"image_pad":"p"}"#);
    crafted.offset_past_end = true;
    let error = kind_of(&crafted.bytes()).unwrap_err();
    assert!(error.to_string().contains("beyond the end"), "{error}");
}

#[test]
fn a_model_without_a_configuration_is_refused() {
    let crafted = Crafted {
        version: 3,
        configuration: None,
        checksum: None,
        offset_past_end: false,
    };
    assert!(matches!(
        kind_of(&crafted.bytes()),
        Err(CompiledModelError::NoConfiguration)
    ));
}

#[test]
fn older_headers_junk_and_malformed_configurations_are_refused() {
    let mut old = Crafted::with("{}");
    old.version = 2;
    assert!(matches!(
        kind_of(&old.bytes()),
        Err(CompiledModelError::Header(_))
    ));
    assert!(matches!(
        kind_of(b"not a model"),
        Err(CompiledModelError::Header(_))
    ));
    assert!(matches!(
        kind_of(&Crafted::with("[1, 2]").bytes()),
        Err(CompiledModelError::Configuration(_))
    ));
    assert!(matches!(
        kind_of(&Crafted::with("{not json").bytes()),
        Err(CompiledModelError::Configuration(_))
    ));
}

#[test]
fn a_cut_description_or_an_oversized_one_is_refused() {
    let bytes = Crafted::with("{}").bytes();
    assert!(kind_of(&bytes[..HEADER_V3_BYTES + 5]).is_err());
    let mut oversized = bytes.clone();
    oversized[8..12].copy_from_slice(&(MAX_PROTO_BYTES as u32 + 1).to_be_bytes());
    let error = kind_of(&oversized).unwrap_err();
    assert!(error.to_string().contains("above"), "{error}");
    let mut overlong_varint = bytes[..HEADER_V3_BYTES].to_vec();
    overlong_varint[8..12].copy_from_slice(&11u32.to_be_bytes());
    overlong_varint.extend_from_slice(&[0xff; 11]);
    assert!(matches!(
        kind_of(&overlong_varint),
        Err(CompiledModelError::Description(_))
    ));
}

#[test]
fn the_test_support_files_are_classified_by_their_configuration() {
    use crate::testing::{
        SPEECH_CONFIGURATION, TEXT_CONFIGURATION, VISION_CONFIGURATION, compiled_model_bytes,
    };
    for (configuration, kind) in [
        (TEXT_CONFIGURATION, CompiledKind::Text),
        (VISION_CONFIGURATION, CompiledKind::Vision),
        (SPEECH_CONFIGURATION, CompiledKind::Speech),
    ] {
        let bytes = compiled_model_bytes(configuration, 4096, 0x5a);
        assert_eq!(bytes.len(), 4096);
        assert_eq!(kind_of(&bytes).unwrap(), kind);
    }
}

/// The vendor's Llama 3.2 1B, Qwen2-VL-2B and Whisper-Base for the Hailo-10H (specs/0092,
/// 0096, 0097).
#[test]
#[ignore = "needs the card test models in models/test/npu-card"]
fn the_card_test_models_are_classified_as_the_worker_classifies_them() {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../models/test/npu-card");
    for (file, kind) in [
        ("Llama3.2-1B-Instruct-card-10.hef", CompiledKind::Text),
        ("Qwen2-VL-2B-Instruct-card-10.hef", CompiledKind::Vision),
        ("Whisper-Base-card-10.hef", CompiledKind::Speech),
    ] {
        assert_eq!(compiled_kind(&models.join(file)).unwrap(), kind, "{file}");
    }
    assert!(matches!(
        compiled_kind(&models.join("resnet_v1_18-card-10.hef")),
        Err(CompiledModelError::NoConfiguration)
    ));
    assert!(matches!(
        compiled_kind(&models.join("resnet_v1_18-card-8.hef")),
        Err(CompiledModelError::Header(_))
    ));
}

/// Writes the fuzz seeds when asked. Run with
/// `ANET_NPU_CARD_WRITE_SEEDS=1 cargo test -p anet-npu-card write_fuzz_seeds`.
#[test]
fn write_fuzz_seeds() {
    use crate::testing::{
        SPEECH_CONFIGURATION, TEXT_CONFIGURATION, VISION_CONFIGURATION, compiled_model_bytes,
    };
    if std::env::var_os("ANET_NPU_CARD_WRITE_SEEDS").is_none() {
        return;
    }
    let seeds = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/compiled_kind");
    for (name, configuration) in [
        ("text.hef", TEXT_CONFIGURATION),
        ("vision.hef", VISION_CONFIGURATION),
        ("speech.hef", SPEECH_CONFIGURATION),
    ] {
        std::fs::write(
            seeds.join(name),
            compiled_model_bytes(configuration, 4096, 0),
        )
        .unwrap();
    }
}

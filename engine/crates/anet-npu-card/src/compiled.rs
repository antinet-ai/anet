//! What a model compiled for the card takes, read from its file without the runtime
//! (specs/0099 SPL-6): the header, the top-level external-resource list of its protocol buffer,
//! and the embedded `hailo-config.json`, classified by the keys the worker classifies it by
//! (specs/0096 CVL-2, specs/0097 CST-2). The worker stays the authority when the model loads.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub(crate) const HEADER_MAGIC: u32 = 0x0148_4546;
const HEADER_VERSION_3: u32 = 3;
/// Magic, version and protocol-buffer size, then the version-3 fields: two 64-bit checksums
/// around the code size, the padding size, and two 64-bit sizes.
pub(crate) const HEADER_V3_BYTES: usize = 56;
const PADDING_SIZE_OFFSET: usize = 28;
const MAX_PROTO_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CONFIGURATION_BYTES: u64 = 1024 * 1024;
pub(crate) const CONFIGURATION_RESOURCE: &str = "hailo-config.json";
const EXTERNAL_RESOURCES_FIELD: u64 = 7;

/// The kind of language model a compiled model's configuration names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompiledKind {
    Text,
    Vision,
    Speech,
}

#[derive(Debug, thiserror::Error)]
pub enum CompiledModelError {
    #[error("the compiled model cannot be read: {0}")]
    Io(#[from] std::io::Error),
    #[error("the file is not a compiled model of header version 3 or later: {0}")]
    Header(String),
    #[error("the compiled model's description is malformed: {0}")]
    Description(String),
    #[error("the compiled model carries no {CONFIGURATION_RESOURCE}, which a language model holds")]
    NoConfiguration,
    #[error("the compiled model's {CONFIGURATION_RESOURCE} is malformed: {0}")]
    Configuration(String),
}

struct ExternalResource {
    offset: u64,
    size: u64,
    name: Vec<u8>,
    xxhash: u64,
}

/// The kind of language model the compiled model at `path` holds.
pub fn compiled_kind(path: &Path) -> Result<CompiledKind, CompiledModelError> {
    let mut file = File::open(path)?;
    let file_bytes = file.metadata()?.len();
    compiled_kind_from(&mut file, file_bytes)
}

/// The kind of language model a compiled model of `file_bytes` bytes holds, read from `file`.
pub fn compiled_kind_from<R: Read + Seek>(
    file: &mut R,
    file_bytes: u64,
) -> Result<CompiledKind, CompiledModelError> {
    let mut header = [0u8; HEADER_V3_BYTES];
    file.read_exact(&mut header)
        .map_err(|error| CompiledModelError::Header(error.to_string()))?;
    let magic = be_u32(&header, 0);
    let version = be_u32(&header, 4);
    if magic != HEADER_MAGIC || version < HEADER_VERSION_3 {
        return Err(CompiledModelError::Header(format!(
            "magic {magic:#010x}, version {version}"
        )));
    }
    let proto_bytes = u64::from(be_u32(&header, 8));
    let padding_bytes = u64::from(be_u32(&header, PADDING_SIZE_OFFSET));
    if proto_bytes > MAX_PROTO_BYTES {
        return Err(CompiledModelError::Header(format!(
            "its description is {proto_bytes} bytes, above {MAX_PROTO_BYTES}"
        )));
    }
    let mut proto = vec![0u8; proto_bytes as usize];
    file.read_exact(&mut proto)
        .map_err(|error| CompiledModelError::Header(error.to_string()))?;
    let resources_start = HEADER_V3_BYTES as u64 + proto_bytes + padding_bytes;
    let configuration = external_resources(&proto)?
        .into_iter()
        .find(|resource| resource.name == CONFIGURATION_RESOURCE.as_bytes())
        .ok_or(CompiledModelError::NoConfiguration)?;
    let text = read_resource(file, file_bytes, resources_start, &configuration)?;
    classify(&text)
}

fn read_resource<R: Read + Seek>(
    file: &mut R,
    file_bytes: u64,
    resources_start: u64,
    resource: &ExternalResource,
) -> Result<Vec<u8>, CompiledModelError> {
    if resource.size > MAX_CONFIGURATION_BYTES {
        return Err(CompiledModelError::Configuration(format!(
            "it is {} bytes, above {MAX_CONFIGURATION_BYTES}",
            resource.size
        )));
    }
    let start = resources_start
        .checked_add(resource.offset)
        .filter(|start| {
            start
                .checked_add(resource.size)
                .is_some_and(|end| end <= file_bytes)
        })
        .ok_or_else(|| {
            CompiledModelError::Configuration("it lies beyond the end of the file".to_owned())
        })?;
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = vec![0u8; resource.size as usize];
    file.read_exact(&mut bytes)?;
    if resource.xxhash != 0 {
        let found = twox_hash::XxHash3_64::oneshot(&bytes);
        if found != resource.xxhash {
            return Err(CompiledModelError::Configuration(format!(
                "its checksum is {found:#018x}, not the stated {:#018x}",
                resource.xxhash
            )));
        }
    }
    Ok(bytes)
}

fn classify(configuration: &[u8]) -> Result<CompiledKind, CompiledModelError> {
    let value: serde_json::Value = serde_json::from_slice(configuration)
        .map_err(|error| CompiledModelError::Configuration(error.to_string()))?;
    let object = value
        .as_object()
        .ok_or_else(|| CompiledModelError::Configuration("it is not a JSON object".to_owned()))?;
    if object.contains_key("num_mel_bins") && object.contains_key("task_transcribe_token_id") {
        return Ok(CompiledKind::Speech);
    }
    if object.contains_key("image_pad") {
        return Ok(CompiledKind::Vision);
    }
    Ok(CompiledKind::Text)
}

fn be_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// The protocol buffer's top-level field 7, each entry decoded; every other field is skipped by
/// its wire type without being decoded.
fn external_resources(proto: &[u8]) -> Result<Vec<ExternalResource>, CompiledModelError> {
    let mut resources = Vec::new();
    let mut reader = WireReader::new(proto);
    while let Some((field, value)) = reader.next_field()? {
        if field == EXTERNAL_RESOURCES_FIELD {
            let WireValue::Bytes(entry) = value else {
                return Err(description("an external resource is not a message"));
            };
            resources.push(external_resource(entry)?);
        }
    }
    Ok(resources)
}

fn external_resource(entry: &[u8]) -> Result<ExternalResource, CompiledModelError> {
    let mut resource = ExternalResource {
        offset: 0,
        size: 0,
        name: Vec::new(),
        xxhash: 0,
    };
    let mut reader = WireReader::new(entry);
    while let Some((field, value)) = reader.next_field()? {
        match (field, value) {
            (1, WireValue::Varint(offset)) => resource.offset = offset,
            (2, WireValue::Varint(size)) => resource.size = size,
            (3, WireValue::Bytes(name)) => resource.name = name.to_vec(),
            (4, WireValue::Varint(xxhash)) => resource.xxhash = xxhash,
            (1..=4, _) => {
                return Err(description(&format!(
                    "field {field} of an external resource has the wrong wire type"
                )));
            }
            _ => {}
        }
    }
    Ok(resource)
}

fn description(what: &str) -> CompiledModelError {
    CompiledModelError::Description(what.to_owned())
}

enum WireValue<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed,
}

struct WireReader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> WireReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn next_field(&mut self) -> Result<Option<(u64, WireValue<'a>)>, CompiledModelError> {
        if self.at == self.bytes.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = key >> 3;
        let value = match key & 0x7 {
            0 => WireValue::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                WireValue::Fixed
            }
            2 => {
                let length = usize::try_from(self.varint()?)
                    .map_err(|_| description("a length does not fit in memory"))?;
                WireValue::Bytes(self.take(length)?)
            }
            5 => {
                self.take(4)?;
                WireValue::Fixed
            }
            wire_type => return Err(description(&format!("wire type {wire_type} is not read"))),
        };
        Ok(Some((field, value)))
    }

    fn varint(&mut self) -> Result<u64, CompiledModelError> {
        let mut value: u64 = 0;
        for shift in (0..64).step_by(7) {
            let byte = *self
                .bytes
                .get(self.at)
                .ok_or_else(|| description("a number runs past the end"))?;
            self.at += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(description("a number is longer than ten bytes"))
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], CompiledModelError> {
        let end = self
            .at
            .checked_add(length)
            .filter(|end| *end <= self.bytes.len())
            .ok_or_else(|| description("a field runs past the end"))?;
        let taken = &self.bytes[self.at..end];
        self.at = end;
        Ok(taken)
    }
}

#[cfg(test)]
#[path = "compiled_tests.rs"]
mod tests;

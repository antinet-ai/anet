//! The records the device answers with (micro/src/link/service.h), decoded strictly: a record that
//! is short, long or out of range is refused, never filled in.

use serde::Serialize;

use crate::LinkError;

/// Precision and output type codes: the micro tier's tensor types, and 64 for a 64-bit tree model.
pub fn type_name(code: u8) -> &'static str {
    match code {
        1 => "f32",
        2 => "i32",
        3 => "u8",
        4 => "i64",
        5 => "bool",
        6 => "i16",
        7 => "i8",
        8 => "f16",
        64 => "f64",
        _ => "other",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SlotInfo {
    pub state: &'static str,
    pub kind: &'static str,
    pub size: u32,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Info {
    pub target: String,
    pub kernels: String,
    pub firmware: String,
    pub reset_reason: u32,
    pub reset_by_watchdog: bool,
    pub active_slot: Option<u8>,
    pub serving: bool,
    pub slots: Vec<SlotInfo>,
    pub internal_arena_bytes: u32,
    pub external_arena_bytes: u32,
    pub largest_chunk: u32,
    pub device_key: String,
    /// What version 5 adds; absent from boards flashed before specs/0133.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub operators: Option<OperatorInfo>,
}

/// The board's frames, arena and operator list, from information record version 5.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OperatorInfo {
    pub largest_payload: u32,
    pub arena_bytes: u32,
    /// The operator list's name, `all` for a board built with every operator.
    pub list: String,
    pub list_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LoadRecord {
    pub target: String,
    pub kernels: String,
    pub slot: u8,
    pub kind: &'static str,
    pub precision: &'static str,
    pub arena: &'static str,
    pub model_sha256: String,
    pub arena_bytes: u32,
    pub load_microseconds: u32,
    pub model_bytes: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Output {
    pub element: &'static str,
    #[serde(skip)]
    pub bytes: Vec<u8>,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Answer {
    pub target: String,
    pub kernels: String,
    pub model_sha256: String,
    pub slot: u8,
    pub precision: &'static str,
    pub microseconds: u32,
    pub outputs: Vec<Output>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceError {
    pub code: u16,
    pub next_sequence: u32,
    pub message: String,
}

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], LinkError> {
        let end = self
            .at
            .checked_add(count)
            .filter(|end| *end <= self.bytes.len())
            .ok_or(LinkError::Record("a record ends early"))?;
        let taken = &self.bytes[self.at..end];
        self.at = end;
        Ok(taken)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, LinkError> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn u16(&mut self) -> Result<u16, LinkError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    pub(crate) fn u32(&mut self) -> Result<u32, LinkError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub(crate) fn name(&mut self) -> Result<String, LinkError> {
        let length = usize::from(self.u8()?);
        String::from_utf8(self.take(length)?.to_vec())
            .map_err(|_| LinkError::Record("a name is not UTF-8"))
    }

    pub(crate) fn hex(&mut self, count: usize) -> Result<String, LinkError> {
        Ok(self
            .take(count)?
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect())
    }

    pub(crate) fn finish(&self) -> Result<(), LinkError> {
        if self.at == self.bytes.len() {
            Ok(())
        } else {
            Err(LinkError::Record("a record has bytes after its end"))
        }
    }
}

fn kind_name(kind: u8) -> Result<&'static str, LinkError> {
    match kind {
        0 => Ok("runtime"),
        1 => Ok("trees"),
        2 => Ok("chat"),
        _ => Err(LinkError::Record("an unknown model kind")),
    }
}

/// The decision firmware's first information record, and version 5, which adds the largest
/// request payload, the arena and the operator list (specs/0133 BDG-7).
pub const DECISION_INFO_VERSION_ONE: u16 = 1;
pub const DECISION_INFO_VERSION: u16 = 5;

pub fn decode_info(payload: &[u8]) -> Result<Info, LinkError> {
    let mut reader = Reader::new(payload);
    let version = reader.u16()?;
    if version != DECISION_INFO_VERSION_ONE && version != DECISION_INFO_VERSION {
        return Err(LinkError::Record(
            "an information record of another version",
        ));
    }
    let target = reader.name()?;
    let kernels = reader.name()?;
    let firmware = reader.name()?;
    let reset_reason = reader.u32()?;
    let reset_by_watchdog = reader.u8()? == 1;
    let active = reader.u8()?;
    let serving = reader.u8()? == 1;
    let mut slots = Vec::new();
    for _ in 0..2 {
        let state = match reader.u8()? {
            0 => "empty",
            1 => "verified",
            2 => "refused",
            3 => "not checked",
            _ => return Err(LinkError::Record("an unknown slot state")),
        };
        let kind = kind_name(reader.u8()?)?;
        slots.push(SlotInfo {
            state,
            kind,
            size: reader.u32()?,
            sha256: reader.hex(32)?,
        });
    }
    let info = Info {
        target,
        kernels,
        firmware,
        reset_reason,
        reset_by_watchdog,
        active_slot: (active != 0xFF).then_some(active),
        serving,
        slots,
        internal_arena_bytes: reader.u32()?,
        external_arena_bytes: reader.u32()?,
        largest_chunk: reader.u32()?,
        device_key: reader.hex(32)?,
        operators: None,
    };
    let info = if version == DECISION_INFO_VERSION {
        Info {
            operators: Some(OperatorInfo {
                largest_payload: reader.u32()?,
                arena_bytes: reader.u32()?,
                list: reader.name()?,
                list_sha256: reader.hex(32)?,
            }),
            ..info
        }
    } else {
        info
    };
    reader.finish()?;
    Ok(info)
}

pub fn decode_load(payload: &[u8]) -> Result<LoadRecord, LinkError> {
    let mut reader = Reader::new(payload);
    let target = reader.name()?;
    let kernels = reader.name()?;
    let slot = reader.u8()?;
    let kind = kind_name(reader.u8()?)?;
    let precision = type_name(reader.u8()?);
    let arena = match reader.u8()? {
        0 => "internal",
        1 => "external",
        2 => "none",
        _ => return Err(LinkError::Record("an unknown arena")),
    };
    let record = LoadRecord {
        target,
        kernels,
        slot,
        kind,
        precision,
        arena,
        model_sha256: reader.hex(32)?,
        arena_bytes: reader.u32()?,
        load_microseconds: reader.u32()?,
        model_bytes: reader.u32()?,
    };
    reader.finish()?;
    Ok(record)
}

fn values_of(element: u8, bytes: &[u8]) -> Vec<f64> {
    match element {
        1 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f64::from(f32::from_le_bytes(*chunk)))
            .collect(),
        64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| f64::from_le_bytes(*chunk))
            .collect(),
        7 => bytes.iter().map(|byte| f64::from(*byte as i8)).collect(),
        3 => bytes.iter().map(|byte| f64::from(*byte)).collect(),
        2 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f64::from(i32::from_le_bytes(*chunk)))
            .collect(),
        6 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| f64::from(i16::from_le_bytes(*chunk)))
            .collect(),
        _ => Vec::new(),
    }
}

pub fn decode_answer(payload: &[u8]) -> Result<Answer, LinkError> {
    let mut reader = Reader::new(payload);
    let target = reader.name()?;
    let kernels = reader.name()?;
    let model_sha256 = reader.hex(32)?;
    let slot = reader.u8()?;
    let precision = type_name(reader.u8()?);
    let microseconds = reader.u32()?;
    let count = reader.u32()?;
    let mut outputs = Vec::new();
    for _ in 0..count {
        let element = reader.u8()?;
        let size = reader.u32()? as usize;
        let bytes = reader.take(size)?.to_vec();
        outputs.push(Output {
            element: type_name(element),
            values: values_of(element, &bytes),
            bytes,
        });
    }
    reader.finish()?;
    Ok(Answer {
        target,
        kernels,
        model_sha256,
        slot,
        precision,
        microseconds,
        outputs,
    })
}

pub fn decode_error(payload: &[u8]) -> Result<DeviceError, LinkError> {
    let mut reader = Reader::new(payload);
    let error = DeviceError {
        code: reader.u16()?,
        next_sequence: reader.u32()?,
        message: reader.name()?,
    };
    reader.finish()?;
    Ok(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(bytes: &mut Vec<u8>, text: &str) {
        bytes.push(text.len() as u8);
        bytes.extend_from_slice(text.as_bytes());
    }

    #[test]
    fn an_answer_decodes_and_a_short_one_is_refused() {
        let mut bytes = Vec::new();
        name(&mut bytes, "esp32s3");
        name(&mut bytes, "esp_nn");
        bytes.extend([0xAB; 32]);
        bytes.extend([1, 7]);
        bytes.extend(250u32.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.push(7);
        bytes.extend(2u32.to_le_bytes());
        bytes.extend([0x8D, 0x71]);
        let answer = decode_answer(&bytes).expect("decodes");
        assert_eq!(answer.target, "esp32s3");
        assert_eq!(answer.precision, "i8");
        assert_eq!(answer.outputs[0].values, vec![-115.0, 113.0]);
        assert!(decode_answer(&bytes[..bytes.len() - 1]).is_err());
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(decode_answer(&longer).is_err());
    }

    #[test]
    fn an_error_names_the_next_sequence() {
        let mut bytes = 2u16.to_le_bytes().to_vec();
        bytes.extend(42u32.to_le_bytes());
        name(&mut bytes, "the request is out of sequence");
        let error = decode_error(&bytes).expect("decodes");
        assert_eq!((error.code, error.next_sequence), (2, 42));
    }
}

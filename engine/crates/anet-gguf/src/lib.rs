//! The header of a GGUF file: its metadata key-values and the name,
//! dimensions, type and offset of every tensor, read without touching the
//! tensor data (specs/0022, MEM-1). Every length and count the file states
//! is checked against what is left of the file before anything is
//! allocated for it, and the tensor table must be packed and aligned the
//! way the runtime's own reader (`anet/src/gguf.cpp`) demands, so a header
//! this crate accepts is one the runtime accepts too.

pub mod describe;
pub mod experts;
pub mod split;
pub mod types;

pub use describe::ModelDescription;
pub use types::{ALL_TYPES, TensorType};

use std::collections::BTreeMap;
use std::io::{self, Read};
use std::path::Path;

pub const MAGIC: [u8; 4] = *b"GGUF";
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// `ANET_MAX_DIMS`.
pub const MAX_DIMENSIONS: u32 = 4;
/// `ANET_MAX_NAME`: a tensor name must be shorter than this.
pub const MAX_TENSOR_NAME_BYTES: u64 = 64;
/// The bytes a key-value needs at the least: a key length, one byte of
/// key, a value type and one byte of value.
const MIN_KEY_VALUE_BYTES: u64 = 8 + 1 + 4 + 1;
/// The bytes a tensor info needs at the least: a name length, one byte of
/// name, a dimension count, one dimension, a type and an offset.
const MIN_TENSOR_INFO_BYTES: u64 = 8 + 1 + 4 + 8 + 4 + 8;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("Failed to read the file: {0}")]
    Io(#[from] io::Error),
    #[error("The file does not start with the GGUF magic (found {0:?})")]
    BadMagic([u8; 4]),
    #[error("GGUF version {0} is not supported (versions 2 and 3 are)")]
    UnsupportedVersion(u32),
    #[error("The header is truncated: {what} needs {needed} bytes but {remaining} remain")]
    Truncated {
        what: &'static str,
        needed: u64,
        remaining: u64,
    },
    #[error("The header states {count} {what}, more than the {max} the remaining bytes could hold")]
    CountTooLarge {
        what: &'static str,
        count: u64,
        max: u64,
    },
    #[error("{what} is not valid UTF-8")]
    InvalidUtf8 { what: &'static str },
    #[error("Metadata value type {0} is not a GGUF value type")]
    InvalidValueType(u32),
    #[error("Metadata key {0:?} is an array of arrays, which GGUF readers do not support")]
    NestedArray(String),
    #[error("Metadata key {0:?} appears twice")]
    DuplicateKey(String),
    #[error("Tensor {0:?} appears twice")]
    DuplicateTensor(String),
    #[error("A tensor name is {length} bytes long; the limit is {MAX_TENSOR_NAME_BYTES} exclusive")]
    TensorNameTooLong { length: u64 },
    #[error("Tensor {name:?} has {count} dimensions; between 1 and {MAX_DIMENSIONS} are allowed")]
    BadDimensionCount { name: String, count: u32 },
    #[error("Tensor {name:?} has a zero dimension")]
    ZeroDimension { name: String },
    #[error("Tensor {name:?} has type id {anet_type}, which anet cannot read")]
    UnknownTensorType { name: String, anet_type: u32 },
    #[error("A row of {ne0} {anet_type} values is not whole blocks of {block_size}")]
    RowNotWholeBlocks {
        anet_type: &'static str,
        ne0: u64,
        block_size: u64,
    },
    #[error("A tensor size overflows 64 bits")]
    SizeOverflow,
    #[error("Tensor {name:?} is at offset {offset} but the previous tensors end at {expected}")]
    BadOffset {
        name: String,
        offset: u64,
        expected: u64,
    },
    #[error("The tensor data needs {needed} bytes but the file has {file_length}")]
    DataBeyondFile { needed: u64, file_length: u64 },
    #[error("general.alignment is {0}; it must be a power of two")]
    BadAlignment(u64),
    #[error("Metadata key {key:?} is {found}, not {expected}")]
    WrongKeyType {
        key: String,
        expected: &'static str,
        found: &'static str,
    },
    #[error("Metadata key {0:?} is missing")]
    MissingKey(String),
    #[error("Metadata key {key:?} holds {value}, where a count cannot be negative")]
    NegativeValue { key: String, value: i64 },
    #[error("Metadata key {key:?} is an array of {found} values, not {expected}")]
    WrongArrayLength {
        key: String,
        expected: u64,
        found: u64,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(MetadataArray),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub enum MetadataArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
}

impl MetadataValue {
    pub fn type_name(&self) -> &'static str {
        match self {
            MetadataValue::U8(_) => "u8",
            MetadataValue::I8(_) => "i8",
            MetadataValue::U16(_) => "u16",
            MetadataValue::I16(_) => "i16",
            MetadataValue::U32(_) => "u32",
            MetadataValue::I32(_) => "i32",
            MetadataValue::F32(_) => "f32",
            MetadataValue::Bool(_) => "bool",
            MetadataValue::String(_) => "string",
            MetadataValue::Array(array) => array.type_name(),
            MetadataValue::U64(_) => "u64",
            MetadataValue::I64(_) => "i64",
            MetadataValue::F64(_) => "f64",
        }
    }
}

impl MetadataArray {
    pub fn type_name(&self) -> &'static str {
        match self {
            MetadataArray::U8(_) => "array of u8",
            MetadataArray::I8(_) => "array of i8",
            MetadataArray::U16(_) => "array of u16",
            MetadataArray::I16(_) => "array of i16",
            MetadataArray::U32(_) => "array of u32",
            MetadataArray::I32(_) => "array of i32",
            MetadataArray::F32(_) => "array of f32",
            MetadataArray::Bool(_) => "array of bool",
            MetadataArray::String(_) => "array of string",
            MetadataArray::U64(_) => "array of u64",
            MetadataArray::I64(_) => "array of i64",
            MetadataArray::F64(_) => "array of f64",
        }
    }

    pub fn len(&self) -> u64 {
        let length = match self {
            MetadataArray::U8(values) => values.len(),
            MetadataArray::I8(values) => values.len(),
            MetadataArray::U16(values) => values.len(),
            MetadataArray::I16(values) => values.len(),
            MetadataArray::U32(values) => values.len(),
            MetadataArray::I32(values) => values.len(),
            MetadataArray::F32(values) => values.len(),
            MetadataArray::Bool(values) => values.len(),
            MetadataArray::String(values) => values.len(),
            MetadataArray::U64(values) => values.len(),
            MetadataArray::I64(values) => values.len(),
            MetadataArray::F64(values) => values.len(),
        };
        length as u64
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One tensor as the header lists it. The dimensions are in anet's order:
/// `dims[0]` is the row length (`ne[0]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub anet_type: TensorType,
    /// From the start of the data section.
    pub offset: u64,
    /// `anet_nbytes` of the tensor.
    pub bytes: u64,
}

impl TensorInfo {
    /// The dimension `index`, or 1 past the stored dimensions, as anet
    /// stores `ne`.
    pub fn ne(&self, index: usize) -> u64 {
        self.dims.get(index).copied().unwrap_or(1)
    }

    /// `anet_n_dims`: the stored dimensions without trailing ones.
    pub fn rank(&self) -> usize {
        self.dims
            .iter()
            .rposition(|dimension| *dimension != 1)
            .map_or(1, |position| position + 1)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GgufHeader {
    pub version: u32,
    pub alignment: u64,
    pub metadata: BTreeMap<String, MetadataValue>,
    /// In file order, packed from offset 0 of the data section.
    pub tensors: Vec<TensorInfo>,
    /// Where the data section starts in the file.
    pub data_offset: u64,
    /// The bytes of the data section.
    pub data_size: u64,
}

impl GgufHeader {
    pub fn get(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.get(key)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    pub fn string(&self, key: &str) -> Result<Option<&str>, GgufError> {
        match self.metadata.get(key) {
            None => Ok(None),
            Some(MetadataValue::String(value)) => Ok(Some(value)),
            Some(other) => Err(wrong_type(key, "string", other)),
        }
    }

    pub fn u32(&self, key: &str) -> Result<Option<u32>, GgufError> {
        match self.metadata.get(key) {
            None => Ok(None),
            Some(MetadataValue::U32(value)) => Ok(Some(*value)),
            Some(other) => Err(wrong_type(key, "u32", other)),
        }
    }

    pub fn bool(&self, key: &str) -> Result<Option<bool>, GgufError> {
        match self.metadata.get(key) {
            None => Ok(None),
            Some(MetadataValue::Bool(value)) => Ok(Some(*value)),
            Some(other) => Err(wrong_type(key, "bool", other)),
        }
    }

    /// A key the runtime reads with `get_key_or_arr`: one u32 for every
    /// layer, or an array of exactly `count` u32 or i32 values, both of
    /// which its loader takes (`get_arr`). A negative i32, which the loader
    /// would read as a count above two billion, is refused.
    pub fn u32_per_layer(&self, key: &str, count: u32) -> Result<Option<Vec<u32>>, GgufError> {
        let check_length = |found: usize| {
            if found as u64 != u64::from(count) {
                return Err(GgufError::WrongArrayLength {
                    key: key.to_string(),
                    expected: u64::from(count),
                    found: found as u64,
                });
            }
            Ok(())
        };
        match self.metadata.get(key) {
            None => Ok(None),
            Some(MetadataValue::U32(value)) => Ok(Some(vec![*value; count as usize])),
            Some(MetadataValue::Array(MetadataArray::U32(values))) => {
                check_length(values.len())?;
                Ok(Some(values.clone()))
            }
            Some(MetadataValue::Array(MetadataArray::I32(values))) => {
                check_length(values.len())?;
                values
                    .iter()
                    .map(|value| {
                        u32::try_from(*value).map_err(|_| GgufError::NegativeValue {
                            key: key.to_string(),
                            value: i64::from(*value),
                        })
                    })
                    .collect::<Result<Vec<u32>, GgufError>>()
                    .map(Some)
            }
            Some(other) => Err(wrong_type(key, "u32 or an array of u32", other)),
        }
    }

    /// The same rule for a per-layer boolean, for which the loader takes
    /// numbers too: every one but 0 is true.
    pub fn bool_per_layer(&self, key: &str, count: u32) -> Result<Option<Vec<bool>>, GgufError> {
        match self.metadata.get(key) {
            None => Ok(None),
            Some(MetadataValue::Bool(value)) => Ok(Some(vec![*value; count as usize])),
            Some(MetadataValue::U32(value)) => Ok(Some(vec![*value != 0; count as usize])),
            Some(MetadataValue::Array(array)) => {
                let values: Vec<bool> = match array {
                    MetadataArray::Bool(values) => values.clone(),
                    MetadataArray::U32(values) => values.iter().map(|value| *value != 0).collect(),
                    MetadataArray::I32(values) => values.iter().map(|value| *value != 0).collect(),
                    _ => {
                        return Err(GgufError::WrongKeyType {
                            key: key.to_string(),
                            expected: "an array of bool, u32 or i32",
                            found: "an array of another type",
                        });
                    }
                };
                if values.len() as u64 != u64::from(count) {
                    return Err(GgufError::WrongArrayLength {
                        key: key.to_string(),
                        expected: u64::from(count),
                        found: values.len() as u64,
                    });
                }
                Ok(Some(values))
            }
            Some(other) => Err(wrong_type(key, "bool, u32 or an array of them", other)),
        }
    }

    pub fn array_len(&self, key: &str) -> Result<Option<u64>, GgufError> {
        match self.metadata.get(key) {
            None => Ok(None),
            Some(MetadataValue::Array(array)) => Ok(Some(array.len())),
            Some(other) => Err(wrong_type(key, "an array", other)),
        }
    }
}

fn wrong_type(key: &str, expected: &'static str, found: &MetadataValue) -> GgufError {
    GgufError::WrongKeyType {
        key: key.to_string(),
        expected,
        found: found.type_name(),
    }
}

/// Reads the header of the file at `path`. Only the header is read; the
/// data section is checked to fit the file's length.
pub fn read(path: &Path) -> Result<GgufHeader, GgufError> {
    let file = std::fs::File::open(path)?;
    read_file(&file)
}

/// Reads the header through an open handle, from the start of the file,
/// for a caller that verified the file through that handle and must not
/// open its path again.
pub fn read_file(file: &std::fs::File) -> Result<GgufHeader, GgufError> {
    use std::io::Seek;
    let length = file.metadata()?.len();
    let mut reader = io::BufReader::new(file);
    reader.seek(io::SeekFrom::Start(0))?;
    Parser::new(reader, length).header()
}

/// Reads the header from `reader`, positioned at the start of a file of
/// `length` bytes, for a caller that reads the file through a checking
/// reader rather than a plain handle (specs/0137, CVL-2).
pub fn read_reader(reader: impl Read, length: u64) -> Result<GgufHeader, GgufError> {
    Parser::new(io::BufReader::new(reader), length).header()
}

/// Parses a header from bytes, which must be the whole file (or the whole
/// input, for the fuzz target): the tensor data is checked against the
/// length of `bytes`.
pub fn parse(bytes: &[u8]) -> Result<GgufHeader, GgufError> {
    Parser::new(bytes, bytes.len() as u64).header()
}

struct Parser<R: Read> {
    reader: R,
    remaining: u64,
    consumed: u64,
}

impl<R: Read> Parser<R> {
    fn new(reader: R, length: u64) -> Self {
        Parser {
            reader,
            remaining: length,
            consumed: 0,
        }
    }

    fn require(&self, what: &'static str, needed: u64) -> Result<(), GgufError> {
        if needed > self.remaining {
            return Err(GgufError::Truncated {
                what,
                needed,
                remaining: self.remaining,
            });
        }
        Ok(())
    }

    fn bytes<const N: usize>(&mut self, what: &'static str) -> Result<[u8; N], GgufError> {
        self.require(what, N as u64)?;
        let mut buffer = [0u8; N];
        self.reader.read_exact(&mut buffer)?;
        self.remaining -= N as u64;
        self.consumed += N as u64;
        Ok(buffer)
    }

    fn u8(&mut self, what: &'static str) -> Result<u8, GgufError> {
        Ok(self.bytes::<1>(what)?[0])
    }

    fn u16(&mut self, what: &'static str) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.bytes(what)?))
    }

    fn u32(&mut self, what: &'static str) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.bytes(what)?))
    }

    fn u64(&mut self, what: &'static str) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.bytes(what)?))
    }

    /// A length-prefixed string. The length is checked against the
    /// remaining bytes before the buffer for it exists.
    fn string(&mut self, what: &'static str) -> Result<String, GgufError> {
        let length = self.u64(what)?;
        self.require(what, length)?;
        let mut buffer = vec![0u8; length as usize];
        self.reader.read_exact(&mut buffer)?;
        self.remaining -= length;
        self.consumed += length;
        String::from_utf8(buffer).map_err(|_| GgufError::InvalidUtf8 { what })
    }

    /// How many elements of `element_bytes` each the remaining input can
    /// hold at most; a count above it is refused before any allocation.
    fn count(
        &self,
        what: &'static str,
        count: u64,
        element_bytes: u64,
    ) -> Result<usize, GgufError> {
        let max = self.remaining / element_bytes;
        if count > max {
            return Err(GgufError::CountTooLarge { what, count, max });
        }
        Ok(count as usize)
    }

    fn value(&mut self, key: &str, value_type: u32) -> Result<MetadataValue, GgufError> {
        let value = match value_type {
            0 => MetadataValue::U8(self.u8("a u8 value")?),
            1 => MetadataValue::I8(self.u8("an i8 value")? as i8),
            2 => MetadataValue::U16(self.u16("a u16 value")?),
            3 => MetadataValue::I16(self.u16("an i16 value")? as i16),
            4 => MetadataValue::U32(self.u32("a u32 value")?),
            5 => MetadataValue::I32(self.u32("an i32 value")? as i32),
            6 => MetadataValue::F32(f32::from_bits(self.u32("an f32 value")?)),
            7 => MetadataValue::Bool(self.u8("a bool value")? != 0),
            8 => MetadataValue::String(self.string("a string value")?),
            9 => MetadataValue::Array(self.array(key)?),
            10 => MetadataValue::U64(self.u64("a u64 value")?),
            11 => MetadataValue::I64(self.u64("an i64 value")? as i64),
            12 => MetadataValue::F64(f64::from_bits(self.u64("an f64 value")?)),
            other => return Err(GgufError::InvalidValueType(other)),
        };
        Ok(value)
    }

    fn array(&mut self, key: &str) -> Result<MetadataArray, GgufError> {
        let element_type = self.u32("an array element type")?;
        let length = self.u64("an array length")?;
        let what = "array elements";
        let array = match element_type {
            0 => MetadataArray::U8(self.elements(what, length, 1, |parser| parser.u8(what))?),
            1 => MetadataArray::I8(
                self.elements(what, length, 1, |parser| Ok(parser.u8(what)? as i8))?,
            ),
            2 => MetadataArray::U16(self.elements(what, length, 2, |parser| parser.u16(what))?),
            3 => MetadataArray::I16(
                self.elements(what, length, 2, |parser| Ok(parser.u16(what)? as i16))?,
            ),
            4 => MetadataArray::U32(self.elements(what, length, 4, |parser| parser.u32(what))?),
            5 => MetadataArray::I32(
                self.elements(what, length, 4, |parser| Ok(parser.u32(what)? as i32))?,
            ),
            6 => MetadataArray::F32(self.elements(what, length, 4, |parser| {
                Ok(f32::from_bits(parser.u32(what)?))
            })?),
            7 => MetadataArray::Bool(
                self.elements(what, length, 1, |parser| Ok(parser.u8(what)? != 0))?,
            ),
            8 => MetadataArray::String(
                self.elements(what, length, 8, |parser| parser.string("an array string"))?,
            ),
            9 => return Err(GgufError::NestedArray(key.to_string())),
            10 => MetadataArray::U64(self.elements(what, length, 8, |parser| parser.u64(what))?),
            11 => MetadataArray::I64(
                self.elements(what, length, 8, |parser| Ok(parser.u64(what)? as i64))?,
            ),
            12 => MetadataArray::F64(self.elements(what, length, 8, |parser| {
                Ok(f64::from_bits(parser.u64(what)?))
            })?),
            other => return Err(GgufError::InvalidValueType(other)),
        };
        Ok(array)
    }

    fn elements<T>(
        &mut self,
        what: &'static str,
        length: u64,
        element_bytes: u64,
        mut read: impl FnMut(&mut Self) -> Result<T, GgufError>,
    ) -> Result<Vec<T>, GgufError> {
        let length = self.count(what, length, element_bytes)?;
        let mut values = Vec::with_capacity(length);
        for _ in 0..length {
            values.push(read(self)?);
        }
        Ok(values)
    }

    fn header(mut self) -> Result<GgufHeader, GgufError> {
        let magic = self.bytes::<4>("the magic")?;
        if magic != MAGIC {
            return Err(GgufError::BadMagic(magic));
        }
        let version = self.u32("the version")?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = self.u64("the tensor count")?;
        let key_value_count = self.u64("the key-value count")?;
        let tensor_count = self.count("tensors", tensor_count, MIN_TENSOR_INFO_BYTES)?;
        let key_value_count = self.count("key-values", key_value_count, MIN_KEY_VALUE_BYTES)?;

        let mut metadata = BTreeMap::new();
        for _ in 0..key_value_count {
            let key = self.string("a metadata key")?;
            let value_type = self.u32("a metadata value type")?;
            let value = self.value(&key, value_type)?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(GgufError::DuplicateKey(key));
            }
        }

        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(MetadataValue::U32(value)) => u64::from(*value),
            Some(other) => return Err(wrong_type("general.alignment", "u32", other)),
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(GgufError::BadAlignment(alignment));
        }

        let mut tensors: Vec<TensorInfo> = Vec::with_capacity(tensor_count);
        let mut expected_offset = 0u64;
        for _ in 0..tensor_count {
            let name = self.tensor_name()?;
            let dimension_count = self.u32("a dimension count")?;
            if dimension_count == 0 || dimension_count > MAX_DIMENSIONS {
                return Err(GgufError::BadDimensionCount {
                    name,
                    count: dimension_count,
                });
            }
            let mut dims = Vec::with_capacity(dimension_count as usize);
            for _ in 0..dimension_count {
                let dimension = self.u64("a dimension")?;
                if dimension == 0 {
                    return Err(GgufError::ZeroDimension { name });
                }
                dims.push(dimension);
            }
            let type_id = self.u32("a tensor type")?;
            let offset = self.u64("a tensor offset")?;
            let anet_type =
                TensorType::from_id(type_id).ok_or_else(|| GgufError::UnknownTensorType {
                    name: name.clone(),
                    anet_type: type_id,
                })?;
            if tensors.iter().any(|tensor| tensor.name == name) {
                return Err(GgufError::DuplicateTensor(name));
            }
            let bytes = tensor_bytes(anet_type, &dims)?;
            if offset != expected_offset {
                return Err(GgufError::BadOffset {
                    name,
                    offset,
                    expected: expected_offset,
                });
            }
            expected_offset = pad(
                offset.checked_add(bytes).ok_or(GgufError::SizeOverflow)?,
                alignment,
            )?;
            tensors.push(TensorInfo {
                name,
                dims,
                anet_type,
                offset,
                bytes,
            });
        }

        // A split model's first part may hold no tensor and then ends without
        // the padding that would lead to a data section; the runtime accepts it.
        let data_offset = if tensors.is_empty() {
            self.consumed
        } else {
            pad(self.consumed, alignment)?
        };
        let data_size = tensors
            .last()
            .map(|tensor| tensor.offset + tensor.bytes)
            .unwrap_or(0);
        let file_length = self.consumed + self.remaining;
        let needed = data_offset
            .checked_add(data_size)
            .ok_or(GgufError::SizeOverflow)?;
        if needed > file_length {
            return Err(GgufError::DataBeyondFile {
                needed,
                file_length,
            });
        }
        Ok(GgufHeader {
            version,
            alignment,
            metadata,
            tensors,
            data_offset,
            data_size,
        })
    }

    fn tensor_name(&mut self) -> Result<String, GgufError> {
        let length = self.u64("a tensor name")?;
        if length >= MAX_TENSOR_NAME_BYTES {
            return Err(GgufError::TensorNameTooLong { length });
        }
        self.require("a tensor name", length)?;
        let mut buffer = vec![0u8; length as usize];
        self.reader.read_exact(&mut buffer)?;
        self.remaining -= length;
        self.consumed += length;
        String::from_utf8(buffer).map_err(|_| GgufError::InvalidUtf8 {
            what: "a tensor name",
        })
    }
}

/// `anet_nbytes` of a contiguous tensor: the row size times the other
/// dimensions.
pub fn tensor_bytes(anet_type: TensorType, dims: &[u64]) -> Result<u64, GgufError> {
    let mut bytes = anet_type.row_size(dims[0])?;
    for dimension in &dims[1..] {
        bytes = bytes
            .checked_mul(*dimension)
            .ok_or(GgufError::SizeOverflow)?;
    }
    Ok(bytes)
}

/// `ANET_PAD`: `value` rounded up to a multiple of `alignment`.
pub fn pad(value: u64, alignment: u64) -> Result<u64, GgufError> {
    value
        .checked_add(alignment - 1)
        .map(|sum| sum & !(alignment - 1))
        .ok_or(GgufError::SizeOverflow)
}

#[cfg(test)]
pub mod test_support {
    //! A writer for small files, so tests and the fuzz seeds come from the
    //! same layout the reader expects.

    use super::*;

    pub fn string(out: &mut Vec<u8>, text: &str) {
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }

    pub fn key_u32(out: &mut Vec<u8>, key: &str, value: u32) {
        string(out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }

    pub fn key_string(out: &mut Vec<u8>, key: &str, value: &str) {
        string(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        string(out, value);
    }

    pub fn key_u32_array(out: &mut Vec<u8>, key: &str, values: &[u32]) {
        string(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }

    pub fn key_string_array(out: &mut Vec<u8>, key: &str, values: &[&str]) {
        string(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            string(out, value);
        }
    }

    pub struct Tensor<'a> {
        pub name: &'a str,
        pub dims: &'a [u64],
        pub anet_type: TensorType,
    }

    /// A whole file: the header, then a data section of zero bytes sized
    /// and aligned the way the reader checks.
    pub fn file(key_values: &[u8], key_value_count: u64, tensors: &[Tensor<'_>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&key_value_count.to_le_bytes());
        out.extend_from_slice(key_values);
        let mut offset = 0u64;
        for tensor in tensors {
            string(&mut out, tensor.name);
            out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
            for dimension in tensor.dims {
                out.extend_from_slice(&dimension.to_le_bytes());
            }
            out.extend_from_slice(&tensor.anet_type.id().to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            let bytes = tensor_bytes(tensor.anet_type, tensor.dims).expect("a valid tensor");
            offset = pad(offset + bytes, DEFAULT_ALIGNMENT).expect("no overflow");
        }
        let data_offset = pad(out.len() as u64, DEFAULT_ALIGNMENT).expect("no overflow");
        out.resize((data_offset + offset) as usize, 0);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{self, Tensor};
    use super::*;

    /// An i32 per-layer array, as LFM2-8B-A1B stores its key-value head
    /// counts, is read as the runtime reads it; a negative entry is refused.
    #[test]
    fn signed_per_layer_arrays_are_read_and_negatives_refused() {
        let header_with = |values: &[i32]| {
            let mut metadata = BTreeMap::new();
            metadata.insert(
                "lfm2moe.attention.head_count_kv".to_string(),
                MetadataValue::Array(MetadataArray::I32(values.to_vec())),
            );
            GgufHeader {
                version: 3,
                alignment: DEFAULT_ALIGNMENT,
                metadata,
                tensors: Vec::new(),
                data_offset: 0,
                data_size: 0,
            }
        };
        assert_eq!(
            header_with(&[0, 8, 0])
                .u32_per_layer("lfm2moe.attention.head_count_kv", 3)
                .unwrap(),
            Some(vec![0, 8, 0])
        );
        assert!(matches!(
            header_with(&[0, -1, 0]).u32_per_layer("lfm2moe.attention.head_count_kv", 3),
            Err(GgufError::NegativeValue { value: -1, .. })
        ));
        assert!(matches!(
            header_with(&[0, 8]).u32_per_layer("lfm2moe.attention.head_count_kv", 3),
            Err(GgufError::WrongArrayLength {
                expected: 3,
                found: 2,
                ..
            })
        ));
    }

    fn small_model() -> Vec<u8> {
        let mut key_values = Vec::new();
        test_support::key_string(&mut key_values, "general.architecture", "llama");
        test_support::key_u32(&mut key_values, "llama.block_count", 2);
        test_support::key_u32_array(&mut key_values, "llama.attention.head_count_kv", &[4, 2]);
        test_support::key_string_array(&mut key_values, "tokenizer.ggml.tokens", &["a", "b", "c"]);
        test_support::file(
            &key_values,
            4,
            &[
                Tensor {
                    name: "token_embd.weight",
                    dims: &[256, 3],
                    anet_type: TensorType::Q4K,
                },
                Tensor {
                    name: "output_norm.weight",
                    dims: &[7],
                    anet_type: TensorType::F32,
                },
            ],
        )
    }

    /// MEM-1: a well-formed header parses with every field as written,
    /// and the tensor table is packed and aligned.
    #[test]
    fn parses_a_small_file() {
        let header = parse(&small_model()).expect("Failed to parse the small model");
        assert_eq!(header.version, 3);
        assert_eq!(header.alignment, 32);
        assert_eq!(
            header.string("general.architecture").unwrap(),
            Some("llama")
        );
        assert_eq!(header.u32("llama.block_count").unwrap(), Some(2));
        assert_eq!(
            header
                .u32_per_layer("llama.attention.head_count_kv", 2)
                .unwrap(),
            Some(vec![4, 2])
        );
        assert_eq!(
            header.u32_per_layer("llama.block_count", 2).unwrap(),
            Some(vec![2, 2])
        );
        assert_eq!(header.array_len("tokenizer.ggml.tokens").unwrap(), Some(3));
        assert_eq!(header.tensors.len(), 2);
        let embedding = header.tensor("token_embd.weight").unwrap();
        assert_eq!(embedding.bytes, 144 * 3);
        assert_eq!(embedding.rank(), 2);
        assert_eq!(embedding.ne(2), 1);
        let norm = header.tensor("output_norm.weight").unwrap();
        assert_eq!(norm.offset, 448);
        assert_eq!(norm.bytes, 28);
        assert_eq!(header.data_size, 448 + 28);
        assert_eq!(header.data_offset % 32, 0);
        assert!(matches!(
            header.u32_per_layer("llama.attention.head_count_kv", 3),
            Err(GgufError::WrongArrayLength {
                expected: 3,
                found: 2,
                ..
            })
        ));
        assert!(matches!(
            header.u32("general.architecture"),
            Err(GgufError::WrongKeyType {
                expected: "u32",
                found: "string",
                ..
            })
        ));
    }

    /// specs/0154: a split model's first part may hold the metadata alone
    /// and end with it, as the published writer leaves it; a file with a
    /// tensor still needs its data section.
    #[test]
    fn a_file_without_tensors_may_end_with_its_metadata() {
        let mut key_values = Vec::new();
        test_support::key_string(&mut key_values, "general.architecture", "llama");
        let padded = test_support::file(&key_values, 1, &[]);
        let metadata_end = 24 + key_values.len();
        assert_ne!(metadata_end % 32, 0, "the test needs an unaligned end");
        let header = parse(&padded[..metadata_end]).expect("Failed to parse the metadata alone");
        assert!(header.tensors.is_empty());
        assert_eq!(header.data_offset, metadata_end as u64);
        assert_eq!(header.data_size, 0);
        assert_eq!(parse(&padded).unwrap().metadata, header.metadata);
    }

    /// MEM-1: every refusal is typed, and a truncated or oversized header
    /// never allocates from what it states.
    #[test]
    fn refuses_malformed_headers() {
        let model = small_model();
        let mut bad_magic = model.clone();
        bad_magic[0] = b'X';
        assert!(matches!(parse(&bad_magic), Err(GgufError::BadMagic(_))));

        let mut bad_version = model.clone();
        bad_version[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            parse(&bad_version),
            Err(GgufError::UnsupportedVersion(1))
        ));

        let mut huge_tensor_count = model.clone();
        huge_tensor_count[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            parse(&huge_tensor_count),
            Err(GgufError::CountTooLarge {
                what: "tensors",
                ..
            })
        ));

        let mut huge_key_count = model.clone();
        huge_key_count[16..24].copy_from_slice(&(1u64 << 40).to_le_bytes());
        assert!(matches!(
            parse(&huge_key_count),
            Err(GgufError::CountTooLarge {
                what: "key-values",
                ..
            })
        ));

        for cut in [3, 24, 40, 100, model.len() - 8] {
            let error = parse(&model[..cut]).expect_err("a cut file parses");
            assert!(
                matches!(
                    error,
                    GgufError::Truncated { .. }
                        | GgufError::CountTooLarge { .. }
                        | GgufError::DataBeyondFile { .. }
                ),
                "cut at {cut}: {error}"
            );
        }

        let mut nested = Vec::new();
        test_support::string(&mut nested, "nested");
        nested.extend_from_slice(&9u32.to_le_bytes());
        nested.extend_from_slice(&9u32.to_le_bytes());
        nested.extend_from_slice(&1u64.to_le_bytes());
        assert!(matches!(
            parse(&test_support::file(&nested, 1, &[])),
            Err(GgufError::NestedArray(key)) if key == "nested"
        ));

        let mut duplicate = Vec::new();
        test_support::key_u32(&mut duplicate, "k", 1);
        test_support::key_u32(&mut duplicate, "k", 2);
        assert!(matches!(
            parse(&test_support::file(&duplicate, 2, &[])),
            Err(GgufError::DuplicateKey(_))
        ));

        let twice = test_support::file(
            &[],
            0,
            &[
                Tensor {
                    name: "a",
                    dims: &[32],
                    anet_type: TensorType::Q4_0,
                },
                Tensor {
                    name: "a",
                    dims: &[32],
                    anet_type: TensorType::Q4_0,
                },
            ],
        );
        assert!(matches!(parse(&twice), Err(GgufError::DuplicateTensor(_))));

        let odd_row = test_support::file(&[], 0, &[]);
        let mut odd_row = odd_row[..24].to_vec();
        odd_row[8..16].copy_from_slice(&1u64.to_le_bytes());
        test_support::string(&mut odd_row, "a");
        odd_row.extend_from_slice(&1u32.to_le_bytes());
        odd_row.extend_from_slice(&100u64.to_le_bytes());
        odd_row.extend_from_slice(&TensorType::Q4K.id().to_le_bytes());
        odd_row.extend_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            parse(&odd_row),
            Err(GgufError::RowNotWholeBlocks { .. })
        ));

        let mut removed_type = odd_row.clone();
        let type_at = removed_type.len() - 12;
        removed_type[type_at..type_at + 4].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            parse(&removed_type),
            Err(GgufError::UnknownTensorType { anet_type: 4, .. })
        ));

        let mut bad_alignment = Vec::new();
        test_support::key_u32(&mut bad_alignment, "general.alignment", 24);
        assert!(matches!(
            parse(&test_support::file(&bad_alignment, 1, &[])),
            Err(GgufError::BadAlignment(24))
        ));

        assert!(matches!(
            parse(&[]),
            Err(GgufError::Truncated {
                what: "the magic",
                ..
            })
        ));
    }

    /// MEM-1: an offset that is not where the previous tensors end is
    /// refused, as the runtime's reader refuses it.
    #[test]
    fn refuses_unpacked_tensors() {
        let mut model = small_model();
        let offset_at = model
            .windows(8)
            .rposition(|window| window == 448u64.to_le_bytes())
            .expect("the second tensor's offset is in the header");
        model[offset_at..offset_at + 8].copy_from_slice(&480u64.to_le_bytes());
        assert!(matches!(
            parse(&model),
            Err(GgufError::BadOffset {
                offset: 480,
                expected: 448,
                ..
            })
        ));
    }

    #[test]
    fn reads_from_a_path() {
        let directory = std::env::temp_dir().join(format!("anet-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("Failed to make a temp dir");
        let path = directory.join("small.gguf");
        std::fs::write(&path, small_model()).expect("Failed to write the small model");
        let header = read(&path).expect("Failed to read the small model");
        assert_eq!(header.tensors.len(), 2);
        std::fs::remove_dir_all(&directory).expect("Failed to remove the temp dir");
    }
}

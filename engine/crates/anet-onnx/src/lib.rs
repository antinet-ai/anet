//! A guard that walks an ONNX file's protobuf before OpenVINO's reader sees
//! it (specs/0024, FMT-3 and FMT-4). It descends exactly the fields of the
//! ONNX schema (`onnx.proto` v1.22.0, proto2, package `onnx`) that can hold
//! a tensor or a graph, refuses the first tensor that keeps its data outside
//! the file, and reports the model's IR version, producer and opsets. Every
//! stated length is checked against the bytes left before it is used, nothing
//! is copied but the three reported strings, and the walk is bounded in
//! depth, so arbitrary bytes can neither make it allocate, panic nor read past
//! the input.

mod external;

pub use external::{ExternalInitializer, external_initializers};

/// Messages nested deeper than this below the top-level `ModelProto` are
/// refused. A graph inside a node attribute costs three levels (graph, node,
/// attribute), so this allows subgraphs about ten deep.
pub const MAX_NESTING_DEPTH: usize = 32;

const MAX_VARINT_BYTES: usize = 10;

#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum OnnxError {
    #[error("A tensor keeps its data outside the file{}", describe_location(.location))]
    ExternalData { location: Option<String> },
    #[error("Malformed protobuf at byte {offset}: {reason}")]
    Malformed { offset: usize, reason: &'static str },
    #[error("Messages nested {depth} deep, past the bound of {MAX_NESTING_DEPTH}")]
    NestingTooDeep { depth: usize },
    #[error("The bytes are not an ONNX model: the top-level message has no graph")]
    NotOnnx,
}

fn describe_location(location: &Option<String>) -> String {
    match location {
        Some(path) => format!(" at {path:?}"),
        None => " (data_location is EXTERNAL and no location is given)".to_owned(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpsetImport {
    pub domain: String,
    pub version: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OnnxSummary {
    pub ir_version: Option<i64>,
    pub producer_name: Option<String>,
    pub opset_imports: Vec<OpsetImport>,
    pub tensor_count: u64,
}

impl OnnxSummary {
    /// The version declared for the default operator domain, which the
    /// schema spells either as `""` or as `"ai.onnx"`.
    pub fn default_domain_opset(&self) -> Option<i64> {
        self.opset_imports
            .iter()
            .find(|import| import.domain.is_empty() || import.domain == "ai.onnx")
            .map(|import| import.version)
    }
}

/// Walks `bytes` as an ONNX `ModelProto` without opening any file.
pub fn inspect(bytes: &[u8]) -> Result<OnnxSummary, OnnxError> {
    let mut summary = OnnxSummary::default();
    let mut graph_seen = false;
    let mut walk = WalkState { tensor_count: 0 };
    walk_message(Cursor::whole(bytes), 0, |number, value| {
        match (number, value) {
            (1, FieldValue::Varint(ir_version)) => summary.ir_version = Some(ir_version as i64),
            (2, FieldValue::Bytes(name)) => {
                summary.producer_name = Some(name.utf8("producer_name is not valid UTF-8")?);
            }
            (7, FieldValue::Bytes(graph)) => {
                graph_seen = true;
                walk_graph(graph, 1, &mut walk)?;
            }
            (8, FieldValue::Bytes(opset)) => {
                summary.opset_imports.push(read_opset_import(opset, 1)?)
            }
            (20, FieldValue::Bytes(training)) => walk_training_info(training, 1, &mut walk)?,
            (25, FieldValue::Bytes(function)) => walk_function(function, 1, &mut walk)?,
            _ => {}
        }
        Ok(())
    })?;
    if !graph_seen {
        return Err(OnnxError::NotOnnx);
    }
    summary.tensor_count = walk.tensor_count;
    Ok(summary)
}

struct WalkState {
    tensor_count: u64,
}

/// `OperatorSetIdProto`: `domain` 1, `version` 2. Proto2 gives an absent
/// field its default, the empty domain and version 0.
fn read_opset_import(cursor: Cursor<'_>, depth: usize) -> Result<OpsetImport, OnnxError> {
    let mut import = OpsetImport {
        domain: String::new(),
        version: 0,
    };
    walk_message(cursor, depth, |number, value| {
        match (number, value) {
            (1, FieldValue::Bytes(domain)) => {
                import.domain = domain.utf8("opset_import domain is not valid UTF-8")?;
            }
            (2, FieldValue::Varint(version)) => import.version = version as i64,
            _ => {}
        }
        Ok(())
    })?;
    Ok(import)
}

/// `GraphProto`: `node` 1, `initializer` 5, `sparse_initializer` 15.
fn walk_graph(cursor: Cursor<'_>, depth: usize, walk: &mut WalkState) -> Result<(), OnnxError> {
    walk_message(cursor, depth, |number, value| match (number, value) {
        (1, FieldValue::Bytes(node)) => walk_node(node, depth + 1, walk),
        (5, FieldValue::Bytes(tensor)) => walk_tensor(tensor, depth + 1, walk),
        (15, FieldValue::Bytes(sparse)) => walk_sparse_tensor(sparse, depth + 1, walk),
        _ => Ok(()),
    })
}

/// `NodeProto`: `attribute` 5.
fn walk_node(cursor: Cursor<'_>, depth: usize, walk: &mut WalkState) -> Result<(), OnnxError> {
    walk_message(cursor, depth, |number, value| match (number, value) {
        (5, FieldValue::Bytes(attribute)) => walk_attribute(attribute, depth + 1, walk),
        _ => Ok(()),
    })
}

/// `AttributeProto`: `t` 5, `g` 6, `tensors` 10, `graphs` 11,
/// `sparse_tensor` 22, `sparse_tensors` 23.
fn walk_attribute(cursor: Cursor<'_>, depth: usize, walk: &mut WalkState) -> Result<(), OnnxError> {
    walk_message(cursor, depth, |number, value| match (number, value) {
        (5 | 10, FieldValue::Bytes(tensor)) => walk_tensor(tensor, depth + 1, walk),
        (6 | 11, FieldValue::Bytes(graph)) => walk_graph(graph, depth + 1, walk),
        (22 | 23, FieldValue::Bytes(sparse)) => walk_sparse_tensor(sparse, depth + 1, walk),
        _ => Ok(()),
    })
}

/// `SparseTensorProto`: `values` 1, `indices` 2.
fn walk_sparse_tensor(
    cursor: Cursor<'_>,
    depth: usize,
    walk: &mut WalkState,
) -> Result<(), OnnxError> {
    walk_message(cursor, depth, |number, value| match (number, value) {
        (1 | 2, FieldValue::Bytes(tensor)) => walk_tensor(tensor, depth + 1, walk),
        _ => Ok(()),
    })
}

/// `FunctionProto`: `node` 7, `attribute_proto` 11.
fn walk_function(cursor: Cursor<'_>, depth: usize, walk: &mut WalkState) -> Result<(), OnnxError> {
    walk_message(cursor, depth, |number, value| match (number, value) {
        (7, FieldValue::Bytes(node)) => walk_node(node, depth + 1, walk),
        (11, FieldValue::Bytes(attribute)) => walk_attribute(attribute, depth + 1, walk),
        _ => Ok(()),
    })
}

/// `TrainingInfoProto`: `initialization` 1, `algorithm` 2.
fn walk_training_info(
    cursor: Cursor<'_>,
    depth: usize,
    walk: &mut WalkState,
) -> Result<(), OnnxError> {
    walk_message(cursor, depth, |number, value| match (number, value) {
        (1 | 2, FieldValue::Bytes(graph)) => walk_graph(graph, depth + 1, walk),
        _ => Ok(()),
    })
}

/// `TensorProto`: `external_data` 13 and `data_location` 14 refuse the
/// tensor; `raw_data` 9 and every other field are skipped without a copy.
fn walk_tensor(cursor: Cursor<'_>, depth: usize, walk: &mut WalkState) -> Result<(), OnnxError> {
    walk.tensor_count += 1;
    let mut keeps_data_outside_the_file = false;
    let mut location = None;
    walk_message(cursor, depth, |number, value| {
        match (number, value) {
            (13, FieldValue::Bytes(entry)) => {
                keeps_data_outside_the_file = true;
                if location.is_none() {
                    location = read_external_data_location(entry, depth + 1)?;
                }
            }
            (14, FieldValue::Varint(data_location)) if data_location != 0 => {
                keeps_data_outside_the_file = true;
            }
            _ => {}
        }
        Ok(())
    })?;
    if keeps_data_outside_the_file {
        return Err(OnnxError::ExternalData { location });
    }
    Ok(())
}

/// `StringStringEntryProto`: `key` 1, `value` 2. Returns the value when the
/// key is `location`.
fn read_external_data_location(
    cursor: Cursor<'_>,
    depth: usize,
) -> Result<Option<String>, OnnxError> {
    let mut key = None;
    let mut value = None;
    walk_message(cursor, depth, |number, field| {
        match (number, field) {
            (1, FieldValue::Bytes(bytes)) => key = Some(bytes),
            (2, FieldValue::Bytes(bytes)) => value = Some(bytes),
            _ => {}
        }
        Ok(())
    })?;
    match (key, value) {
        (Some(key), Some(value)) if key.slice() == b"location" => Ok(Some(
            value.utf8("external_data location is not valid UTF-8")?,
        )),
        _ => Ok(None),
    }
}

enum FieldValue<'a> {
    Varint(u64),
    Bytes(Cursor<'a>),
}

/// Reads every field of one message, handing varint and length-delimited
/// fields to `handle` and skipping fixed-width ones. A known field number
/// with an unexpected wire type reaches `handle` as the value it carries
/// and falls through its match, which is how protobuf itself treats it: as
/// an unknown field.
fn walk_message<'a, F>(mut cursor: Cursor<'a>, depth: usize, mut handle: F) -> Result<(), OnnxError>
where
    F: FnMut(u32, FieldValue<'a>) -> Result<(), OnnxError>,
{
    if depth > MAX_NESTING_DEPTH {
        return Err(OnnxError::NestingTooDeep { depth });
    }
    while !cursor.is_at_end() {
        let tag = cursor.read_tag()?;
        match tag.wire_type {
            WireType::Varint => {
                let value = cursor.read_varint()?;
                handle(tag.number, FieldValue::Varint(value))?;
            }
            WireType::Fixed64 => cursor.skip_fixed(8, "truncated fixed64 field")?,
            WireType::LengthDelimited => {
                let field = cursor.read_length_delimited()?;
                handle(tag.number, FieldValue::Bytes(field))?;
            }
            WireType::Fixed32 => cursor.skip_fixed(4, "truncated fixed32 field")?,
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum WireType {
    Varint,
    Fixed64,
    LengthDelimited,
    Fixed32,
}

struct Tag {
    number: u32,
    wire_type: WireType,
}

/// A window `position..end` onto the whole input, so every offset in an
/// error is the byte's offset in the file.
#[derive(Clone, Copy)]
struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
    end: usize,
}

impl<'a> Cursor<'a> {
    fn whole(bytes: &'a [u8]) -> Self {
        Cursor {
            bytes,
            position: 0,
            end: bytes.len(),
        }
    }

    fn is_at_end(&self) -> bool {
        self.position >= self.end
    }

    fn slice(&self) -> &'a [u8] {
        &self.bytes[self.position..self.end]
    }

    fn utf8(&self, reason: &'static str) -> Result<String, OnnxError> {
        match std::str::from_utf8(self.slice()) {
            Ok(text) => Ok(text.to_owned()),
            Err(_) => Err(OnnxError::Malformed {
                offset: self.position,
                reason,
            }),
        }
    }

    fn read_varint(&mut self) -> Result<u64, OnnxError> {
        let start = self.position;
        let mut value = 0u64;
        for index in 0..MAX_VARINT_BYTES {
            if self.is_at_end() {
                return Err(OnnxError::Malformed {
                    offset: start,
                    reason: "truncated varint",
                });
            }
            let byte = self.bytes[self.position];
            self.position += 1;
            value |= u64::from(byte & 0x7f) << (7 * index);
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(OnnxError::Malformed {
            offset: start,
            reason: "varint longer than 10 bytes",
        })
    }

    fn read_tag(&mut self) -> Result<Tag, OnnxError> {
        let offset = self.position;
        let tag = self.read_varint()?;
        let Ok(tag) = u32::try_from(tag) else {
            return Err(OnnxError::Malformed {
                offset,
                reason: "field tag exceeds 32 bits",
            });
        };
        let number = tag >> 3;
        if number == 0 {
            return Err(OnnxError::Malformed {
                offset,
                reason: "field number 0",
            });
        }
        let wire_type = match tag & 7 {
            0 => WireType::Varint,
            1 => WireType::Fixed64,
            2 => WireType::LengthDelimited,
            5 => WireType::Fixed32,
            3 | 4 => {
                return Err(OnnxError::Malformed {
                    offset,
                    reason: "group wire type, which the ONNX schema does not use",
                });
            }
            _ => {
                return Err(OnnxError::Malformed {
                    offset,
                    reason: "unknown wire type",
                });
            }
        };
        Ok(Tag { number, wire_type })
    }

    fn skip_fixed(&mut self, width: usize, reason: &'static str) -> Result<(), OnnxError> {
        if self.end - self.position < width {
            return Err(OnnxError::Malformed {
                offset: self.position,
                reason,
            });
        }
        self.position += width;
        Ok(())
    }

    /// Reads a length and returns the window it covers, after checking the
    /// length against the bytes left so no length the file states is ever
    /// trusted on its own.
    fn read_length_delimited(&mut self) -> Result<Cursor<'a>, OnnxError> {
        let offset = self.position;
        let length = self.read_varint()?;
        let remaining = (self.end - self.position) as u64;
        if length > remaining {
            return Err(OnnxError::Malformed {
                offset,
                reason: "length exceeds the bytes left",
            });
        }
        let field = Cursor {
            bytes: self.bytes,
            position: self.position,
            end: self.position + length as usize,
        };
        self.position = field.end;
        Ok(field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    const ADD_ABC: &[u8] = include_bytes!("../tests/fixtures/add_abc.onnx");
    const EXTERNAL_DATA: &[u8] = include_bytes!("../tests/fixtures/external_data.onnx");
    const BASIC_REVERSE_FIELDS_ORDER: &[u8] =
        include_bytes!("../tests/fixtures/basic_reverse_fields_order.onnx");
    const MORE_FIELDS: &[u8] = include_bytes!("../tests/fixtures/more_fields.onnx");
    const VARINT_ON_TWO_BYTES: &[u8] = include_bytes!("../tests/fixtures/varint_on_two_bytes.onnx");
    const DUPLICATE_ONNX_FIELDS: &[u8] =
        include_bytes!("../tests/fixtures/duplicate_onnx_fields.onnx");
    const INCORRECT_ONNX_FIELD: &[u8] =
        include_bytes!("../tests/fixtures/incorrect_onnx_field.onnx");
    const NO_GRAPH_FIELD: &[u8] = include_bytes!("../tests/fixtures/no_graph_field.onnx");
    const UNKNOWN_WIRE_TYPE: &[u8] = include_bytes!("../tests/fixtures/unknown_wire_type.onnx");

    fn varint(out: &mut Vec<u8>, mut value: u64) {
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

    fn varint_field(out: &mut Vec<u8>, number: u64, value: u64) {
        varint(out, number << 3);
        varint(out, value);
    }

    fn bytes_field(out: &mut Vec<u8>, number: u64, payload: &[u8]) {
        varint(out, (number << 3) | 2);
        varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }

    fn message(build: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut out = Vec::new();
        build(&mut out);
        out
    }

    /// A `TensorProto` whose `external_data` names `location`.
    fn external_tensor(location: &str) -> Vec<u8> {
        message(|tensor| {
            varint_field(tensor, 1, 1);
            bytes_field(tensor, 2, b"weight");
            let entry = message(|entry| {
                bytes_field(entry, 1, b"location");
                bytes_field(entry, 2, location.as_bytes());
            });
            bytes_field(tensor, 13, &entry);
            varint_field(tensor, 14, 1);
        })
    }

    /// A `ModelProto` with `ir_version` 8, the default opset 17 and `graph`.
    fn model_with_graph(graph: &[u8]) -> Vec<u8> {
        message(|model| {
            varint_field(model, 1, 8);
            bytes_field(model, 2, b"anet test");
            bytes_field(model, 7, graph);
            let opset = message(|opset| {
                bytes_field(opset, 1, b"");
                varint_field(opset, 2, 17);
            });
            bytes_field(model, 8, &opset);
        })
    }

    fn node_with_attribute(attribute: &[u8]) -> Vec<u8> {
        message(|node| {
            bytes_field(node, 4, b"Constant");
            bytes_field(node, 5, attribute);
        })
    }

    fn graph_with_node(node: &[u8]) -> Vec<u8> {
        message(|graph| {
            bytes_field(graph, 2, b"g");
            bytes_field(graph, 1, node);
        })
    }

    #[test]
    fn add_abc_is_accepted_with_its_header_read() {
        let summary = inspect(ADD_ABC).expect("add_abc.onnx is a single-file model");
        assert_eq!(summary.ir_version, Some(3));
        assert_eq!(
            summary.producer_name.as_deref(),
            Some("ngraph ONNXImporter")
        );
        assert_eq!(
            summary.opset_imports,
            vec![OpsetImport {
                domain: String::new(),
                version: 4
            }]
        );
        assert_eq!(summary.default_domain_opset(), Some(4));
        assert_eq!(
            summary.tensor_count, 0,
            "add_abc has inputs only, no initializer"
        );
    }

    #[test]
    fn external_data_fixture_is_refused_with_its_location() {
        assert_eq!(
            inspect(EXTERNAL_DATA),
            Err(OnnxError::ExternalData {
                location: Some("data/tensor.data".to_owned())
            })
        );
    }

    #[test]
    fn supported_fixtures_are_accepted_whatever_their_field_order() {
        // The opset and graph come before ir_version in this file; proto2
        // fields may appear in any order.
        let reversed = inspect(BASIC_REVERSE_FIELDS_ORDER).expect("fields in any order");
        assert_eq!(reversed.ir_version, Some(7));
        assert_eq!(reversed.producer_name, None);
        assert_eq!(reversed.default_domain_opset(), Some(12));
        assert_eq!(reversed.tensor_count, 0);

        let more = inspect(MORE_FIELDS).expect("the doc_string field 6 is skipped");
        assert_eq!(more.ir_version, Some(7));
        assert_eq!(more.producer_name.as_deref(), Some("ONNX Reader test"));
        assert_eq!(more.default_domain_opset(), Some(12));

        let two_byte = inspect(VARINT_ON_TWO_BYTES).expect("a two-byte length is read");
        assert_eq!(two_byte.ir_version, Some(7));
        assert_eq!(two_byte.default_domain_opset(), Some(12));
    }

    #[test]
    fn duplicate_onnx_fields_fixture_is_malformed_past_the_duplicate() {
        // The second producer_name (offset 20) states 16 bytes and swallows
        // the start of the doc_string; the bytes that follow then parse as
        // tags, and at offset 42 the tag 0x73 names wire type 3 (a group).
        assert_eq!(
            inspect(DUPLICATE_ONNX_FIELDS),
            Err(OnnxError::Malformed {
                offset: 42,
                reason: "group wire type, which the ONNX schema does not use"
            })
        );
    }

    #[test]
    fn incorrect_onnx_field_fixture_is_malformed_at_the_group_tag() {
        // Bytes 2-3 (0xf8 0x44) are a two-byte tag for field 1103 as a
        // varint, whose value is the byte 0x0a; byte 5 (0x0c) is then a tag
        // with wire type 4 (end of group).
        assert_eq!(
            inspect(INCORRECT_ONNX_FIELD),
            Err(OnnxError::Malformed {
                offset: 5,
                reason: "group wire type, which the ONNX schema does not use"
            })
        );
    }

    #[test]
    fn no_graph_field_fixture_is_malformed_at_the_zero_tag() {
        // ir_version 7 and then six zero bytes: the first is a tag for
        // field 0, which protobuf forbids.
        assert_eq!(
            inspect(NO_GRAPH_FIELD),
            Err(OnnxError::Malformed {
                offset: 2,
                reason: "field number 0"
            })
        );
    }

    #[test]
    fn unknown_wire_type_fixture_is_malformed_at_its_tag() {
        // Byte 2 is 0x3f: field 7 with wire type 7.
        assert_eq!(
            inspect(UNKNOWN_WIRE_TYPE),
            Err(OnnxError::Malformed {
                offset: 2,
                reason: "unknown wire type"
            })
        );
    }

    #[test]
    fn hand_built_model_reads_back_its_header() {
        let graph = message(|graph| bytes_field(graph, 2, b"g"));
        let summary = inspect(&model_with_graph(&graph)).expect("a single-file model");
        assert_eq!(summary.ir_version, Some(8));
        assert_eq!(summary.producer_name.as_deref(), Some("anet test"));
        assert_eq!(
            summary.opset_imports,
            vec![OpsetImport {
                domain: String::new(),
                version: 17
            }]
        );
        assert_eq!(summary.default_domain_opset(), Some(17));
        assert_eq!(summary.tensor_count, 0);
    }

    #[test]
    fn ai_onnx_domain_counts_as_the_default_domain() {
        let summary = OnnxSummary {
            opset_imports: vec![
                OpsetImport {
                    domain: "com.microsoft".to_owned(),
                    version: 1,
                },
                OpsetImport {
                    domain: "ai.onnx".to_owned(),
                    version: 19,
                },
            ],
            ..OnnxSummary::default()
        };
        assert_eq!(summary.default_domain_opset(), Some(19));
        assert_eq!(OnnxSummary::default().default_domain_opset(), None);
    }

    #[test]
    fn initializers_and_sparse_initializers_are_counted() {
        let plain = message(|tensor| bytes_field(tensor, 9, &[0u8; 16]));
        let sparse = message(|sparse| {
            bytes_field(sparse, 1, &plain);
            bytes_field(sparse, 2, &plain);
        });
        let graph = message(|graph| {
            bytes_field(graph, 5, &plain);
            bytes_field(graph, 15, &sparse);
        });
        let summary = inspect(&model_with_graph(&graph)).expect("tensors kept in the file");
        assert_eq!(summary.tensor_count, 3);
    }

    #[test]
    fn external_tensor_in_a_subgraph_attribute_is_refused() {
        let inner_graph = message(|graph| bytes_field(graph, 5, &external_tensor("sub/w.bin")));
        let attribute = message(|attribute| bytes_field(attribute, 6, &inner_graph));
        let graph = graph_with_node(&node_with_attribute(&attribute));
        assert_eq!(
            inspect(&model_with_graph(&graph)),
            Err(OnnxError::ExternalData {
                location: Some("sub/w.bin".to_owned())
            })
        );
    }

    #[test]
    fn external_tensor_in_a_function_node_attribute_is_refused() {
        let attribute =
            message(|attribute| bytes_field(attribute, 5, &external_tensor("fn/w.bin")));
        let function =
            message(|function| bytes_field(function, 7, &node_with_attribute(&attribute)));
        let graph = message(|graph| bytes_field(graph, 2, b"g"));
        let mut model = model_with_graph(&graph);
        bytes_field(&mut model, 25, &function);
        assert_eq!(
            inspect(&model),
            Err(OnnxError::ExternalData {
                location: Some("fn/w.bin".to_owned())
            })
        );
    }

    #[test]
    fn external_tensor_in_a_training_algorithm_graph_is_refused() {
        let algorithm = message(|graph| bytes_field(graph, 5, &external_tensor("train/w.bin")));
        let training = message(|training| bytes_field(training, 2, &algorithm));
        let graph = message(|graph| bytes_field(graph, 2, b"g"));
        let mut model = model_with_graph(&graph);
        bytes_field(&mut model, 20, &training);
        assert_eq!(
            inspect(&model),
            Err(OnnxError::ExternalData {
                location: Some("train/w.bin".to_owned())
            })
        );
    }

    #[test]
    fn external_data_location_without_entries_is_refused_without_a_path() {
        let tensor = message(|tensor| {
            bytes_field(tensor, 9, &[0u8; 4]);
            varint_field(tensor, 14, 1);
        });
        let graph = message(|graph| bytes_field(graph, 5, &tensor));
        assert_eq!(
            inspect(&model_with_graph(&graph)),
            Err(OnnxError::ExternalData { location: None })
        );
    }

    #[test]
    fn external_data_entry_without_a_location_key_is_still_refused() {
        let entry = message(|entry| {
            bytes_field(entry, 1, b"offset");
            bytes_field(entry, 2, b"0");
        });
        let tensor = message(|tensor| bytes_field(tensor, 13, &entry));
        let graph = message(|graph| bytes_field(graph, 5, &tensor));
        assert_eq!(
            inspect(&model_with_graph(&graph)),
            Err(OnnxError::ExternalData { location: None })
        );
    }

    #[test]
    fn stated_length_of_two_to_the_63_is_malformed_without_allocating() {
        let mut model = Vec::new();
        varint_field(&mut model, 1, 8);
        varint(&mut model, (7 << 3) | 2);
        varint(&mut model, 1 << 63);
        let started = Instant::now();
        assert_eq!(
            inspect(&model),
            Err(OnnxError::Malformed {
                offset: 3,
                reason: "length exceeds the bytes left"
            })
        );
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn truncated_varint_is_malformed() {
        assert_eq!(
            inspect(&[0x08, 0x80]),
            Err(OnnxError::Malformed {
                offset: 1,
                reason: "truncated varint"
            })
        );
        assert_eq!(
            inspect(&[0x80]),
            Err(OnnxError::Malformed {
                offset: 0,
                reason: "truncated varint"
            })
        );
    }

    #[test]
    fn varint_longer_than_ten_bytes_is_malformed() {
        let mut model = vec![0x08];
        model.extend_from_slice(&[0x80; 10]);
        model.push(0x01);
        assert_eq!(
            inspect(&model),
            Err(OnnxError::Malformed {
                offset: 1,
                reason: "varint longer than 10 bytes"
            })
        );
    }

    #[test]
    fn group_wire_types_are_malformed() {
        for group_tag in [(1 << 3) | 3, (1 << 3) | 4] {
            assert_eq!(
                inspect(&[group_tag]),
                Err(OnnxError::Malformed {
                    offset: 0,
                    reason: "group wire type, which the ONNX schema does not use"
                })
            );
        }
    }

    #[test]
    fn truncated_fixed_fields_and_tags_past_32_bits_are_malformed() {
        assert_eq!(
            inspect(&[(1 << 3) | 1, 0, 0, 0]),
            Err(OnnxError::Malformed {
                offset: 1,
                reason: "truncated fixed64 field"
            })
        );
        assert_eq!(
            inspect(&[(1 << 3) | 5, 0]),
            Err(OnnxError::Malformed {
                offset: 1,
                reason: "truncated fixed32 field"
            })
        );
        let mut model = Vec::new();
        varint(&mut model, 1 << 32);
        assert_eq!(
            inspect(&model),
            Err(OnnxError::Malformed {
                offset: 0,
                reason: "field tag exceeds 32 bits"
            })
        );
    }

    #[test]
    fn fixed_width_fields_are_skipped() {
        let graph = message(|graph| bytes_field(graph, 2, b"g"));
        let mut model = model_with_graph(&graph);
        model.push((100 << 3) | 1);
        model.extend_from_slice(&[0xff; 8]);
        model.push((101 << 3) | 5);
        model.extend_from_slice(&[0xff; 4]);
        assert_eq!(
            inspect(&model)
                .expect("unknown fields are skipped")
                .ir_version,
            Some(8)
        );
    }

    #[test]
    fn invalid_utf8_producer_name_is_malformed() {
        let graph = message(|graph| bytes_field(graph, 2, b"g"));
        let model = message(|model| {
            bytes_field(model, 2, &[0xff, 0xfe]);
            bytes_field(model, 7, &graph);
        });
        assert_eq!(
            inspect(&model),
            Err(OnnxError::Malformed {
                offset: 2,
                reason: "producer_name is not valid UTF-8"
            })
        );
    }

    #[test]
    fn models_without_a_graph_are_not_onnx() {
        assert_eq!(inspect(&[]), Err(OnnxError::NotOnnx));
        let model = message(|model| varint_field(model, 1, 8));
        assert_eq!(inspect(&model), Err(OnnxError::NotOnnx));
        // A graph field with the wrong wire type is an unknown field to
        // protobuf, so the model has no graph.
        let model = message(|model| varint_field(model, 7, 1));
        assert_eq!(inspect(&model), Err(OnnxError::NotOnnx));
    }

    #[test]
    fn graphs_nested_forty_deep_exceed_the_bound() {
        let mut graph = message(|graph| bytes_field(graph, 2, b"innermost"));
        for _ in 0..40 {
            let attribute = message(|attribute| bytes_field(attribute, 6, &graph));
            graph = graph_with_node(&node_with_attribute(&attribute));
        }
        // Each level is three messages (graph, node, attribute) below the
        // top-level model, so the first message past the bound is at
        // depth 33.
        assert_eq!(
            inspect(&model_with_graph(&graph)),
            Err(OnnxError::NestingTooDeep { depth: 33 })
        );
    }

    #[test]
    fn graphs_nested_within_the_bound_are_walked() {
        let mut graph = message(|graph| bytes_field(graph, 5, &external_tensor("deep.bin")));
        for _ in 0..9 {
            let attribute = message(|attribute| bytes_field(attribute, 6, &graph));
            graph = graph_with_node(&node_with_attribute(&attribute));
        }
        // Nine levels put the tensor at depth 29, inside the bound.
        assert_eq!(
            inspect(&model_with_graph(&graph)),
            Err(OnnxError::ExternalData {
                location: Some("deep.bin".to_owned())
            })
        );
    }

    #[test]
    fn errors_name_what_went_wrong() {
        assert_eq!(
            OnnxError::ExternalData {
                location: Some("data/tensor.data".to_owned())
            }
            .to_string(),
            "A tensor keeps its data outside the file at \"data/tensor.data\""
        );
        assert_eq!(
            OnnxError::ExternalData { location: None }.to_string(),
            "A tensor keeps its data outside the file (data_location is EXTERNAL and no location is given)"
        );
    }
}

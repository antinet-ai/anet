//! The weights an ONNX graph keeps in files beside it (specs/0047, TSV-6): what each one is and
//! where its bytes are, so a caller that holds those files in memory can give them to the runtime
//! without the runtime opening a path.

use super::{
    Cursor, FieldValue, OnnxError, WalkState, walk_function, walk_message, walk_node,
    walk_sparse_tensor, walk_training_info,
};

/// One initializer of the model's graph whose data lies in another file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalInitializer {
    pub name: String,
    /// The number `TensorProto.DataType` gives the element type.
    pub data_type: i64,
    pub dims: Vec<i64>,
    /// The file, as the graph names it. Nothing here checks it as a path.
    pub location: String,
    pub offset: u64,
    /// The stated byte count; the schema lets a graph leave it out.
    pub length: Option<u64>,
}

/// The external initializers of the model's own graph. A tensor anywhere else (a subgraph, a node
/// attribute, a function) that keeps its data outside the file is refused.
pub fn external_initializers(bytes: &[u8]) -> Result<Vec<ExternalInitializer>, OnnxError> {
    let mut found = Vec::new();
    let mut graph_seen = false;
    let mut walk = WalkState { tensor_count: 0 };
    walk_message(Cursor::whole(bytes), 0, |number, value| {
        match (number, value) {
            (7, FieldValue::Bytes(graph)) => {
                graph_seen = true;
                read_graph(graph, &mut walk, &mut found)?;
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
    Ok(found)
}

/// `GraphProto`: `node` 1, `initializer` 5, `sparse_initializer` 15.
fn read_graph(
    graph: Cursor<'_>,
    walk: &mut WalkState,
    found: &mut Vec<ExternalInitializer>,
) -> Result<(), OnnxError> {
    walk_message(graph, 1, |number, value| {
        match (number, value) {
            (1, FieldValue::Bytes(node)) => walk_node(node, 2, walk)?,
            (5, FieldValue::Bytes(tensor)) => found.extend(read_tensor(tensor)?),
            (15, FieldValue::Bytes(sparse)) => walk_sparse_tensor(sparse, 2, walk)?,
            _ => {}
        }
        Ok(())
    })
}

/// `TensorProto`: `dims` 1, `data_type` 2, `name` 8, `external_data` 13, `data_location` 14.
fn read_tensor(tensor: Cursor<'_>) -> Result<Option<ExternalInitializer>, OnnxError> {
    let start = tensor.position;
    let mut dims = Vec::new();
    let mut data_type = 0;
    let mut name = String::new();
    let mut is_external = false;
    let mut entries = Vec::new();
    walk_message(tensor, 2, |number, value| {
        match (number, value) {
            (1, FieldValue::Varint(dim)) => dims.push(dim as i64),
            (1, FieldValue::Bytes(mut packed)) => {
                while !packed.is_at_end() {
                    dims.push(packed.read_varint()? as i64);
                }
            }
            (2, FieldValue::Varint(number)) => data_type = number as i64,
            (8, FieldValue::Bytes(text)) => {
                name = text.utf8("tensor name is not valid UTF-8")?;
            }
            (13, FieldValue::Bytes(entry)) => entries.push(entry),
            (14, FieldValue::Varint(location)) => is_external = location != 0,
            _ => {}
        }
        Ok(())
    })?;
    if !is_external {
        return Ok(None);
    }
    let mut location = None;
    let mut offset = 0;
    let mut length = None;
    for entry in entries {
        let (key, value) = read_entry(entry)?;
        match key.as_str() {
            "location" => location = Some(value),
            "offset" => offset = byte_count(&value, entry.position)?,
            "length" => length = Some(byte_count(&value, entry.position)?),
            _ => {}
        }
    }
    let location = location.ok_or(OnnxError::Malformed {
        offset: start,
        reason: "an external tensor names no location",
    })?;
    Ok(Some(ExternalInitializer {
        name,
        data_type,
        dims,
        location,
        offset,
        length,
    }))
}

fn byte_count(text: &str, offset: usize) -> Result<u64, OnnxError> {
    text.parse().map_err(|_| OnnxError::Malformed {
        offset,
        reason: "an external tensor's offset or length is not a byte count",
    })
}

/// `StringStringEntryProto`: `key` 1, `value` 2.
fn read_entry(entry: Cursor<'_>) -> Result<(String, String), OnnxError> {
    let mut key = String::new();
    let mut text = String::new();
    walk_message(entry, 3, |number, field| {
        match (number, field) {
            (1, FieldValue::Bytes(bytes)) => {
                key = bytes.utf8("external_data key is not valid UTF-8")?;
            }
            (2, FieldValue::Bytes(bytes)) => {
                text = bytes.utf8("external_data value is not valid UTF-8")?;
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok((key, text))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADD_ABC: &[u8] = include_bytes!("../tests/fixtures/add_abc.onnx");

    fn field(number: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![(number << 3) | 2, u8::try_from(payload.len()).unwrap()];
        out.extend_from_slice(payload);
        out
    }

    fn entry(key: &str, value: &str) -> Vec<u8> {
        let pair = [field(1, key.as_bytes()), field(2, value.as_bytes())].concat();
        field(13, &pair)
    }

    /// `TensorProto` "w", 16-bit floats, dims 2 x 3 written packed, external.
    fn tensor(entries: &[Vec<u8>]) -> Vec<u8> {
        [
            field(1, &[2, 3]),
            vec![2 << 3, 10],
            field(8, b"w"),
            entries.concat(),
            vec![14 << 3, 1],
        ]
        .concat()
    }

    fn model_with_initializer(tensor: &[u8]) -> Vec<u8> {
        field(7, &field(5, tensor))
    }

    #[test]
    fn an_external_initializer_is_read_whole() {
        let model = model_with_initializer(&tensor(&[
            entry("location", "w.data"),
            entry("offset", "64"),
            entry("length", "12"),
        ]));
        assert_eq!(
            external_initializers(&model).unwrap(),
            [ExternalInitializer {
                name: "w".to_owned(),
                data_type: 10,
                dims: vec![2, 3],
                location: "w.data".to_owned(),
                offset: 64,
                length: Some(12),
            }]
        );
    }

    #[test]
    fn a_missing_location_or_a_bad_offset_is_refused() {
        for entries in [
            vec![],
            vec![entry("location", "w.data"), entry("offset", "-1")],
        ] {
            let model = model_with_initializer(&tensor(&entries));
            assert!(matches!(
                external_initializers(&model),
                Err(OnnxError::Malformed { .. })
            ));
        }
    }

    #[test]
    fn external_data_outside_the_graphs_initializers_is_refused() {
        let attribute = field(5, &tensor(&[entry("location", "w.data")]));
        let node = field(1, &field(5, &attribute));
        assert_eq!(
            external_initializers(&field(7, &node)),
            Err(OnnxError::ExternalData {
                location: Some("w.data".to_owned())
            })
        );
    }

    #[test]
    fn a_graph_that_holds_its_weights_has_none() {
        assert_eq!(external_initializers(ADD_ABC).unwrap(), []);
        assert_eq!(external_initializers(b""), Err(OnnxError::NotOnnx));
    }
}

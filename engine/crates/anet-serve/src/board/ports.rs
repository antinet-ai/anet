//! The inputs and outputs a board model takes and gives, in the order the model holds them
//! (specs/0133 BDG-11). The board answers with bytes by position; this file names them.

use crate::errors::ServeError;
use anet_decide::{ElementKind, TensorSpec};
use serde::Deserialize;

/// The file a board bundle carries beside its entry.
pub const PORTS_FILE: &str = "ports.json";
/// The largest tensor a board takes or gives; the largest board's frame is 36 KiB.
const LARGEST_TENSOR_BYTES: usize = 64 * 1024;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PortsFile {
    inputs: Vec<PortEntry>,
    outputs: Vec<PortEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PortEntry {
    name: String,
    element: String,
    shape: Vec<usize>,
}

/// A board model's named inputs and outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct BoardPorts {
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
}

fn refused(reason: String) -> ServeError {
    ServeError::Engine(format!("{PORTS_FILE}: {reason}"))
}

fn element_kind(element: &str) -> Option<ElementKind> {
    match element {
        "f32" => Some(ElementKind::F32),
        "f64" => Some(ElementKind::F64),
        "i32" => Some(ElementKind::I32),
        "i64" => Some(ElementKind::I64),
        _ => None,
    }
}

pub fn element_bytes(kind: ElementKind) -> usize {
    match kind {
        ElementKind::F32 | ElementKind::I32 => 4,
        ElementKind::F64 | ElementKind::I64 => 8,
    }
}

fn tensor_specs(side: &str, entries: Vec<PortEntry>) -> Result<Vec<TensorSpec>, ServeError> {
    if entries.is_empty() {
        return Err(refused(format!("the model has no {side}")));
    }
    let mut specs: Vec<TensorSpec> = Vec::with_capacity(entries.len());
    for entry in entries {
        if entry.name.is_empty() || specs.iter().any(|spec| spec.name == entry.name) {
            return Err(refused(format!(
                "the {side} name {:?} is empty or used twice",
                entry.name
            )));
        }
        let kind = element_kind(&entry.element).ok_or_else(|| {
            refused(format!(
                "{} has element {:?}; a board port is f32, f64, i32 or i64",
                entry.name, entry.element
            ))
        })?;
        let bytes = entry
            .shape
            .iter()
            .try_fold(element_bytes(kind), |total, size| {
                (*size > 0).then(|| total.checked_mul(*size)).flatten()
            });
        if entry.shape.is_empty() || !bytes.is_some_and(|bytes| bytes <= LARGEST_TENSOR_BYTES) {
            return Err(refused(format!(
                "{} has shape {:?}; each size is at least 1 and the tensor at most {LARGEST_TENSOR_BYTES} bytes",
                entry.name, entry.shape
            )));
        }
        specs.push(TensorSpec {
            name: entry.name,
            kind,
            shape: entry.shape,
        });
    }
    Ok(specs)
}

/// Reads and checks a ports file's bytes.
pub fn parse_ports(bytes: &[u8]) -> Result<BoardPorts, ServeError> {
    let file: PortsFile = serde_json::from_slice(bytes)
        .map_err(|error| refused(format!("it is not a ports description: {error}")))?;
    Ok(BoardPorts {
        inputs: tensor_specs("input", file.inputs)?,
        outputs: tensor_specs("output", file.outputs)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_forecaster_s_ports_are_read_in_order() {
        let ports = parse_ports(
            br#"{"inputs":[{"name":"window","element":"f32","shape":[1,513,1]}],
                 "outputs":[{"name":"forecast_error","element":"f32","shape":[1]}]}"#,
        )
        .unwrap();
        assert_eq!(ports.inputs[0].name, "window");
        assert_eq!(ports.inputs[0].shape, vec![1, 513, 1]);
        assert_eq!(ports.outputs[0].kind, ElementKind::F32);
    }

    #[test]
    fn bad_ports_are_refused_with_the_reason() {
        let refusal = |text: &str| parse_ports(text.as_bytes()).unwrap_err().to_string();
        assert!(refusal(r#"{"inputs":[],"outputs":[]}"#).contains("has no input"));
        assert!(
            refusal(
                r#"{"inputs":[{"name":"a","element":"i8","shape":[1]}],"outputs":[{"name":"b","element":"f32","shape":[1]}]}"#
            )
            .contains("f32, f64, i32 or i64")
        );
        assert!(
            refusal(
                r#"{"inputs":[{"name":"a","element":"f32","shape":[0]}],"outputs":[{"name":"b","element":"f32","shape":[1]}]}"#
            )
            .contains("at least 1")
        );
        assert!(
            refusal(
                r#"{"inputs":[{"name":"a","element":"f32","shape":[100000]}],"outputs":[{"name":"b","element":"f32","shape":[1]}]}"#
            )
            .contains("at most")
        );
        assert!(
            refusal(
                r#"{"inputs":[{"name":"a","element":"f32","shape":[1]},{"name":"a","element":"f32","shape":[1]}],"outputs":[{"name":"b","element":"f32","shape":[1]}]}"#
            )
            .contains("used twice")
        );
        assert!(refusal(r#"{"inputs":[],"outputs":[],"path":"/etc"}"#).contains("unknown field"));
    }
}

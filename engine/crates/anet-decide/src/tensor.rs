use crate::errors::{InferError, WorkerSetupError};
use crate::openvino::{ElementType, Port, Tensor};
use std::fmt;

/// The element types a decision model may exchange with the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementKind {
    F32,
    F64,
    I32,
    I64,
}

impl ElementKind {
    pub(crate) fn from_openvino(element_type: ElementType) -> Option<Self> {
        match element_type {
            ElementType::F32 => Some(Self::F32),
            ElementType::I32 => Some(Self::I32),
            ElementType::I64 => Some(Self::I64),
            _ => None,
        }
    }

    pub fn byte_width(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
        }
    }
}

impl fmt::Display for ElementKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I32 => "i32",
            Self::I64 => "i64",
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TensorValue {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

impl TensorValue {
    pub fn kind(&self) -> ElementKind {
        match self {
            Self::F32(_) => ElementKind::F32,
            Self::F64(_) => ElementKind::F64,
            Self::I32(_) => ElementKind::I32,
            Self::I64(_) => ElementKind::I64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
            Self::I32(values) => values.len(),
            Self::I64(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn write_native_bytes(&self, destination: &mut [u8]) {
        match self {
            Self::F32(values) => write_each(destination, values, |value| value.to_ne_bytes()),
            Self::F64(values) => write_each(destination, values, |value| value.to_ne_bytes()),
            Self::I32(values) => write_each(destination, values, |value| value.to_ne_bytes()),
            Self::I64(values) => write_each(destination, values, |value| value.to_ne_bytes()),
        }
    }

    fn from_native_bytes(kind: ElementKind, bytes: &[u8]) -> Self {
        match kind {
            ElementKind::F32 => Self::F32(read_each(bytes, f32::from_ne_bytes)),
            ElementKind::F64 => Self::F64(read_each(bytes, f64::from_ne_bytes)),
            ElementKind::I32 => Self::I32(read_each(bytes, i32::from_ne_bytes)),
            ElementKind::I64 => Self::I64(read_each(bytes, i64::from_ne_bytes)),
        }
    }
}

fn write_each<T: Copy, const WIDTH: usize>(
    destination: &mut [u8],
    values: &[T],
    to_bytes: impl Fn(T) -> [u8; WIDTH],
) {
    let (slots, _remainder) = destination.as_chunks_mut::<WIDTH>();
    for (slot, value) in slots.iter_mut().zip(values) {
        *slot = to_bytes(*value);
    }
}

fn read_each<T, const WIDTH: usize>(bytes: &[u8], from_bytes: impl Fn([u8; WIDTH]) -> T) -> Vec<T> {
    let (chunks, _remainder) = bytes.as_chunks::<WIDTH>();
    chunks.iter().map(|chunk| from_bytes(*chunk)).collect()
}

/// A tensor with the name of the port it goes to or came from.
#[derive(Debug, Clone, PartialEq)]
pub struct NamedTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub value: TensorValue,
}

/// What a compiled model's port expects or produces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub kind: ElementKind,
    pub shape: Vec<usize>,
}

impl TensorSpec {
    pub fn element_count(&self) -> usize {
        self.shape.iter().product()
    }

    pub(crate) fn from_port(port: &Port) -> Result<Self, WorkerSetupError> {
        let name = port.name().map_err(WorkerSetupError::Ports)?;
        let element_type = port.element_type().map_err(WorkerSetupError::Ports)?;
        let kind = ElementKind::from_openvino(element_type).ok_or_else(|| {
            WorkerSetupError::UnsupportedElementType {
                name: name.clone(),
                element_type,
            }
        })?;
        let shape = port
            .shape()
            .map_err(WorkerSetupError::Ports)?
            .iter()
            .map(|dimension| usize::try_from(*dimension).ok())
            .collect::<Option<Vec<usize>>>()
            .ok_or_else(|| WorkerSetupError::DynamicShape { name: name.clone() })?;
        Ok(Self { name, kind, shape })
    }

    /// Checks a caller's tensor against this port before anything is sent
    /// to the worker (DEC-12).
    pub(crate) fn check_input(&self, input: &NamedTensor) -> Result<(), InferError> {
        if input.value.kind() != self.kind {
            return Err(InferError::ElementTypeMismatch {
                name: self.name.clone(),
                expected: self.kind,
                found: input.value.kind(),
            });
        }
        if input.shape != self.shape {
            return Err(InferError::ShapeMismatch {
                name: self.name.clone(),
                expected: self.shape.clone(),
                found: input.shape.clone(),
            });
        }
        if input.value.len() != self.element_count() {
            return Err(InferError::ValueCountMismatch {
                name: self.name.clone(),
                shape: self.shape.clone(),
                expected: self.element_count(),
                found: input.value.len(),
            });
        }
        Ok(())
    }

    /// Copies a checked input into the request's tensor for this port.
    pub(crate) fn write_into(
        &self,
        tensor: &mut Tensor,
        value: &TensorValue,
    ) -> Result<(), InferError> {
        let data = tensor.data_mut().map_err(InferError::Inference)?;
        let expected = self.element_count() * self.kind.byte_width();
        if data.len() != expected {
            return Err(InferError::OutputSizeMismatch {
                name: self.name.clone(),
                expected,
                found: data.len(),
            });
        }
        value.write_native_bytes(data);
        Ok(())
    }

    /// Reads the request's tensor for this port back into a value.
    pub(crate) fn read_from(&self, tensor: &Tensor) -> Result<NamedTensor, InferError> {
        let data = tensor.data().map_err(InferError::Inference)?;
        let expected = self.element_count() * self.kind.byte_width();
        if data.len() != expected {
            return Err(InferError::OutputSizeMismatch {
                name: self.name.clone(),
                expected,
                found: data.len(),
            });
        }
        Ok(NamedTensor {
            name: self.name.clone(),
            shape: self.shape.clone(),
            value: TensorValue::from_native_bytes(self.kind, data),
        })
    }
}

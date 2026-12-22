//! Where an ONNX graph and its weights come from.

use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;

use anet_onnx::{ExternalInitializer, external_initializers};
use ort::AsPointer;
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::session::Session;
use ort::session::builder::SessionBuilder;
use ort::sys::ONNXTensorElementDataType as ElementType;
use ort::value::DynValue;

use crate::Error;

#[derive(Debug, Clone)]
pub enum GraphSource {
    /// A graph on disk, with its weight files next to it.
    File(PathBuf),
    /// The bytes of a graph and of its weight files. ONNX Runtime 1.28 resolves the real path of
    /// the graph and of every weight file before it reads them, and the service's sealed copies
    /// (Linux) are in-memory files that have none, so they load as bytes (specs/0047, TSV-6).
    Memory(GraphInMemory),
}

/// The bytes of one file, given back when nothing reads them any more.
#[derive(Clone)]
pub struct FileBytes(Arc<dyn AsRef<[u8]> + Send + Sync>);

impl FileBytes {
    pub fn new(owner: impl AsRef<[u8]> + Send + Sync + 'static) -> Self {
        Self(Arc::new(owner))
    }

    pub fn bytes(&self) -> &[u8] {
        (*self.0).as_ref()
    }
}

impl std::fmt::Debug for FileBytes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "FileBytes({} bytes)", self.bytes().len())
    }
}

#[derive(Debug, Clone)]
pub struct GraphInMemory {
    pub graph: FileBytes,
    /// Each file the graph may name as the location of its weights, by that name.
    pub weights: Vec<(String, FileBytes)>,
}

impl From<PathBuf> for GraphSource {
    fn from(path: PathBuf) -> Self {
        GraphSource::File(path)
    }
}

impl From<&Path> for GraphSource {
    fn from(path: &Path) -> Self {
        GraphSource::File(path.to_path_buf())
    }
}

impl GraphSource {
    pub(crate) fn commit(&self, builder: SessionBuilder) -> Result<Session, Error> {
        match self {
            GraphSource::File(path) => {
                let mut builder = builder;
                Ok(builder.commit_from_file(path)?)
            }
            GraphSource::Memory(source) => source.commit(builder),
        }
    }
}

impl GraphInMemory {
    fn commit(&self, mut builder: SessionBuilder) -> Result<Session, Error> {
        let graph = self.graph.bytes();
        let initializers = external_initializers(graph)
            .map_err(|error| Error::Model(format!("the graph: {error}")))?;
        for initializer in &initializers {
            let value = borrowed_tensor(initializer, self.bytes_of(initializer)?)?;
            builder = builder.with_external_initializer(&initializer.name, value)?;
        }
        Ok(builder.commit_from_memory(graph)?)
    }

    fn bytes_of(&self, initializer: &ExternalInitializer) -> Result<&[u8], Error> {
        let ExternalInitializer {
            name,
            location,
            offset,
            length,
            ..
        } = initializer;
        let (_, file) = self
            .weights
            .iter()
            .find(|(file_name, _)| file_name == location)
            .ok_or_else(|| {
                Error::Model(format!(
                    "the weights of {name:?} are in {location:?}, which was not given"
                ))
            })?;
        let outside = || {
            Error::Model(format!(
                "the weights of {name:?} lie outside {location:?}, which holds {} bytes",
                file.bytes().len()
            ))
        };
        let start = usize::try_from(*offset).map_err(|_| outside())?;
        let rest = file.bytes().get(start..).ok_or_else(outside)?;
        match length {
            Some(length) => usize::try_from(*length)
                .ok()
                .and_then(|length| rest.get(..length))
                .ok_or_else(outside),
            None => Ok(rest),
        }
    }
}

const ELEMENT_TYPES: [ElementType; 14] = [
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4,
    ElementType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4,
];

/// A tensor over `bytes`, which ONNX Runtime copies once, when it puts it into the graph; the
/// bytes may be given back once the model is loaded (`AddExternalInitializers` in its C API).
/// Handing it the weight files whole (`with_external_initializer_file_in_memory`) copies every
/// weight twice: Largha then peaked at 2,075 MiB (measured 2026-12-22).
fn borrowed_tensor(initializer: &ExternalInitializer, bytes: &[u8]) -> Result<DynValue, Error> {
    let element_type = ELEMENT_TYPES
        .into_iter()
        .find(|element_type| *element_type as i64 == initializer.data_type)
        .ok_or_else(|| {
            Error::Model(format!(
                "the weights of {:?} have element type {}, which is not supported",
                initializer.name, initializer.data_type
            ))
        })?;
    let memory = MemoryInfo::new(
        AllocationDevice::CPU,
        0,
        AllocatorType::Device,
        MemoryType::Default,
    )?;
    let mut value = std::ptr::null_mut();
    // SAFETY: the memory description and the shape are valid for the call. ONNX Runtime checks that
    // the bytes hold the shape and only reads them, and only until the model is loaded; `commit`
    // borrows the files they lie in for that long.
    unsafe {
        let status = (ort::api().CreateTensorWithDataAsOrtValue)(
            memory.ptr(),
            bytes.as_ptr().cast_mut().cast(),
            bytes.len(),
            initializer.dims.as_ptr(),
            initializer.dims.len(),
            element_type,
            &mut value,
        );
        ort::Error::result_from_status(status)?;
    }
    let value = NonNull::new(value)
        .ok_or_else(|| Error::Model("ONNX Runtime returned no tensor".to_string()))?;
    // SAFETY: a value ONNX Runtime just created, owned by nothing else and by no session.
    Ok(unsafe { DynValue::from_ptr(value, None) })
}

#[cfg(all(test, feature = "downloaded-runtime"))]
mod tests {
    use super::*;
    use crate::onnx::{Device, session};
    use ort::value::Tensor;

    const GRAPH: &[u8] = include_bytes!("../tests/fixtures/external_weights.onnx");

    fn in_memory(location: &str, weights: impl AsRef<[u8]> + Send + Sync + 'static) -> GraphSource {
        GraphSource::Memory(GraphInMemory {
            graph: FileBytes::new(GRAPH),
            weights: vec![(location.to_owned(), FileBytes::new(weights))],
        })
    }

    /// Weights that say when they are given back.
    struct Watched(Vec<u8>, Arc<std::sync::atomic::AtomicBool>);

    impl AsRef<[u8]> for Watched {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    impl Drop for Watched {
        fn drop(&mut self) {
            self.1.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn a_graph_in_memory_uses_the_weights_it_is_given() {
        let given_back = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let weights = [10.0f32.to_le_bytes(), 20.0f32.to_le_bytes()].concat();
        let source = in_memory("model.onnx.data", Watched(weights, Arc::clone(&given_back)));
        let mut session = session(&source, Device::Cpu, Some(1)).unwrap();
        assert!(!given_back.load(std::sync::atomic::Ordering::SeqCst));
        drop(source);
        assert!(given_back.load(std::sync::atomic::Ordering::SeqCst));
        let x = Tensor::from_array(([2usize], vec![1.0f32, 2.0])).unwrap();
        let outputs = session.run(ort::inputs!["x" => x]).unwrap();
        let (_, sum) = outputs["y"].try_extract_tensor::<f32>().unwrap();
        assert_eq!(sum, [11.0, 22.0]);
    }

    #[test]
    fn missing_or_short_weights_are_refused() {
        for source in [
            in_memory("other.data", [0; 8]),
            in_memory("model.onnx.data", [0; 4]),
        ] {
            assert!(session(&source, Device::Cpu, Some(1)).is_err());
        }
    }
}

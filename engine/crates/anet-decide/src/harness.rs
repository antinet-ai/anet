//! The reader harness of the fuzz targets (specs/0024, FMT-11): the
//! packaged runtime loaded the way `DecisionRuntime` loads it, without a
//! store, and one read of arbitrary bytes per input through the engine's
//! own call. Compiled only with the `fuzz-harness` feature.

use crate::openvino::{ApiError, Core, Tensor};
use crate::package::{DeviceSet, PackageError, Platform, write_runtime_bundle};
use crate::runtime::open_library;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum HarnessError {
    #[error("Could not package the runtime: {0}")]
    Package(#[from] PackageError),
    #[error("The host platform is not one the engine supports")]
    UnsupportedHost,
    #[error("Could not open the runtime library {name}: {source}")]
    Library {
        name: String,
        #[source]
        source: libloading::Error,
    },
    #[error("Could not bind the OpenVINO C API from {name}: {reason}")]
    CApiBinding { name: String, reason: String },
    #[error("Could not create the OpenVINO core: {0}")]
    Core(#[source] ApiError),
}

pub struct ReaderHarness {
    core: Core,
    _libraries: Vec<libloading::Library>,
}

impl ReaderHarness {
    /// Packages `archive` into `bundle_directory`, which must not exist,
    /// loads the libraries in the engine's order and creates a core on the
    /// bundle's registry. One per process, like the runtime itself.
    pub fn from_archive(archive: &Path, bundle_directory: &Path) -> Result<Self, HarnessError> {
        let platform = Platform::host().ok_or(HarnessError::UnsupportedHost)?;
        let packaged =
            write_runtime_bundle(archive, platform, DeviceSet::CPU_ONLY, bundle_directory)?;
        let load_order = packaged.layout.load_order();
        let (c_api_name, dependencies) = load_order
            .split_last()
            .expect("the load order always ends with the C API");
        let mut libraries = Vec::with_capacity(dependencies.len());
        for name in dependencies {
            let library = open_library(&bundle_directory.join(name)).map_err(|source| {
                HarnessError::Library {
                    name: (*name).to_string(),
                    source,
                }
            })?;
            libraries.push(library);
        }
        openvino_sys::library::load_from(bundle_directory.join(c_api_name)).map_err(|reason| {
            HarnessError::CApiBinding {
                name: (*c_api_name).to_string(),
                reason,
            }
        })?;
        let core = Core::with_registry(&bundle_directory.join(crate::package::REGISTRY_FILE_NAME))
            .map_err(HarnessError::Core)?;
        Ok(Self {
            core,
            _libraries: libraries,
        })
    }

    /// Reads `bytes` as a model, with `weights` in a tensor for an IR
    /// input, and drops the result: a refusal is the expected outcome for
    /// most inputs, and the harness only asks that it is a clean one.
    pub fn read(&self, bytes: &[u8], weights: Option<&[u8]>) -> Result<(), ApiError> {
        let weights_tensor = match weights {
            Some(weights) => Some(Tensor::from_bytes(weights)?),
            None => None,
        };
        let model = self
            .core
            .read_model_from_memory(bytes, weights_tensor.as_ref())?;
        drop(model);
        Ok(())
    }
}

//! The signed OpenVINO runtime bundle and its one-per-process load (DEC-1 to
//! DEC-5, DEC-8 and DEC-13).

use crate::errors::{DescriptorError, LoadRuntimeError};
use crate::images::{LoadedLibrary, check_runtime_images};
use crate::runtime_attempt::{AttemptRecord, LoadingAttempt, RuntimeAttempt};
use anet_host::{EngineBudget, MemoryReservation};
use anet_trust::{
    Action, BundleKind, Resource, SecurityEvent, SecurityEventKind, SecurityLog, Session,
    Sha256Digest, VerifiedBundle,
};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const DESCRIPTOR_FORMAT_VERSION: u32 = 1;

const SECURITY_EVENT_SOURCE: &str = "anet-decide";

/// `runtime.json`, the entry of a runtime bundle: which libraries to load,
/// in what order, and where the plugin registry is. The last library must
/// be the OpenVINO C API library, the one the bindings call.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeDescriptor {
    pub format_version: u32,
    pub openvino_version: String,
    pub load_order: Vec<String>,
    pub plugins_registry: String,
}

impl RuntimeDescriptor {
    fn from_json(bytes: &[u8], bundle: &VerifiedBundle) -> Result<Self, DescriptorError> {
        let descriptor = Self::parse(bytes)?;
        for name in descriptor
            .load_order
            .iter()
            .chain([&descriptor.plugins_registry])
        {
            if bundle.file_path(name).is_none() {
                return Err(DescriptorError::FileNotListed(name.clone()));
            }
        }
        Ok(descriptor)
    }

    /// Everything the descriptor must say, before its files are looked up
    /// in the bundle.
    fn parse(bytes: &[u8]) -> Result<Self, DescriptorError> {
        let descriptor: Self = serde_json::from_slice(bytes).map_err(DescriptorError::Malformed)?;
        if descriptor.format_version != DESCRIPTOR_FORMAT_VERSION {
            return Err(DescriptorError::UnsupportedFormatVersion(
                descriptor.format_version,
            ));
        }
        let Some(c_api) = descriptor.load_order.last() else {
            return Err(DescriptorError::EmptyLoadOrder);
        };
        if !is_c_api_library(c_api) {
            return Err(DescriptorError::CApiNotLast(c_api.clone()));
        }
        Ok(descriptor)
    }
}

/// The `runtime.json` parser, for its fuzz target (specs/0067, TMF-13).
#[cfg(fuzzing)]
#[doc(hidden)]
pub fn fuzz_runtime_descriptor(bytes: &[u8]) {
    let _ = RuntimeDescriptor::parse(bytes);
}

/// `libopenvino_c.so.2641`, `libopenvino_c.2641.dylib` or `openvino_c.dll`.
fn is_c_api_library(name: &str) -> bool {
    let without_prefix = name.strip_prefix("lib").unwrap_or(name);
    without_prefix
        .strip_prefix("openvino_c")
        .is_some_and(|rest| rest.starts_with('.'))
}

/// The process-wide record of the one runtime attempt. It is marked loading
/// before the first library opens, because `openvino-sys` keeps the first
/// bound library for the life of the process and loaded images may never
/// unload, so a later attempt must be refused whether or not the first one
/// succeeded (DEC-2).
static ATTEMPT: AttemptRecord<DecisionRuntime> = AttemptRecord::new();

#[derive(Debug)]
pub struct DecisionRuntime {
    bundle: VerifiedBundle,
    descriptor: RuntimeDescriptor,
    directory: PathBuf,
    registry_path: PathBuf,
    library_build: String,
    _memory: MemoryReservation,
    _libraries: Vec<libloading::Library>,
}

impl DecisionRuntime {
    /// Verifies and loads the runtime bundle, once per process. The bundle
    /// must already be verified by the store; the budget keeps the runtime
    /// reservation until the process ends. The caller must be permitted
    /// `LoadModel` (specs/0014, ACC-23).
    pub fn load(
        session: &Session,
        bundle: VerifiedBundle,
        budget: &Arc<EngineBudget>,
    ) -> Result<Arc<Self>, LoadRuntimeError> {
        bundle
            .access()
            .authorize(session, Action::LoadModel, Resource::Engine)?;
        let digest = bundle.digest();
        let security_log = Arc::clone(bundle.security_log());
        match Self::load_unrecorded(bundle, budget) {
            Ok((runtime, attempt)) => {
                let event =
                    SecurityEvent::new(SecurityEventKind::RuntimeLoaded, SECURITY_EVENT_SOURCE)
                        .field("bundle", digest)
                        .field("version", runtime.bundle.version())
                        .field("signer", runtime.bundle.signer())
                        .field(
                            "openvino_version",
                            runtime.descriptor.openvino_version.as_str(),
                        )
                        .field("library_build", runtime.library_build.as_str())
                        .field("directory", runtime.directory.display().to_string());
                // A failed record leaves the process without a runtime for
                // good, since the C API is already bound (DEC-1, DEC-13):
                // the attempt is dropped unfinished, which marks it failed.
                security_log.record(event)?;
                let runtime = Arc::new(runtime);
                attempt.finish(Arc::clone(&runtime));
                Ok(runtime)
            }
            Err(error) => {
                let event = SecurityEvent::new(
                    SecurityEventKind::RuntimeLoadRefused,
                    SECURITY_EVENT_SOURCE,
                )
                .field("bundle", digest)
                .display_field("error", &error);
                Err(record_refusal(&security_log, event, error))
            }
        }
    }

    /// The runtime this process loaded, if any.
    pub fn loaded() -> Option<Arc<Self>> {
        match ATTEMPT.state() {
            RuntimeAttempt::Loaded { runtime, .. } => Some(runtime),
            RuntimeAttempt::NotAttempted
            | RuntimeAttempt::Loading { .. }
            | RuntimeAttempt::Failed { .. } => None,
        }
    }

    /// Where this process's one runtime attempt stands: not attempted,
    /// loading, failed or loaded, with the bundle's digest.
    pub fn attempt() -> RuntimeAttempt<Self> {
        ATTEMPT.state()
    }

    fn load_unrecorded(
        bundle: VerifiedBundle,
        budget: &Arc<EngineBudget>,
    ) -> Result<(Self, LoadingAttempt<'static, Self>), LoadRuntimeError> {
        if !bundle.role().is_inference_runtime() || bundle.kind() != BundleKind::Base {
            return Err(LoadRuntimeError::NotARuntimeBundle {
                role: bundle.role(),
                kind: bundle.kind(),
            });
        }
        anet_host::ensure_supported_cpu()?;
        let descriptor_bytes = bundle.read_file(bundle.entry_name())?;
        let descriptor = RuntimeDescriptor::from_json(&descriptor_bytes, &bundle)?;
        let directory = bundle
            .entry_path()
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| DescriptorError::FileNotListed(bundle.entry_name().to_string()))?;
        let registry_path = directory.join(&descriptor.plugins_registry);
        let runtime_bytes: u64 = bundle.files().iter().map(|file| file.size).sum();
        let memory = budget.reserve_making_room(runtime_bytes, "The decision runtime")?;

        let (c_api_name, dependencies) = descriptor
            .load_order
            .split_last()
            .ok_or(DescriptorError::EmptyLoadOrder)?;
        // Committed before the first library opens: an image that was loaded
        // once cannot be relied on to unload again (dyld never unloads images
        // with thread-local storage), so a later attempt would mix bundles.
        let attempt = ATTEMPT.begin(bundle.digest())?;
        let mut libraries = Vec::with_capacity(dependencies.len());
        for name in dependencies {
            let path = verified_path(&bundle, name)?;
            let library = open_library(path).map_err(|source| LoadRuntimeError::Library {
                name: name.clone(),
                source,
            })?;
            libraries.push(library);
        }
        let c_api_path = verified_path(&bundle, c_api_name)?;
        openvino_sys::library::load_from(c_api_path.to_path_buf()).map_err(|reason| {
            LoadRuntimeError::CApiBinding {
                name: c_api_name.clone(),
                reason,
            }
        })?;

        // The bound library must be the release the descriptor was written
        // for, since the bindings and the plugin registry are made for it.
        let library_build = crate::openvino::version().map_err(LoadRuntimeError::Version)?;
        if !library_build.starts_with(&descriptor.openvino_version) {
            return Err(LoadRuntimeError::VersionMismatch {
                declared: descriptor.openvino_version.clone(),
                found: library_build,
            });
        }

        let runtime = Self {
            bundle,
            descriptor,
            directory,
            registry_path,
            library_build,
            _memory: memory,
            _libraries: libraries,
        };
        runtime.check_images()?;
        Ok((runtime, attempt))
    }

    /// Checks that every OpenVINO and TBB image in the process comes from
    /// the bundle and that the libraries the engine loaded are mapped from
    /// the files the store hashed (DEC-4, DEC-5). Called after the runtime
    /// loads and after every model compiles, since plugins and frontends
    /// load lazily.
    pub(crate) fn check_images(&self) -> Result<(), crate::errors::ImageCheckError> {
        let loaded: Vec<LoadedLibrary<'_>> = self
            .descriptor
            .load_order
            .iter()
            .filter_map(|name| {
                Some(LoadedLibrary {
                    name,
                    path: self.bundle.file_path(name)?,
                    #[cfg(any(target_os = "linux", target_os = "android"))]
                    handle: self.bundle.file_handle(name)?,
                })
            })
            .collect();
        check_runtime_images(&self.directory, &loaded)
    }

    pub fn descriptor(&self) -> &RuntimeDescriptor {
        &self.descriptor
    }

    /// The build the loaded library reports, such as
    /// `2026.4.1-22982-07f9c262b05`.
    pub fn library_build(&self) -> &str {
        &self.library_build
    }

    pub fn bundle_digest(&self) -> Sha256Digest {
        self.bundle.digest()
    }

    /// The bundle directory every runtime image must come from.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub(crate) fn registry_path(&self) -> &Path {
        &self.registry_path
    }

    /// The libraries the engine loaded itself, in load order.
    pub fn load_order(&self) -> &[String] {
        &self.descriptor.load_order
    }
}

fn verified_path<'bundle>(
    bundle: &'bundle VerifiedBundle,
    name: &str,
) -> Result<&'bundle Path, LoadRuntimeError> {
    bundle
        .file_path(name)
        .ok_or_else(|| DescriptorError::FileNotListed(name.to_string()).into())
}

/// Opens a dependency by its verified absolute path. The library's own
/// dependencies are found among the libraries already loaded, which is why
/// the descriptor's order matters.
#[cfg(not(windows))]
pub(crate) fn open_library(path: &Path) -> Result<libloading::Library, libloading::Error> {
    unsafe { libloading::Library::new(path) }
}

/// With flags 0 Windows would search a dependency's own dependencies in the
/// application's directory and the system, not next to it; these flags add
/// the loaded library's directory, which is the verified bundle.
#[cfg(windows)]
pub(crate) fn open_library(path: &Path) -> Result<libloading::Library, libloading::Error> {
    use libloading::os::windows::{
        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, Library,
    };
    let library = unsafe {
        Library::load_with_flags(
            path,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    }?;
    Ok(library.into())
}

pub(crate) fn record_refusal<E>(security_log: &SecurityLog, event: SecurityEvent, refusal: E) -> E
where
    E: From<(Box<E>, anet_trust::errors::SecurityLogError)>,
{
    match security_log.record(event) {
        Ok(_sequence) => refusal,
        Err(log) => E::from((Box::new(refusal), log)),
    }
}

impl From<(Box<LoadRuntimeError>, anet_trust::errors::SecurityLogError)> for LoadRuntimeError {
    fn from((refusal, log): (Box<LoadRuntimeError>, anet_trust::errors::SecurityLogError)) -> Self {
        Self::SecurityLogAfterRefusal { refusal, log }
    }
}

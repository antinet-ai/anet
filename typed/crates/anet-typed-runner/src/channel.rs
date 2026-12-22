//! The runner as a worker of the anet service (specs/0047, TSV-6): its standard input is one end
//! of the service's private channel, it opens no listener and no connection, and it loads the
//! model from the verified files the service hands over.
//!
//! On Linux the files arrive as the service's sealed copies (descriptors). The runner maps the
//! graph and its weight files and gives ONNX Runtime their bytes. The libraries, the tokenizer and
//! the decision settings are opened by path, so the runner links each copy into a private
//! directory under its bundle name; every path there resolves to a descriptor this process holds. On Windows the service duplicates its pinned handles into the runner and names
//! the stored paths, and elsewhere it names the verified paths, as for its language-model worker.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anet_typed_decision::{RawDecision, RawQuestion};
use anet_typed_protocol::{
    FromRunner, INVALID_REQUEST, RUNNER_PACKET_LIMITS, RUNNER_PROTOCOL_VERSION, RunnerDevice,
    TOO_MANY_OPTIONS, ToRunner,
};
use anet_worker_channel::framing::{Packet, ProtocolError, WireFile};
#[cfg(any(target_os = "linux", target_os = "android"))]
use anet_worker_channel::sealed::map_sealed;
use anet_worker_channel::transport::{ChannelReader, ChannelWriter, ReceivedDescriptor};

use crate::engine::Engine;
use crate::graph::GraphSource;
#[cfg(any(target_os = "linux", target_os = "android"))]
use crate::graph::{FileBytes, GraphInMemory};
use crate::server::{DeviceRequest, RunnerConfig, load, ordinal_unsupported, warm_up};
use crate::{Error, QuestionOutput};

/// The most files one bundle may hand over: a graph, its weights, a tokenizer and two configs.
const MAX_FILES: usize = 64;

fn channel_error(error: impl std::fmt::Display) -> Error {
    Error::Model(format!("the service channel failed: {error}"))
}

struct Channel {
    reader: ChannelReader,
    writer: ChannelWriter,
}

impl Channel {
    fn receive(&mut self) -> Result<Option<(u64, ToRunner, Vec<ReceivedDescriptor>)>, Error> {
        match self.reader.receive(&RUNNER_PACKET_LIMITS) {
            Ok(received) => {
                let message = received.packet.parse::<ToRunner>().map_err(channel_error)?;
                Ok(Some((
                    received.packet.request,
                    message,
                    received.descriptors,
                )))
            }
            Err(ProtocolError::Closed) => Ok(None),
            Err(error) => Err(channel_error(error)),
        }
    }

    fn send(&mut self, request: u64, message: &FromRunner) -> Result<(), Error> {
        let packet = Packet::message(request, message, Vec::new()).map_err(channel_error)?;
        self.writer.send(&packet, &[]).map_err(channel_error)
    }
}

/// A handed-over file and what keeps it valid while the model may read it.
struct HeldFile {
    path: PathBuf,
    /// The descriptor (Linux) or handle (Windows) behind `path`.
    _hold: Option<Held>,
}

#[cfg(unix)]
type Held = ReceivedDescriptor;
#[cfg(windows)]
type Held = std::os::windows::io::OwnedHandle;

/// The private directory of links to the sealed copies, removed when the runner ends.
#[cfg(any(target_os = "linux", target_os = "android"))]
struct LinkDirectory {
    path: PathBuf,
}

#[cfg(any(target_os = "linux", target_os = "android"))]
impl LinkDirectory {
    fn create() -> Result<Self, Error> {
        use std::os::unix::fs::DirBuilderExt;
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| Error::Model(e.to_string()))?
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("anet-typed-runner-{}-{unique}", std::process::id()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(|e| Error::Model(format!("creating {}: {e}", path.display())))?;
        Ok(Self { path })
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
impl Drop for LinkDirectory {
    fn drop(&mut self) {
        // The links point at descriptors that close with the process; the directory is only
        // the names, and a runner that cannot remove it leaves an empty private directory.
        if let Err(error) = std::fs::remove_dir_all(&self.path) {
            eprintln!(
                "anet-typed runner: could not remove {}: {error}",
                self.path.display()
            );
        }
    }
}

/// A file name the runner accepts: one plain component, as the bundle lists it.
fn check_name(name: &str) -> Result<(), String> {
    let plain = !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains(['/', '\\', '\0'])
        && Path::new(name).components().count() == 1;
    if plain {
        Ok(())
    } else {
        Err(format!("{name:?} is not a plain file name"))
    }
}

struct Files {
    held: HashMap<String, HeldFile>,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    links: Option<LinkDirectory>,
}

impl Files {
    fn new() -> Self {
        Self {
            held: HashMap::new(),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            links: None,
        }
    }

    fn take(
        &mut self,
        name: String,
        file: WireFile,
        descriptors: Vec<ReceivedDescriptor>,
    ) -> Result<(), String> {
        check_name(&name)?;
        if self.held.contains_key(&name) {
            return Err(format!("{name:?} was handed over twice"));
        }
        if self.held.len() >= MAX_FILES {
            return Err(format!("a model holds at most {MAX_FILES} files"));
        }
        let held = self.hold(&name, file, descriptors)?;
        self.held.insert(name, held);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn hold(
        &mut self,
        name: &str,
        file: WireFile,
        descriptors: Vec<ReceivedDescriptor>,
    ) -> Result<HeldFile, String> {
        use std::os::fd::AsRawFd;
        let WireFile::Descriptor { index: 0 } = file else {
            return Err(format!(
                "{name:?} must arrive as the packet's one descriptor"
            ));
        };
        let mut descriptors = descriptors.into_iter();
        let (Some(descriptor), None) = (descriptors.next(), descriptors.next()) else {
            return Err(format!(
                "{name:?} did not arrive with exactly one descriptor"
            ));
        };
        if self.links.is_none() {
            self.links = Some(LinkDirectory::create().map_err(|e| e.to_string())?);
        }
        let directory = &self.links.as_ref().expect("created above").path;
        let path = directory.join(name);
        let target = format!("/proc/self/fd/{}", descriptor.as_raw_fd());
        std::os::unix::fs::symlink(&target, &path)
            .map_err(|e| format!("linking {}: {e}", path.display()))?;
        Ok(HeldFile {
            path,
            _hold: Some(descriptor),
        })
    }

    #[cfg(windows)]
    fn hold(
        &mut self,
        name: &str,
        file: WireFile,
        descriptors: Vec<ReceivedDescriptor>,
    ) -> Result<HeldFile, String> {
        use std::os::windows::io::{FromRawHandle, OwnedHandle, RawHandle};
        drop(descriptors);
        let WireFile::Handle { value, path } = file else {
            return Err(format!("{name:?} must arrive as a duplicated handle"));
        };
        // SAFETY: the service duplicated this handle into this process for this file and does
        // not use the value itself; owning it here closes it when the runner ends.
        let handle = unsafe { OwnedHandle::from_raw_handle(value as usize as RawHandle) };
        Ok(HeldFile {
            path: PathBuf::from(path),
            _hold: Some(handle),
        })
    }

    #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
    fn hold(
        &mut self,
        name: &str,
        file: WireFile,
        descriptors: Vec<ReceivedDescriptor>,
    ) -> Result<HeldFile, String> {
        if !descriptors.is_empty() {
            return Err(format!(
                "{name:?} arrived with descriptors this platform does not use"
            ));
        }
        let WireFile::Path { path } = file else {
            return Err(format!("{name:?} must arrive as its verified path"));
        };
        Ok(HeldFile {
            path: PathBuf::from(path),
            _hold: None,
        })
    }

    fn path(&self, name: &str) -> Result<PathBuf, String> {
        self.held
            .get(name)
            .map(|file| file.path.clone())
            .ok_or_else(|| format!("{name:?} was not handed over"))
    }

    /// The graph and every file it may name as weights: all but the runtime's own files and the
    /// two the runner reads itself.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn graph(&self, request: &LoadRequest<'_>) -> Result<GraphSource, String> {
        let not_weights = |name: &str| {
            [
                request.runtime,
                request.graph,
                request.tokenizer,
                request.decision,
            ]
            .contains(&name)
                || request.cuda_libraries.iter().any(|lib| lib == name)
        };
        let weights = self
            .held
            .keys()
            .filter(|name| !not_weights(name))
            .map(|name| Ok((name.clone(), self.map_file(name)?)))
            .collect::<Result<_, String>>()?;
        Ok(GraphSource::Memory(GraphInMemory {
            graph: self.map_file(request.graph)?,
            weights,
        }))
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn graph(&self, request: &LoadRequest<'_>) -> Result<GraphSource, String> {
        Ok(self.path(request.graph)?.into())
    }

    /// Lets go of the sealed copies the load has read, all but the runtime libraries. The service
    /// lets go of its own once the model is loaded, and only then is their memory free
    /// (specs/0169, TPM-1).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn release_model_files(
        &mut self,
        runtime: &str,
        cuda_libraries: &[String],
    ) -> Result<(), String> {
        let released: Vec<HeldFile> = self
            .held
            .extract_if(|name, _| name != runtime && !cuda_libraries.contains(name))
            .map(|(_, file)| file)
            .collect();
        for file in released {
            std::fs::remove_file(&file.path)
                .map_err(|error| format!("removing {}: {error}", file.path.display()))?;
        }
        Ok(())
    }

    /// A sealed copy, mapped until nothing reads it.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn map_file(&self, name: &str) -> Result<FileBytes, String> {
        let failed = |error: &dyn std::fmt::Display| format!("{name:?} {error}");
        let descriptor = self
            .held
            .get(name)
            .and_then(|file| file._hold.as_ref())
            .ok_or_else(|| format!("{name:?} was not handed over"))?;
        let file = descriptor.try_clone().map_err(|error| failed(&error))?;
        let length = std::fs::File::from(descriptor.try_clone().map_err(|error| failed(&error))?)
            .metadata()
            .map_err(|error| failed(&error))?
            .len();
        let mapping = map_sealed(file, length).map_err(|error| failed(&error))?;
        Ok(FileBytes::new(mapping))
    }

    /// ONNX Runtime reads a graph's weight files from the graph's own directory, so every file of
    /// the model must sit in one directory; the runtime and CUDA libraries come from their own
    /// bundles.
    fn check_one_directory(&self, runtime: &str, cuda_libraries: &[String]) -> Result<(), String> {
        let mut parents = self
            .held
            .iter()
            .filter(|(name, _)| {
                name.as_str() != runtime && !cuda_libraries.iter().any(|lib| lib == *name)
            })
            .map(|(_, file)| file.path.parent());
        let first = parents.next().flatten();
        if parents.all(|parent| parent == first) {
            Ok(())
        } else {
            Err("the handed-over files are not in one directory".to_string())
        }
    }
}

fn raw_of(output: crate::Output) -> RawDecision {
    RawDecision {
        questions: output
            .questions
            .into_iter()
            .map(|QuestionOutput { logits, act_logits }| RawQuestion { logits, act_logits })
            .collect(),
        input_tokens: output.input_tokens,
        state_tokens: output.state_tokens,
        state_truncated: output.state_truncated,
    }
}

/// The most resident memory this process has held, from the kernel (TRF-6).
#[cfg(unix)]
fn peak_resident_bytes() -> Result<u64, String> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage` writes the whole structure for RUSAGE_SELF.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return Err(format!(
            "the peak memory could not be read: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: initialised by the successful call above.
    let maximum = unsafe { usage.assume_init() }.ru_maxrss;
    let maximum = u64::try_from(maximum).map_err(|_| "the peak memory is negative".to_string())?;
    // Linux counts kibibytes, macOS bytes.
    if cfg!(target_os = "macos") {
        Ok(maximum)
    } else {
        Ok(maximum.saturating_mul(1024))
    }
}

#[cfg(windows)]
fn peak_resident_bytes() -> Result<u64, String> {
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: an all-zero PROCESS_MEMORY_COUNTERS is a valid value of the plain C structure.
    let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: the counters structure is sized as the call states.
    if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) } == 0 {
        return Err(format!(
            "the peak memory could not be read: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(windows_peak(
        counters.PeakWorkingSetSize as u64,
        counters.PeakPagefileUsage as u64,
    ))
}

/// The peak a reservation must cover on Windows: the larger of the peak working set and the peak
/// commit (`PeakPagefileUsage`, the private bytes a job object's memory limit counts). The working
/// set alone left memory out: Largha read 511 MiB there, under its own 550 MiB of weights,
/// because Windows trims pages from it while committed memory stays charged (found 2026-11-17).
#[cfg(any(windows, test))]
fn windows_peak(peak_working_set: u64, peak_commit: u64) -> u64 {
    peak_working_set.max(peak_commit)
}

/// Loads ONNX Runtime from the handed library before any model (TRF-3).
#[cfg(feature = "runtime-from-bundle")]
fn load_runtime(path: &Path) -> Result<(), String> {
    let committed = ort::init_from(path)
        .map_err(|error| format!("ONNX Runtime could not be loaded: {error}"))?
        .commit();
    if committed {
        Ok(())
    } else {
        Err("ONNX Runtime was already set up before the handed library was loaded".to_string())
    }
}

#[cfg(not(feature = "runtime-from-bundle"))]
fn load_runtime(_path: &Path) -> Result<(), String> {
    Err("this runner links its own ONNX Runtime; the anet service starts the runner built with runtime-from-bundle".to_string())
}

fn decide(
    model: &dyn Engine,
    state: &serde_json::Value,
    questions: &serde_json::Value,
) -> FromRunner {
    if let Some(question) = ordinal_unsupported(model, questions) {
        return FromRunner::Refused {
            code: INVALID_REQUEST.to_string(),
            message: format!(
                "question {question:?}: this model has no ordinal head; ask it without \"ordinal\""
            ),
        };
    }
    match model.run_images(state, questions, &[]) {
        Ok(output) => match peak_resident_bytes() {
            Ok(peak_resident_bytes) => FromRunner::Decided {
                raw: raw_of(output),
                peak_resident_bytes,
            },
            Err(message) => FromRunner::Failed { message },
        },
        Err(Error::Decision(anet_typed_decision::Error::TooManyOptions {
            question,
            options,
            head_max_len,
        })) => FromRunner::Refused {
            code: TOO_MANY_OPTIONS.to_string(),
            message: format!(
                "question {question:?}: {options} options exceed the model's option budget (head_max_len={head_max_len})"
            ),
        },
        Err(Error::Decision(error)) => FromRunner::Refused {
            code: INVALID_REQUEST.to_string(),
            message: error.to_string(),
        },
        Err(error) => FromRunner::Failed {
            message: error.to_string(),
        },
    }
}

/// Serves the service until it closes the channel.
pub fn run_channel() -> Result<(), Error> {
    let (reader, writer) =
        anet_worker_channel::transport::inherited_channel().map_err(channel_error)?;
    let mut channel = Channel { reader, writer };
    match channel.receive()? {
        Some((request, ToRunner::Hello { version }, descriptors)) if descriptors.is_empty() => {
            if version != RUNNER_PROTOCOL_VERSION {
                let message = format!(
                    "the service speaks runner protocol {version}; this runner speaks {RUNNER_PROTOCOL_VERSION}"
                );
                channel.send(
                    request,
                    &FromRunner::Failed {
                        message: message.clone(),
                    },
                )?;
                return Err(Error::Model(message));
            }
            channel.send(
                request,
                &FromRunner::Hello {
                    version: RUNNER_PROTOCOL_VERSION,
                },
            )?;
        }
        Some(_) => return Err(Error::Model("the service did not greet first".into())),
        None => return Ok(()),
    }
    let mut files = Files::new();
    let mut model: Option<Box<dyn Engine>> = None;
    while let Some((request, message, descriptors)) = channel.receive()? {
        let reply = match message {
            ToRunner::Hello { .. } => FromRunner::Failed {
                message: "the service greeted twice".into(),
            },
            ToRunner::File { name, file } => match files.take(name, file, descriptors) {
                Ok(()) => continue,
                Err(message) => FromRunner::Failed { message },
            },
            ToRunner::Load { .. } if model.is_some() => FromRunner::Failed {
                message: "the model is already loaded".into(),
            },
            ToRunner::Load {
                runtime,
                graph,
                tokenizer,
                decision,
                threads,
                device,
                cuda_libraries,
            } => match load_from(
                &files,
                &LoadRequest {
                    runtime: &runtime,
                    graph: &graph,
                    tokenizer: &tokenizer,
                    decision: &decision,
                    threads,
                    device,
                    cuda_libraries: &cuda_libraries,
                },
            ) {
                Ok((loaded, reply)) => {
                    #[cfg(any(target_os = "linux", target_os = "android"))]
                    files
                        .release_model_files(&runtime, &cuda_libraries)
                        .map_err(Error::Model)?;
                    model = Some(loaded);
                    reply
                }
                Err(message) => FromRunner::Failed { message },
            },
            ToRunner::Decide { state, questions } => match &model {
                Some(model) => decide(model.as_ref(), &state, &questions),
                None => FromRunner::Failed {
                    message: "no model is loaded".into(),
                },
            },
        };
        let failed = matches!(reply, FromRunner::Failed { .. });
        channel.send(request, &reply)?;
        if failed && model.is_none() {
            return Err(Error::Model("the runner could not set up its model".into()));
        }
    }
    Ok(())
}

/// What a `Load` asks for, by the names the files were handed under.
struct LoadRequest<'a> {
    runtime: &'a str,
    graph: &'a str,
    tokenizer: &'a str,
    decision: &'a str,
    threads: u32,
    device: RunnerDevice,
    cuda_libraries: &'a [String],
}

/// specs/0111 GDR-5: the CUDA provider has no RUNPATH and the runner's environment is cleared, so
/// each NVIDIA library is loaded by its full path first; a library already loaded satisfies the
/// provider's NEEDED entry of the same SONAME.
#[cfg(all(unix, feature = "cuda"))]
fn load_cuda_libraries(paths: &[PathBuf]) -> Result<(), String> {
    use std::os::unix::ffi::OsStrExt;
    for path in paths {
        let name = std::ffi::CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("{} holds a NUL byte", path.display()))?;
        // SAFETY: a NUL-terminated path; the library stays loaded for the life of the runner.
        let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
        if handle.is_null() {
            // SAFETY: dlerror returns the thread's last loader error as a C string, or null.
            let reason = unsafe { libc::dlerror() };
            let reason = if reason.is_null() {
                "no reason given".to_string()
            } else {
                // SAFETY: a non-null dlerror result is a NUL-terminated string.
                unsafe { std::ffi::CStr::from_ptr(reason) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(format!("{} could not be loaded: {reason}", path.display()));
        }
    }
    Ok(())
}

#[cfg(not(all(unix, feature = "cuda")))]
fn load_cuda_libraries(_paths: &[PathBuf]) -> Result<(), String> {
    Err("this runner was built without CUDA; the service asked for a CUDA device".to_string())
}

/// The engine's device request for a `Load`, with the libraries loaded first for CUDA.
fn device_for(files: &Files, request: &LoadRequest<'_>) -> Result<DeviceRequest, String> {
    match request.device {
        RunnerDevice::Cpu => {
            if !request.cuda_libraries.is_empty() {
                return Err("a CPU load names CUDA libraries".to_string());
            }
            Ok(DeviceRequest::Cpu)
        }
        RunnerDevice::Cuda { index } => {
            if request.cuda_libraries.is_empty() {
                return Err("a CUDA load names no CUDA libraries".to_string());
            }
            let paths = request
                .cuda_libraries
                .iter()
                .map(|name| files.path(name))
                .collect::<Result<Vec<_>, _>>()?;
            load_cuda_libraries(&paths)?;
            let index =
                i32::try_from(index).map_err(|_| format!("{index} is not a device index"))?;
            Ok(DeviceRequest::Cuda(index))
        }
    }
}

fn load_from(
    files: &Files,
    request: &LoadRequest<'_>,
) -> Result<(Box<dyn Engine>, FromRunner), String> {
    let LoadRequest {
        runtime,
        tokenizer,
        decision,
        threads,
        ..
    } = *request;
    files.check_one_directory(runtime, request.cuda_libraries)?;
    let threads = usize::try_from(threads)
        .ok()
        .filter(|threads| *threads > 0)
        .ok_or_else(|| format!("{threads} is not a thread count"))?;
    let runtime_path = files.path(runtime)?;
    let config = RunnerConfig {
        graph_fp32: Some(files.graph(request)?),
        graph_fp16: None,
        vision_graph: None,
        tokenizer: Some(files.path(tokenizer)?),
        gguf: None,
        mmproj: None,
        llama_dir: None,
        ort_runtime_dir: runtime_path.parent().map(Path::to_path_buf),
        decision: files.path(decision)?,
        arch: None,
        weights: Vec::new(),
        device: device_for(files, request)?,
        threads: Some(threads),
    };
    load_runtime(&runtime_path)?;
    let (model, loaded) = load(&config).map_err(|e| e.to_string())?;
    warm_up(model.as_ref()).map_err(|e| format!("the warm-up failed: {e}"))?;
    Ok((
        model,
        FromRunner::Loaded {
            device: loaded.device,
            precision: loaded.precision,
            engine: loaded.engine.to_string(),
            peak_resident_bytes: peak_resident_bytes()?,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_plain_file_names_are_taken() {
        for good in ["model.onnx", "sha256-abc", "tokenizer.json"] {
            assert!(check_name(good).is_ok(), "{good}");
        }
        for bad in ["", ".", "..", "a/b", "../x", "a\\b", "x\0y", "/etc/passwd"] {
            assert!(check_name(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn one_directory_allows_runtime_and_cuda_libraries_from_their_own_bundles() {
        let mut files = Files::new();
        for (name, path) in [
            ("model.onnx", "/bundles/model/model.onnx"),
            ("tokenizer.json", "/bundles/model/tokenizer.json"),
            ("libonnxruntime.so", "/bundles/runtime/libonnxruntime.so"),
            ("libcudart.so", "/bundles/cuda/libcudart.so"),
        ] {
            files.held.insert(
                name.to_owned(),
                HeldFile {
                    path: PathBuf::from(path),
                    _hold: None,
                },
            );
        }
        let cuda = vec!["libcudart.so".to_owned()];
        assert!(
            files
                .check_one_directory("libonnxruntime.so", &cuda)
                .is_ok()
        );
        assert!(files.check_one_directory("libonnxruntime.so", &[]).is_err());
    }

    /// The sealed copies have no path ONNX Runtime can resolve, so the graph and its weights must
    /// reach it as bytes; the runtime's and the tokenizer's files are not weights.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn sealed_copies_give_the_graph_and_its_weights_as_bytes() {
        use std::io::Write;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        let sealed = |bytes: &[u8]| {
            // SAFETY: memfd_create takes a NUL-terminated name and flags; the result is checked.
            let raw =
                unsafe { libc::memfd_create(c"runner-test".as_ptr(), libc::MFD_ALLOW_SEALING) };
            assert!(raw >= 0, "{}", std::io::Error::last_os_error());
            // SAFETY: a descriptor this process just received and owns nowhere else.
            let mut file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(raw) });
            file.write_all(bytes).unwrap();
            let seals =
                libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;
            // SAFETY: seals a descriptor this process holds open.
            assert_eq!(
                unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) },
                0
            );
            OwnedFd::from(file)
        };
        let mut files = Files::new();
        for (name, bytes) in [
            ("libonnxruntime.so", b"runtime".as_slice()),
            ("model.onnx", b"graph"),
            ("model.onnx.data", b"weights"),
            ("tokenizer.json", b"tokenizer"),
            ("decision.json", b"decision"),
        ] {
            files
                .take(
                    name.to_owned(),
                    WireFile::Descriptor { index: 0 },
                    vec![sealed(bytes)],
                )
                .unwrap();
        }
        let GraphSource::Memory(source) = files
            .graph(&LoadRequest {
                runtime: "libonnxruntime.so",
                graph: "model.onnx",
                tokenizer: "tokenizer.json",
                decision: "decision.json",
                threads: 1,
                device: RunnerDevice::Cpu,
                cuda_libraries: &[],
            })
            .unwrap()
        else {
            panic!("the graph was given by path");
        };
        let [(name, weights)] = source.weights.as_slice() else {
            panic!("not one weight file: {:?}", source.weights);
        };
        assert_eq!(name, "model.onnx.data");

        let released = files.path("model.onnx.data").unwrap();
        files.release_model_files("libonnxruntime.so", &[]).unwrap();
        assert_eq!(files.held.keys().collect::<Vec<_>>(), ["libonnxruntime.so"]);
        assert!(released.symlink_metadata().is_err());
        assert_eq!(source.graph.bytes(), b"graph");
        assert_eq!(weights.bytes(), b"weights");
    }

    #[test]
    fn the_peak_memory_is_read() {
        let peak = peak_resident_bytes().unwrap();
        assert!(peak > 1 << 20, "{peak}");
    }

    #[test]
    fn the_windows_peak_covers_both_the_working_set_and_the_commit() {
        assert_eq!(windows_peak(511 << 20, 1_400 << 20), 1_400 << 20);
        assert_eq!(windows_peak(900 << 20, 600 << 20), 900 << 20);
    }

    #[cfg(not(feature = "runtime-from-bundle"))]
    #[test]
    fn a_linked_runner_refuses_a_handed_runtime() {
        let error = load_runtime(Path::new("libonnxruntime.so.1.28.0")).unwrap_err();
        assert!(error.contains("runtime-from-bundle"), "{error}");
    }
}

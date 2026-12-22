//! One typed-decision model's runner process (specs/0047, TSV-5 and TSV-6): started with the
//! private channel as its only input, handed the verified files, asked to load, then asked one
//! decision at a time. The service holds the verified bundle for as long as the runner lives, so
//! the sealed copies or pinned files the runner reads stay as they were hashed.

use crate::errors::ServeError;
use crate::worker::cap::{self, AppliedCap};
use crate::worker::protocol::{Packet, ProtocolError, WireFile};
use crate::worker::transport::{ChannelReader, ChannelWriter, SentDescriptor};
use anet_trust::{Sha256Digest, TypedModelEntry, TypedRuntimeEntry, VerifiedBundle};
use anet_typed_decision::RawDecision;
use anet_typed_protocol::{
    FromRunner, RUNNER_PACKET_LIMITS, RUNNER_PROTOCOL_VERSION, RunnerDevice, ToRunner,
};
use std::path::Path;
use std::process::{Child, Command, Stdio};

/// The most an executable may be for the service to hash it before it runs.
const EXECUTABLE_BYTE_LIMIT: u64 = 1 << 30;

/// What a runner said about a decision it was asked for.
pub(crate) enum RunnerReply {
    /// The scores, and the runner's peak memory after computing them (TRF-6).
    Decided {
        raw: RawDecision,
        peak_resident_bytes: u64,
    },
    /// The request is at fault: the runner's code and message.
    Refused { code: String, message: String },
}

/// The SHA-256 of the runner executable, recorded as the runtime of every typed decision.
pub(crate) fn executable_digest(executable: &Path) -> Result<Sha256Digest, ServeError> {
    let mut file = std::fs::File::open(executable).map_err(|error| ServeError::Io {
        action: "open",
        path: executable.to_path_buf(),
        source: error,
    })?;
    Sha256Digest::of_reader(&mut file, EXECUTABLE_BYTE_LIMIT)
        .map(|(digest, _)| digest)
        .map_err(|error| ServeError::Io {
            action: "read",
            path: executable.to_path_buf(),
            source: error,
        })
}

/// The verified runtime bundle a runner loads, its entry, and the device to load on.
pub(crate) struct RunnerRuntime<'a> {
    pub(crate) bundle: VerifiedBundle,
    pub(crate) entry: &'a TypedRuntimeEntry,
    pub(crate) device: RunnerDevice,
}

pub(crate) struct RunnerProcess {
    child: Child,
    reader: ChannelReader,
    writer: ChannelWriter,
    next_request: u64,
    _cap: AppliedCap,
    /// The model's files, as sealed copies (Linux) or pinned handles (Windows). On Linux they are
    /// let go once the model is loaded: nothing reads them any more, and they hold as much memory
    /// as the files are large (specs/0169, TPM-1).
    bundle: Option<VerifiedBundle>,
    /// Keeps the ONNX Runtime library the runner reads (specs/0048, TRF-4).
    runtime: VerifiedBundle,
}

/// Which of the two bundles a handed file comes from.
#[derive(Clone, Copy)]
enum HandedBundle {
    Model,
    Runtime,
}

fn start_failed(what: &str, error: impl std::fmt::Display) -> ServeError {
    ServeError::WorkerStart(format!("the typed-decision runner {what}: {error}"))
}

fn end(child: &mut Child) {
    if let Err(error) = child.kill() {
        tracing::debug!(%error, "the typed-decision runner was already gone when it was ended");
    }
    if let Err(error) = child.wait() {
        tracing::warn!(%error, "the typed-decision runner could not be reaped");
    }
}

impl RunnerProcess {
    /// Starts the runner, greets it, hands over the runtime library and the model's files, and
    /// loads the model; answers the runner and its peak memory after the load.
    pub(crate) fn start(
        executable: &Path,
        bundle: VerifiedBundle,
        entry: &TypedModelEntry,
        runtime: RunnerRuntime<'_>,
        memory_bytes: u64,
        threads: u32,
    ) -> Result<(Self, u64), ServeError> {
        let RunnerRuntime {
            bundle: runtime,
            entry: runtime_entry,
            device,
        } = runtime;
        let mut command = Command::new(executable);
        command
            .arg("runner")
            .arg("--channel")
            .env_clear()
            .stderr(Stdio::inherit());
        #[cfg(unix)]
        let (reader, writer) = {
            let (reader, writer, runner_end) = crate::worker::transport::service_channel()
                .map_err(|error| start_failed("channel could not be made", error))?;
            command.stdin(Stdio::from(runner_end)).stdout(Stdio::null());
            (reader, writer)
        };
        #[cfg(windows)]
        {
            if let Some(system_root) = std::env::var_os("SystemRoot") {
                command.env("SystemRoot", system_root);
            }
            command.stdin(Stdio::piped()).stdout(Stdio::piped());
        }
        let mut child = command
            .spawn()
            .map_err(|error| start_failed("could not be run", error))?;
        // The command holds the runner's end of the channel; while it lives the service would
        // never see the channel close.
        drop(command);
        #[cfg(windows)]
        let (reader, writer) = match (child.stdout.take(), child.stdin.take()) {
            (Some(output), Some(input)) => {
                crate::worker::transport::service_channel_from_pipes(output, input)
            }
            _ => {
                end(&mut child);
                return Err(start_failed("pipes", "are missing"));
            }
        };
        let applied_cap = match cap::apply(&child, memory_bytes, None, None, "anet-typed-runner") {
            Ok(applied_cap) => applied_cap,
            Err(error) => {
                end(&mut child);
                return Err(error);
            }
        };
        let mut runner = Self {
            child,
            reader,
            writer,
            next_request: 1,
            _cap: applied_cap,
            bundle: Some(bundle),
            runtime,
        };
        match runner.set_up(entry, runtime_entry, threads, device) {
            Ok(peak_resident_bytes) => {
                if cfg!(any(target_os = "linux", target_os = "android")) {
                    runner.bundle = None;
                }
                Ok((runner, peak_resident_bytes))
            }
            Err(error) => {
                end(&mut runner.child);
                Err(error)
            }
        }
    }

    fn set_up(
        &mut self,
        entry: &TypedModelEntry,
        runtime_entry: &TypedRuntimeEntry,
        threads: u32,
        device: RunnerDevice,
    ) -> Result<u64, ServeError> {
        match self.ask(
            &ToRunner::Hello {
                version: RUNNER_PROTOCOL_VERSION,
            },
            &[],
        )? {
            FromRunner::Hello {
                version: RUNNER_PROTOCOL_VERSION,
            } => {}
            other => return Err(unexpected("its greeting", &other)),
        }
        let mut names: Vec<&str> = vec![
            entry.graph.as_str(),
            entry.tokenizer.as_str(),
            entry.decision.as_str(),
        ];
        names.extend(entry.weights.iter().map(String::as_str));
        for name in runtime_entry.runtime_files() {
            self.hand_over(HandedBundle::Runtime, name)?;
        }
        let cuda_libraries = match device {
            RunnerDevice::Cpu => Vec::new(),
            RunnerDevice::Cuda { .. } => runtime_entry
                .cuda
                .as_ref()
                .map(|cuda| cuda.libraries.clone())
                .unwrap_or_default(),
        };
        for name in names {
            self.hand_over(HandedBundle::Model, name)?;
        }
        match self.ask(
            &ToRunner::Load {
                runtime: runtime_entry.library.clone(),
                graph: entry.graph.clone(),
                tokenizer: entry.tokenizer.clone(),
                decision: entry.decision.clone(),
                threads,
                device,
                cuda_libraries,
            },
            &[],
        )? {
            FromRunner::Loaded {
                peak_resident_bytes,
                ..
            } => Ok(peak_resident_bytes),
            FromRunner::Failed { message } => Err(ServeError::WorkerLoad(message)),
            other => Err(unexpected("the load", &other)),
        }
    }

    /// Sends one file in a packet of its own: on Linux with its sealed copy's descriptor, so the
    /// runner reads the bytes that were hashed and names no file of the store.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn hand_over(&mut self, which: HandedBundle, name: &str) -> Result<(), ServeError> {
        use std::os::fd::AsFd;
        let bundle = self.bundle_of(which)?;
        if !bundle.is_sealed_in_memory() {
            return Err(ServeError::WorkerLoad(
                "the bundle's files are not sealed copies, so they cannot be handed to the runner"
                    .to_string(),
            ));
        }
        let file = bundle
            .file_handle(name)
            .ok_or_else(|| missing_file(name))?
            .try_clone()
            .map_err(|error| {
                ServeError::WorkerLoad(format!("the copy of {name} could not be shared: {error}"))
            })?;
        let message = ToRunner::File {
            name: name.to_string(),
            file: WireFile::Descriptor { index: 0 },
        };
        self.send(&message, &[file.as_fd()])
    }

    /// On Windows the runner gets a duplicate of the pinned handle, so the file stays pinned for
    /// it, and the stored path its loader opens.
    #[cfg(windows)]
    fn hand_over(&mut self, which: HandedBundle, name: &str) -> Result<(), ServeError> {
        let bundle = self.bundle_of(which)?;
        let (Some(file), Some(path)) = (bundle.file_handle(name), bundle.file_path(name)) else {
            return Err(missing_file(name));
        };
        let path = path
            .to_str()
            .ok_or_else(|| {
                ServeError::WorkerLoad(format!("the stored path of {name} is not valid Unicode"))
            })?
            .to_string();
        let value = self.duplicate_into_runner(file).map_err(|error| {
            ServeError::WorkerLoad(format!(
                "the handle of {name} could not be given to the runner: {error}"
            ))
        })?;
        let message = ToRunner::File {
            name: name.to_string(),
            file: WireFile::Handle { value, path },
        };
        self.send(&message, &[])
    }

    /// Elsewhere the store gives no guard (specs/0002), so the runner gets the verified path.
    #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
    fn hand_over(&mut self, which: HandedBundle, name: &str) -> Result<(), ServeError> {
        let path = self
            .bundle_of(which)?
            .file_path(name)
            .ok_or_else(|| missing_file(name))?;
        let path = path
            .to_str()
            .ok_or_else(|| {
                ServeError::WorkerLoad(format!(
                    "the stored path {} is not valid Unicode",
                    path.display()
                ))
            })?
            .to_string();
        let message = ToRunner::File {
            name: name.to_string(),
            file: WireFile::Path { path },
        };
        self.send(&message, &[])
    }

    fn bundle_of(&self, which: HandedBundle) -> Result<&VerifiedBundle, ServeError> {
        match which {
            HandedBundle::Model => self.bundle.as_ref().ok_or_else(|| {
                ServeError::WorkerLoad("the model's files were already let go".to_string())
            }),
            HandedBundle::Runtime => Ok(&self.runtime),
        }
    }

    #[cfg(windows)]
    fn duplicate_into_runner(&self, file: &std::fs::File) -> std::io::Result<u64> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut duplicate: HANDLE = std::ptr::null_mut();
        // SAFETY: both handles are valid for the call: the file is held by the verified bundle
        // and the child by this runner, and the duplicate is written to a local.
        if unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                file.as_raw_handle() as HANDLE,
                self.child.as_raw_handle() as HANDLE,
                &mut duplicate,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error());
        }
        Ok(duplicate as usize as u64)
    }

    fn send(
        &mut self,
        message: &ToRunner,
        descriptors: &[SentDescriptor<'_>],
    ) -> Result<(), ServeError> {
        let request = self.next_request;
        self.next_request += 1;
        let packet = Packet::message(request, message, Vec::new()).map_err(channel_failed)?;
        self.writer
            .send(&packet, descriptors)
            .map_err(|error| channel_failed(ProtocolError::Io(error)))
    }

    fn ask(
        &mut self,
        message: &ToRunner,
        descriptors: &[SentDescriptor<'_>],
    ) -> Result<FromRunner, ServeError> {
        self.send(message, descriptors)?;
        let asked = self.next_request - 1;
        let received = self
            .reader
            .receive(&RUNNER_PACKET_LIMITS)
            .map_err(channel_failed)?;
        if !received.descriptors.is_empty() {
            return Err(ServeError::WorkerExited(
                "the typed-decision runner sent descriptors".to_string(),
            ));
        }
        if received.packet.request != asked {
            return Err(ServeError::WorkerExited(format!(
                "the typed-decision runner answered request {} when {asked} was asked",
                received.packet.request
            )));
        }
        received
            .packet
            .parse::<FromRunner>()
            .map_err(channel_failed)
    }

    /// One decision. A failure of the channel or the model leaves the runner unusable, and the
    /// caller drops it.
    pub(crate) fn decide(
        &mut self,
        state: &serde_json::Value,
        questions: &serde_json::Value,
    ) -> Result<RunnerReply, ServeError> {
        match self.ask(
            &ToRunner::Decide {
                state: state.clone(),
                questions: questions.clone(),
            },
            &[],
        )? {
            FromRunner::Decided {
                raw,
                peak_resident_bytes,
            } => Ok(RunnerReply::Decided {
                raw,
                peak_resident_bytes,
            }),
            FromRunner::Refused { code, message } => Ok(RunnerReply::Refused { code, message }),
            FromRunner::Failed { message } => Err(ServeError::WorkerExited(message)),
            other => Err(unexpected("a decision", &other)),
        }
    }
}

impl Drop for RunnerProcess {
    fn drop(&mut self) {
        end(&mut self.child);
    }
}

fn missing_file(name: &str) -> ServeError {
    ServeError::WorkerLoad(format!("the bundle does not hold {name}"))
}

fn channel_failed(error: ProtocolError) -> ServeError {
    ServeError::WorkerExited(format!(
        "the typed-decision runner's channel failed: {error}"
    ))
}

fn unexpected(what: &str, reply: &FromRunner) -> ServeError {
    ServeError::WorkerExited(format!(
        "the typed-decision runner answered {what} with {reply:?}"
    ))
}

/// specs/0111 GDR-6: the runner's device from the site's setting. A GPU site needs a runtime
/// bundle with the CUDA provider; a CPU-only bundle is refused naming it, never used instead.
pub(crate) fn runner_device(
    site_device: anet_trust::ServeDevice,
    runtime_entry: &TypedRuntimeEntry,
) -> Result<RunnerDevice, ServeError> {
    match site_device {
        anet_trust::ServeDevice::Cpu => Ok(RunnerDevice::Cpu),
        anet_trust::ServeDevice::Gpu => {
            if runtime_entry.cuda.is_none() {
                return Err(ServeError::TypedBundle(format!(
                    "the site's device is gpu, and the typed-decision runtime bundle (ONNX Runtime {} for {}) carries no CUDA provider; import the CUDA runtime bundle or set the device to cpu",
                    runtime_entry.version, runtime_entry.platform
                )));
            }
            Ok(RunnerDevice::Cuda { index: 0 })
        }
        anet_trust::ServeDevice::Npu => Err(ServeError::TypedBundle(
            "the site's device is npu, which runs language models compiled for it (specs/0108); typed-decision models run on cpu or gpu".to_string(),
        )),
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;

    fn runtime_entry(cuda: bool) -> TypedRuntimeEntry {
        TypedRuntimeEntry {
            format_version: anet_trust::typed::TYPED_RUNTIME_FORMAT_VERSION,
            platform: "linux-x86_64".to_string(),
            version: "1.28.0".to_string(),
            library: "libonnxruntime.so.1.28.0".to_string(),
            cuda: cuda.then(|| anet_trust::TypedRuntimeCuda {
                providers: vec!["libonnxruntime_providers_cuda.so".to_string()],
                libraries: vec!["libcudart.so.13".to_string()],
            }),
        }
    }

    /// specs/0111 GDR-6: a GPU site loads on CUDA device 0 with a CUDA runtime, is refused with a
    /// CPU-only one, and a CPU site loads on the CPU whatever the runtime carries.
    #[test]
    fn the_device_follows_the_site_and_the_runtime() {
        assert_eq!(
            runner_device(anet_trust::ServeDevice::Gpu, &runtime_entry(true)).unwrap(),
            RunnerDevice::Cuda { index: 0 }
        );
        let refused = runner_device(anet_trust::ServeDevice::Gpu, &runtime_entry(false))
            .unwrap_err()
            .to_string();
        assert!(refused.contains("no CUDA provider"), "{refused}");
        for cuda in [false, true] {
            assert_eq!(
                runner_device(anet_trust::ServeDevice::Cpu, &runtime_entry(cuda)).unwrap(),
                RunnerDevice::Cpu
            );
        }
    }
}

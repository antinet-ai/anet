//! Decision models on NPU cards (specs/0088 NPC-8 to NPC-10): each model compiled for a card runs
//! in a card worker the service starts for it, with the environment cleared, no new privileges
//! and its memory and CPU capped in a control group of its own. The service greets the worker,
//! hands it the verified model as the sealed copy it hashed, and then asks one inference at a
//! time. A worker that fails or breaks the protocol leaves the model unusable until its task is
//! loaded again. Language models on the card answer through `chat` (specs/0094).

#[cfg(any(target_os = "linux", target_os = "android"))]
pub mod chat;
pub mod runtime;

use crate::errors::ServeError;
#[cfg(any(target_os = "linux", target_os = "android"))]
use anet_decide::TensorValue;
use anet_decide::elsewhere::{ElsewhereError, ModelElsewhere, StartElsewhere, StartedElsewhere};
use anet_decide::errors::InferError;
use anet_decide::{ElementKind, NamedTensor, TensorSpec};
use anet_npu_card::protocol::StreamDescription;
#[cfg(any(target_os = "linux", target_os = "android"))]
use anet_npu_card::protocol::{CARD_PACKET_LIMITS, CARD_PROTOCOL_VERSION, FromWorker, ToWorker};
#[cfg(any(target_os = "linux", target_os = "android"))]
use anet_npu_card::streams;
use anet_trust::{Sha256Digest, VerifiedBundle};
use std::path::{Path, PathBuf};

/// The CPU a card worker may use: it moves frames and quantizes them; the card computes.
#[cfg(any(target_os = "linux", target_os = "android"))]
const WORKER_CPU_CORES: f64 = 1.0;

/// The card runtime's setting for its log files, and the value that switches them off.
#[cfg(any(target_os = "linux", target_os = "android"))]
const RUNTIME_LOG_PATH_VARIABLE: &str = "ANET_ACCEL_RT_LOGGER_PATH";
#[cfg(any(target_os = "linux", target_os = "android"))]
const RUNTIME_LOG_FILES_OFF: &str = "NONE";

/// What `anet serve --npu-card-worker <file> --npu-card-cgroup <dir>` names.
#[derive(Debug, Clone)]
pub struct NpuCardConfig {
    pub executable: PathBuf,
    /// The cgroup directory the site delegated to the engine's account; each worker gets a group
    /// of its own under it.
    pub cgroup_directory: PathBuf,
}

/// The configured worker and the SHA-256 of its executable, taken when the service starts and
/// recorded as the runtime of every model on a card (NPC-9).
#[derive(Debug, Clone)]
pub struct CardWorkers {
    config: NpuCardConfig,
    pub(crate) digest: Sha256Digest,
}

impl CardWorkers {
    pub fn new(config: NpuCardConfig) -> Result<Self, ServeError> {
        if !cfg!(any(target_os = "linux", target_os = "android")) {
            return Err(ServeError::WorkerConfig(
                "the NPU card worker runs on Linux only".to_string(),
            ));
        }
        crate::worker::cap::check_configuration(Some(&config.cgroup_directory))?;
        let digest = crate::typed::runner::executable_digest(&config.executable)?;
        Ok(Self { config, digest })
    }
}

impl StartElsewhere for CardWorkers {
    fn start(
        &self,
        bundle: VerifiedBundle,
        entry: &str,
        memory_bytes: u64,
    ) -> Result<StartedElsewhere, ElsewhereError> {
        let (mut worker, started) = CardWorker::start(
            &self.config.executable,
            &self.config.cgroup_directory,
            bundle,
            memory_bytes,
        )?;
        let loaded = worker.load(entry)?;
        let precision = native_types(&loaded.inputs);
        let inputs = tensor_specs(&loaded.inputs)?;
        let outputs = tensor_specs(&loaded.outputs)?;
        worker.inputs = loaded.inputs;
        worker.outputs = loaded.outputs;
        Ok(StartedElsewhere {
            model: Box::new(worker),
            inputs,
            outputs,
            precision,
            target: loaded.card,
            runtime_name: format!("anet-npu-card (runtime line {})", started.line),
            runtime_digest: self.digest,
        })
    }
}

/// What the worker said when it started.
struct Started {
    line: u32,
}

/// What the worker said once the model was on the card.
struct Loaded {
    card: String,
    inputs: Vec<StreamDescription>,
    outputs: Vec<StreamDescription>,
}

#[cfg(any(target_os = "linux", target_os = "android"))]
struct CardWorker {
    child: std::process::Child,
    reader: crate::worker::transport::ChannelReader,
    writer: crate::worker::transport::ChannelWriter,
    next_request: u64,
    _cap: crate::worker::cap::AppliedCap,
    /// The sealed copy the worker maps stays as it was hashed for as long as the worker lives.
    bundle: VerifiedBundle,
    inputs: Vec<StreamDescription>,
    outputs: Vec<StreamDescription>,
    /// Why the worker became unusable, once it has (NPC-10).
    broken: Option<String>,
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
struct CardWorker {
    inputs: Vec<StreamDescription>,
    outputs: Vec<StreamDescription>,
}

fn failed(what: impl std::fmt::Display) -> ElsewhereError {
    ElsewhereError::Failed(format!("the NPU card worker {what}"))
}

#[cfg(any(target_os = "linux", target_os = "android"))]
impl CardWorker {
    fn start(
        executable: &Path,
        cgroup_directory: &Path,
        bundle: VerifiedBundle,
        memory_bytes: u64,
    ) -> Result<(Self, Started), ElsewhereError> {
        use std::process::{Command, Stdio};
        let (reader, writer, worker_end) = crate::worker::transport::service_channel()
            .map_err(|error| failed(format!("channel could not be made: {error}")))?;
        let mut command = Command::new(executable);
        // The card runtime writes a log file in the working directory unless told not to; the
        // worker's runtime logs to standard error only, which the service passes on, and starts in
        // the root directory, which it cannot write (seen 2026-11-23).
        command
            .env_clear()
            .env(RUNTIME_LOG_PATH_VARIABLE, RUNTIME_LOG_FILES_OFF)
            .current_dir("/")
            .stdin(Stdio::from(worker_end))
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        crate::worker::forbid_new_privileges(&mut command);
        let mut child = command.spawn().map_err(|error| {
            failed(format!(
                "{} could not be run: {error}",
                executable.display()
            ))
        })?;
        // The command holds the worker's end of the channel; while it lives the service would
        // never see the channel close.
        drop(command);
        let cap = match crate::worker::cap::apply(
            &child,
            memory_bytes,
            Some(WORKER_CPU_CORES),
            Some(cgroup_directory),
            "anet-npu-card",
        ) {
            Ok(cap) => cap,
            Err(error) => {
                end(&mut child);
                return Err(failed(format!("could not be capped: {error}")));
            }
        };
        let mut worker = Self {
            child,
            reader,
            writer,
            next_request: 1,
            _cap: cap,
            bundle,
            inputs: Vec::new(),
            outputs: Vec::new(),
            broken: None,
        };
        let started = match worker.ask(
            &ToWorker::Hello {
                version: CARD_PROTOCOL_VERSION,
            },
            Vec::new(),
            &[],
        )? {
            (
                FromWorker::Started {
                    version: CARD_PROTOCOL_VERSION,
                    line,
                    ..
                },
                _,
            ) => Started { line },
            (other, _) => return Err(failed(format!("greeted with {}", describe(&other)))),
        };
        Ok((worker, started))
    }

    /// NPC-8: the verified entry as the sealed copy the store hashed, with its size.
    fn load(&mut self, entry: &str) -> Result<Loaded, ElsewhereError> {
        use std::os::fd::AsFd;
        let (size, file) = self.sealed_entry(entry)?;
        let message = ToWorker::Model {
            name: entry.to_string(),
            bytes: size,
            file: anet_worker_channel::framing::WireFile::Descriptor { index: 0 },
        };
        match self.ask(&message, Vec::new(), &[file.as_fd()])? {
            (
                FromWorker::Loaded {
                    card,
                    inputs,
                    outputs,
                    ..
                },
                _,
            ) => Ok(Loaded {
                card,
                inputs,
                outputs,
            }),
            (FromWorker::Refused { code, message }, _) => Err(ElsewhereError::Refused {
                code: code.to_string(),
                message,
            }),
            (FromWorker::Failed { message }, _) => Err(failed(format!("failed: {message}"))),
            (other, _) => Err(failed(format!(
                "answered the model with {}",
                describe(&other)
            ))),
        }
    }

    /// CCR-2: the verified language model as the sealed copy, loaded on the card.
    /// Loads the language model; a vision-language model reports its frame (specs/0096 CVL-2).
    fn load_language(
        &mut self,
        entry: &str,
    ) -> Result<Option<anet_npu_card::protocol::Frame>, ElsewhereError> {
        use std::os::fd::AsFd;
        let (size, file) = self.sealed_entry(entry)?;
        let message = ToWorker::LanguageModel {
            name: entry.to_string(),
            bytes: size,
            file: anet_worker_channel::framing::WireFile::Descriptor { index: 0 },
        };
        match self.ask(&message, Vec::new(), &[file.as_fd()])? {
            (FromWorker::LanguageModelLoaded { frame, .. }, _) => Ok(frame),
            (FromWorker::Refused { code, message }, _) => Err(ElsewhereError::Refused {
                code: code.to_string(),
                message,
            }),
            (FromWorker::Failed { message }, _) => Err(failed(format!("failed: {message}"))),
            (other, _) => Err(failed(format!(
                "answered the language model with {}",
                describe(&other)
            ))),
        }
    }

    fn ask(
        &mut self,
        message: &ToWorker,
        blobs: Vec<Vec<u8>>,
        descriptors: &[crate::worker::transport::SentDescriptor<'_>],
    ) -> Result<(FromWorker, Vec<Vec<u8>>), ElsewhereError> {
        let request = self.send(message, blobs, descriptors)?;
        self.receive(request)
    }

    /// Sends one message and answers its request number.
    fn send(
        &mut self,
        message: &ToWorker,
        blobs: Vec<Vec<u8>>,
        descriptors: &[crate::worker::transport::SentDescriptor<'_>],
    ) -> Result<u64, ElsewhereError> {
        let request = self.next_request;
        self.next_request += 1;
        let packet = crate::worker::protocol::Packet::message(request, message, blobs)
            .map_err(|error| failed(format!("message could not be written: {error}")))?;
        self.writer
            .send(&packet, descriptors)
            .map_err(|error| failed(format!("channel failed: {error}")))?;
        Ok(request)
    }

    /// The next message, which must answer `request`.
    fn receive(&mut self, request: u64) -> Result<(FromWorker, Vec<Vec<u8>>), ElsewhereError> {
        let received = self
            .reader
            .receive(&CARD_PACKET_LIMITS)
            .map_err(|error| failed(format!("channel failed: {error}")))?;
        if !received.descriptors.is_empty() {
            return Err(failed("sent descriptors"));
        }
        if received.packet.request != request {
            return Err(failed(format!(
                "answered request {} when {request} was asked",
                received.packet.request
            )));
        }
        let reply = received
            .packet
            .parse::<FromWorker>()
            .map_err(|error| failed(format!("answered what does not parse: {error}")))?;
        Ok((reply, received.packet.blobs))
    }

    /// NPC-8 and CCR-2: the bundle's entry as the sealed copy the store hashed, with its size.
    fn sealed_entry(&self, entry: &str) -> Result<(u64, std::fs::File), ElsewhereError> {
        if !self.bundle.is_sealed_in_memory() {
            return Err(failed(
                "cannot be handed the model: the bundle's files are not sealed copies",
            ));
        }
        let size = self
            .bundle
            .files()
            .iter()
            .find(|file| file.name == entry)
            .map(|file| file.size)
            .ok_or_else(|| {
                failed(format!(
                    "cannot be handed {entry}: the bundle lists no such file"
                ))
            })?;
        let file = self
            .bundle
            .file_handle(entry)
            .ok_or_else(|| failed(format!("cannot be handed {entry}: no sealed copy is held")))?
            .try_clone()
            .map_err(|error| failed(format!("cannot be handed {entry}: {error}")))?;
        Ok((size, file))
    }

    fn infer_once(&mut self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError> {
        let mut names = Vec::with_capacity(self.inputs.len());
        let mut blobs = Vec::with_capacity(self.inputs.len());
        for stream in &self.inputs {
            let tensor = inputs
                .iter()
                .find(|tensor| tensor.name == stream.name)
                .ok_or_else(|| InferError::MissingInput {
                    name: stream.name.clone(),
                })?;
            let TensorValue::F32(values) = &tensor.value else {
                return Err(InferError::ElementTypeMismatch {
                    name: stream.name.clone(),
                    expected: ElementKind::F32,
                    found: tensor.value.kind(),
                });
            };
            names.push(stream.name.clone());
            blobs.push(streams::encode_f32(values));
        }
        let (reply, parts) = self
            .ask(&ToWorker::Infer { inputs: names }, blobs, &[])
            .map_err(|error| InferError::FailedElsewhere(error.to_string()))?;
        match reply {
            FromWorker::Inferred { outputs } => {
                streams::check(&self.outputs, &outputs, &parts).map_err(|error| {
                    InferError::FailedElsewhere(format!(
                        "the NPU card worker answered outputs that do not match the model: {error}"
                    ))
                })?;
                Ok(self
                    .outputs
                    .iter()
                    .zip(&parts)
                    .map(|(stream, part)| NamedTensor {
                        name: stream.name.clone(),
                        shape: stream.shape.iter().map(|size| *size as usize).collect(),
                        value: TensorValue::F32(streams::decode_f32(part)),
                    })
                    .collect())
            }
            FromWorker::Refused { code, message } => Err(InferError::RefusedElsewhere {
                code: code.to_string(),
                message,
            }),
            FromWorker::Failed { message } => Err(InferError::FailedElsewhere(format!(
                "the NPU card worker failed: {message}"
            ))),
            other => Err(InferError::FailedElsewhere(format!(
                "the NPU card worker answered an inference with {}",
                describe(&other)
            ))),
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
impl CardWorker {
    fn start(
        _executable: &Path,
        _cgroup_directory: &Path,
        _bundle: VerifiedBundle,
        _memory_bytes: u64,
    ) -> Result<(Self, Started), ElsewhereError> {
        Err(failed("runs on Linux only"))
    }

    fn load(&mut self, _entry: &str) -> Result<Loaded, ElsewhereError> {
        Err(failed("runs on Linux only"))
    }
}

impl ModelElsewhere for CardWorker {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn infer(&mut self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError> {
        if let Some(reason) = &self.broken {
            return Err(InferError::FailedElsewhere(format!(
                "the NPU card worker failed earlier, so the task must be loaded again: {reason}"
            )));
        }
        let answer = self.infer_once(inputs);
        // A refusal is the request's fault and leaves the worker usable; anything else does not.
        if let Err(InferError::FailedElsewhere(reason)) = &answer {
            self.broken = Some(reason.clone());
            end(&mut self.child);
        }
        answer
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn infer(&mut self, _inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError> {
        Err(InferError::FailedElsewhere(
            "the NPU card worker runs on Linux only".to_string(),
        ))
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
impl Drop for CardWorker {
    fn drop(&mut self) {
        if self.broken.is_none() {
            let shutdown = crate::worker::protocol::Packet::message(
                self.next_request,
                &ToWorker::Shutdown,
                Vec::new(),
            );
            if let Ok(packet) = shutdown
                && let Err(error) = self.writer.send(&packet, &[])
            {
                tracing::debug!(%error, "the NPU card worker was gone before its shutdown");
            }
        }
        end(&mut self.child);
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn end(child: &mut std::process::Child) {
    if let Err(error) = child.kill() {
        tracing::debug!(%error, "the NPU card worker was already gone when it was ended");
    }
    if let Err(error) = child.wait() {
        tracing::warn!(%error, "the NPU card worker could not be reaped");
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn describe(message: &FromWorker) -> String {
    match message {
        FromWorker::Started { version, .. } => format!("a start of protocol version {version}"),
        FromWorker::Loaded { .. } => "a loaded model".to_string(),
        FromWorker::Refused { code, message } => format!("a refusal ({code}): {message}"),
        FromWorker::Inferred { .. } => "an inference".to_string(),
        FromWorker::LanguageModelLoaded { .. } => "a loaded language model".to_string(),
        FromWorker::Prompted { .. } => "the counts of a prompt".to_string(),
        FromWorker::Piece { .. } => "a piece of an answer".to_string(),
        FromWorker::Generated { .. } => "the end of an answer".to_string(),
        FromWorker::Failed { message } => format!("a failure: {message}"),
    }
}

/// The streams as the decision model's ports: float32 tensors of the stream's shape, whose values
/// must be the elements the worker counted.
fn tensor_specs(streams: &[StreamDescription]) -> Result<Vec<TensorSpec>, ElsewhereError> {
    streams
        .iter()
        .map(|stream| {
            let shape: Vec<usize> = stream
                .shape
                .iter()
                .map(|size| usize::try_from(*size))
                .collect::<Result<_, _>>()
                .map_err(|_| {
                    failed(format!(
                        "described stream {} beyond this process",
                        stream.name
                    ))
                })?;
            let elements: u64 = stream.shape.iter().product();
            if elements != stream.elements {
                return Err(failed(format!(
                    "described stream {} as {:?} with {} values",
                    stream.name, stream.shape, stream.elements
                )));
            }
            Ok(TensorSpec {
                name: stream.name.clone(),
                kind: ElementKind::F32,
                shape,
            })
        })
        .collect()
}

/// The types the card reads its inputs in, such as `UINT8`, for the log (NPC-9).
fn native_types(streams: &[StreamDescription]) -> String {
    let mut types: Vec<&str> = streams
        .iter()
        .map(|stream| stream.native.as_str())
        .collect();
    types.sort_unstable();
    types.dedup();
    types.join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(name: &str, shape: Vec<u64>, elements: u64, native: &str) -> StreamDescription {
        StreamDescription {
            name: name.to_string(),
            shape,
            elements,
            native: native.to_string(),
        }
    }

    #[test]
    fn streams_become_float_ports_of_their_shape() {
        let specs = tensor_specs(&[stream("input_layer1", vec![224, 224, 3], 150_528, "UINT8")])
            .expect("described consistently");
        assert_eq!(specs[0].name, "input_layer1");
        assert_eq!(specs[0].kind, ElementKind::F32);
        assert_eq!(specs[0].shape, vec![224, 224, 3]);
    }

    #[test]
    fn a_stream_whose_count_does_not_match_its_shape_is_a_failure() {
        let error = tensor_specs(&[stream("fc1", vec![1, 1, 1000], 999, "UINT8")])
            .expect_err("inconsistent");
        assert!(error.to_string().contains("fc1"), "{error}");
    }

    #[test]
    fn native_types_are_listed_once_each() {
        let streams = [
            stream("a", vec![1], 1, "UINT8"),
            stream("b", vec![1], 1, "UINT16"),
            stream("c", vec![1], 1, "UINT8"),
        ];
        assert_eq!(native_types(&streams), "UINT16/UINT8");
    }
}

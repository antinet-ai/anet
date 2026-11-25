//! The card worker's process (specs/0088 NPC-8, specs/0094): started with the environment cleared,
//! no new privileges and its memory and CPU capped in a control group of its own, greeted, handed
//! the sealed copy, and asked one request at a time over the worker channel.

use super::{CardWorker, Launch, Loaded, Started};
use anet_decide::TensorValue;
use anet_decide::elsewhere::ElsewhereError;
use anet_decide::errors::InferError;
use anet_decide::{ElementKind, NamedTensor};
use anet_trust::VerifiedBundle;
use anet_worker_protocol::streams;
use anet_worker_protocol::{FromWorker, ToWorker, WORKER_PACKET_LIMITS, WORKER_PROTOCOL_VERSION};

fn failed_as(label: &str, what: impl std::fmt::Display) -> ElsewhereError {
    ElsewhereError::Failed(format!("{label} {what}"))
}

impl CardWorker {
    pub(crate) fn failed(&self, what: impl std::fmt::Display) -> ElsewhereError {
        failed_as(self.label, what)
    }

    pub(crate) fn start(
        launch: Launch<'_>,
        bundle: VerifiedBundle,
        memory_bytes: u64,
    ) -> Result<(Self, Started), ElsewhereError> {
        use std::process::{Command, Stdio};
        let failed = |what: String| failed_as(launch.label, what);
        let executable = launch.executable;
        let (reader, writer, worker_end) = crate::worker::transport::service_channel()
            .map_err(|error| failed(format!("channel could not be made: {error}")))?;
        let mut command = Command::new(executable);
        // The worker starts in the root directory, which it cannot write (seen 2026-11-23).
        command.env_clear();
        for (name, value) in launch.environment {
            command.env(name, value);
        }
        command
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
            launch.cpu_cores,
            Some(launch.cgroup_directory),
            launch.group_name,
        ) {
            Ok(cap) => cap,
            Err(error) => {
                end(&mut child);
                return Err(failed(format!("could not be capped: {error}")));
            }
        };
        let mut worker = Self {
            label: launch.label,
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
                version: WORKER_PROTOCOL_VERSION,
            },
            Vec::new(),
            &[],
        )? {
            (
                FromWorker::Started {
                    version: WORKER_PROTOCOL_VERSION,
                    runtime,
                    ..
                },
                _,
            ) => Started { runtime },
            (other, _) => return Err(failed(format!("greeted with {}", describe(&other)))),
        };
        Ok((worker, started))
    }

    /// NPC-8: the verified entry as the sealed copy the store hashed, with its size.
    pub(super) fn load(&mut self, entry: &str) -> Result<Loaded, ElsewhereError> {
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
                    device,
                    inputs,
                    outputs,
                    ..
                },
                _,
            ) => Ok(Loaded {
                card: device,
                inputs,
                outputs,
            }),
            (FromWorker::Refused { code, message }, _) => Err(ElsewhereError::Refused {
                code: code.to_string(),
                message,
            }),
            (FromWorker::Failed { message }, _) => Err(self.failed(format!("failed: {message}"))),
            (other, _) => Err(self.failed(format!("answered the model with {}", describe(&other)))),
        }
    }

    /// CCR-2: the verified language model as the sealed copy, loaded on the card.
    /// Loads the language model and returns its kind (specs/0096 CVL-2, specs/0097 CST-2).
    pub(super) fn load_language(
        &mut self,
        entry: &str,
    ) -> Result<anet_worker_protocol::LanguageKind, ElsewhereError> {
        use std::os::fd::AsFd;
        let (size, file) = self.sealed_entry(entry)?;
        let message = ToWorker::LanguageModel {
            name: entry.to_string(),
            bytes: size,
            file: anet_worker_channel::framing::WireFile::Descriptor { index: 0 },
        };
        match self.ask(&message, Vec::new(), &[file.as_fd()])? {
            (FromWorker::LanguageModelLoaded { kind, .. }, _) => Ok(kind),
            (FromWorker::Refused { code, message }, _) => Err(ElsewhereError::Refused {
                code: code.to_string(),
                message,
            }),
            (FromWorker::Failed { message }, _) => Err(self.failed(format!("failed: {message}"))),
            (other, _) => Err(self.failed(format!(
                "answered the language model with {}",
                describe(&other)
            ))),
        }
    }

    /// specs/0100 ILM-4: every file of the verified bundle as its sealed copy, for a worker whose
    /// model is several files, loaded on `device`; returns the model's kind.
    pub(crate) fn load_language_files(
        &mut self,
        entry: &str,
        device: &str,
        threads: u32,
        context_tokens: u32,
    ) -> Result<anet_worker_protocol::LanguageKind, ElsewhereError> {
        use std::os::fd::AsFd;
        let names: Vec<String> = self
            .bundle
            .files()
            .iter()
            .map(|file| file.name.clone())
            .collect();
        let mut sealed = Vec::with_capacity(names.len());
        let mut handles = Vec::with_capacity(names.len());
        for (index, name) in names.iter().enumerate() {
            let (bytes, file) = self.sealed_entry(name)?;
            let index = u32::try_from(index)
                .map_err(|_| self.failed("cannot be handed a bundle of so many files"))?;
            sealed.push(anet_worker_protocol::SealedFile {
                name: name.clone(),
                bytes,
                file: anet_worker_channel::framing::WireFile::Descriptor { index },
            });
            handles.push(file);
        }
        let descriptors: Vec<_> = handles.iter().map(|file| file.as_fd()).collect();
        let message = ToWorker::LanguageModelFiles {
            entry: entry.to_string(),
            device: device.to_string(),
            threads,
            context_tokens,
            files: sealed,
        };
        match self.ask(&message, Vec::new(), &descriptors)? {
            (FromWorker::LanguageModelLoaded { kind, .. }, _) => Ok(kind),
            (FromWorker::Refused { code, message }, _) => Err(ElsewhereError::Refused {
                code: code.to_string(),
                message,
            }),
            (FromWorker::Failed { message }, _) => Err(self.failed(format!("failed: {message}"))),
            (other, _) => Err(self.failed(format!(
                "answered the language model with {}",
                describe(&other)
            ))),
        }
    }

    pub(super) fn ask(
        &mut self,
        message: &ToWorker,
        blobs: Vec<Vec<u8>>,
        descriptors: &[crate::worker::transport::SentDescriptor<'_>],
    ) -> Result<(FromWorker, Vec<Vec<u8>>), ElsewhereError> {
        let request = self.send(message, blobs, descriptors)?;
        self.receive(request)
    }

    /// Sends one message and answers its request number.
    pub(super) fn send(
        &mut self,
        message: &ToWorker,
        blobs: Vec<Vec<u8>>,
        descriptors: &[crate::worker::transport::SentDescriptor<'_>],
    ) -> Result<u64, ElsewhereError> {
        let request = self.next_request;
        self.next_request += 1;
        let packet = crate::worker::protocol::Packet::message(request, message, blobs)
            .map_err(|error| self.failed(format!("message could not be written: {error}")))?;
        self.writer
            .send(&packet, descriptors)
            .map_err(|error| self.failed(format!("channel failed: {error}")))?;
        Ok(request)
    }

    /// The next message, which must answer `request`.
    pub(super) fn receive(
        &mut self,
        request: u64,
    ) -> Result<(FromWorker, Vec<Vec<u8>>), ElsewhereError> {
        let received = self
            .reader
            .receive(&WORKER_PACKET_LIMITS)
            .map_err(|error| self.failed(format!("channel failed: {error}")))?;
        if !received.descriptors.is_empty() {
            return Err(self.failed("sent descriptors"));
        }
        if received.packet.request != request {
            return Err(self.failed(format!(
                "answered request {} when {request} was asked",
                received.packet.request
            )));
        }
        let reply = received
            .packet
            .parse::<FromWorker>()
            .map_err(|error| self.failed(format!("answered what does not parse: {error}")))?;
        Ok((reply, received.packet.blobs))
    }

    /// NPC-8 and CCR-2: the bundle's entry as the sealed copy the store hashed, with its size.
    pub(super) fn sealed_entry(&self, entry: &str) -> Result<(u64, std::fs::File), ElsewhereError> {
        if !self.bundle.is_sealed_in_memory() {
            return Err(
                self.failed("cannot be handed the model: the bundle's files are not sealed copies")
            );
        }
        let size = self
            .bundle
            .files()
            .iter()
            .find(|file| file.name == entry)
            .map(|file| file.size)
            .ok_or_else(|| {
                self.failed(format!(
                    "cannot be handed {entry}: the bundle lists no such file"
                ))
            })?;
        let file = self
            .bundle
            .file_handle(entry)
            .ok_or_else(|| {
                self.failed(format!("cannot be handed {entry}: no sealed copy is held"))
            })?
            .try_clone()
            .map_err(|error| self.failed(format!("cannot be handed {entry}: {error}")))?;
        Ok((size, file))
    }

    pub(super) fn infer_once(
        &mut self,
        inputs: &[NamedTensor],
    ) -> Result<Vec<NamedTensor>, InferError> {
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
                        "{} answered outputs that do not match the model: {error}",
                        self.label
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
                "{} failed: {message}",
                self.label
            ))),
            other => Err(InferError::FailedElsewhere(format!(
                "{} answered an inference with {}",
                self.label,
                describe(&other)
            ))),
        }
    }
}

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
                tracing::debug!(%error, worker = self.label, "the worker was gone before its shutdown");
            }
        }
        end(&mut self.child);
    }
}

pub(super) fn end(child: &mut std::process::Child) {
    if let Err(error) = child.kill() {
        tracing::debug!(%error, "the worker was already gone when it was ended");
    }
    if let Err(error) = child.wait() {
        tracing::warn!(%error, "the worker could not be reaped");
    }
}

pub(super) fn describe(message: &FromWorker) -> String {
    match message {
        FromWorker::Started { version, .. } => format!("a start of protocol version {version}"),
        FromWorker::Loaded { .. } => "a loaded model".to_string(),
        FromWorker::Refused { code, message } => format!("a refusal ({code}): {message}"),
        FromWorker::Inferred { .. } => "an inference".to_string(),
        FromWorker::LanguageModelLoaded { .. } => "a loaded language model".to_string(),
        FromWorker::Prompted { .. } => "the counts of a prompt".to_string(),
        FromWorker::Counted { .. } => "a prompt's count".to_string(),
        FromWorker::Transcribed { .. } => "a transcription".to_string(),
        FromWorker::Piece { .. } => "a piece of an answer".to_string(),
        FromWorker::Generated { .. } => "the end of an answer".to_string(),
        FromWorker::Failed { message } => format!("a failure: {message}"),
    }
}

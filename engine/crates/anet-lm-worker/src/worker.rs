//! The language-model worker's protocol loop (specs/0100 ILM-4 to ILM-7, specs/0107 NAB-5,
//! specs/0108 INP-1): started by `anet serve` with the private channel as its standard input, it
//! lists the runtime's devices, takes one language model as sealed in-memory files, opens it on the
//! device asked for, and answers one chat request or count at a time, with the answer's pieces as
//! they come. The runtime is a `LanguageBackend`.

use crate::backend::{
    AnswerEnd, AnswerEvents, AnswerRequest, LanguageBackend, ModelFiles, Prompt, Refusal,
    RuntimeError, refusal,
};
use anet_worker_channel::framing::{Packet, ProtocolError, WireFile};
use anet_worker_channel::sealed::{SealedMapping, map_sealed};
use anet_worker_channel::transport::{ChannelReader, ChannelWriter, ReceivedDescriptor};
use anet_worker_protocol::{
    FromWorker, GenerationEnd, GenerationSettings, RefusalCode, SealedFile, ToWorker,
    WORKER_PACKET_LIMITS, WORKER_PROTOCOL_VERSION,
};
use std::collections::BTreeMap;

#[derive(Debug, thiserror::Error)]
pub enum WorkerError {
    #[error("the channel to the service could not be opened: {0}")]
    Channel(#[source] std::io::Error),
    #[error("the channel to the service failed: {0}")]
    Protocol(#[from] ProtocolError),
    #[error(
        "the service's first message was not a greeting of protocol version {WORKER_PROTOCOL_VERSION}"
    )]
    Greeting,
}

fn refused(refusal: Refusal) -> FromWorker {
    FromWorker::Refused {
        code: refusal.code,
        message: refusal.message,
    }
}

struct Worker<B> {
    reader: ChannelReader,
    writer: ChannelWriter,
    devices: Vec<String>,
    scan_failure: Option<String>,
    model: Option<B>,
}

/// Serves the service until it says to stop or closes the channel.
pub fn run<B: LanguageBackend>() -> Result<(), WorkerError> {
    let (mut reader, writer) =
        anet_worker_channel::transport::inherited_channel().map_err(WorkerError::Channel)?;
    let greeting = reader.receive(&WORKER_PACKET_LIMITS)?;
    match greeting.packet.parse::<ToWorker>()? {
        ToWorker::Hello {
            version: WORKER_PROTOCOL_VERSION,
        } => {}
        _ => return Err(WorkerError::Greeting),
    }
    let (devices, scan_failure) = match B::devices() {
        Ok(devices) => (devices, None),
        Err(RuntimeError::Refused(message) | RuntimeError::Failed(message)) => {
            (Vec::new(), Some(message))
        }
    };
    let mut worker = Worker::<B> {
        reader,
        writer,
        devices,
        scan_failure,
        model: None,
    };
    let started = FromWorker::Started {
        version: WORKER_PROTOCOL_VERSION,
        runtime: B::RUNTIME.to_string(),
        devices: worker.devices.clone(),
        scan_failure: worker.scan_failure.clone(),
    };
    worker.reply(greeting.packet.request, &started)?;
    loop {
        let received = match worker.reader.receive(&WORKER_PACKET_LIMITS) {
            Ok(received) => received,
            Err(ProtocolError::Closed) => return Ok(()),
            Err(error) => return Err(error.into()),
        };
        let request = received.packet.request;
        let message = received.packet.parse::<ToWorker>()?;
        let answer = match message {
            ToWorker::Shutdown => return Ok(()),
            ToWorker::LanguageModelFiles {
                entry,
                device,
                threads,
                context_tokens,
                files,
            } => {
                let loaded = worker.load(
                    &entry,
                    &device,
                    threads,
                    context_tokens,
                    &files,
                    received.descriptors,
                );
                loaded.unwrap_or_else(refused)
            }
            ToWorker::Generate {
                messages,
                template_settings,
                tools,
                settings,
                json_schema,
                ..
            } => {
                if received.packet.blobs.is_empty() {
                    worker.generate(
                        request,
                        &messages,
                        &template_settings,
                        &tools,
                        &settings,
                        json_schema.as_deref(),
                    )?
                } else {
                    refused(refusal(
                        RefusalCode::InvalidInput,
                        format!("{} reads no images: the model has no vision part", B::LABEL),
                    ))
                }
            }
            ToWorker::Count {
                messages,
                template_settings,
                tools,
            } => worker
                .count(&messages, &template_settings, &tools)
                .unwrap_or_else(refused),
            ToWorker::Hello { .. } => refused(refusal(
                RefusalCode::OutOfOrder,
                "the worker was greeted twice",
            )),
            ToWorker::Model { .. }
            | ToWorker::Infer { .. }
            | ToWorker::LanguageModel { .. }
            | ToWorker::Transcribe { .. } => refused(refusal(
                RefusalCode::UnsupportedModel,
                format!("{} runs language models handed as their files", B::LABEL),
            )),
        };
        worker.after_answer(&answer);
        worker.reply(request, &answer)?;
    }
}

impl<B: LanguageBackend> Worker<B> {
    /// specs/0144 LCF-27: after a runtime failure the model may be unusable, so the worker holds
    /// none and the service loads it again or stops the worker.
    fn after_answer(&mut self, answer: &FromWorker) {
        if matches!(answer, FromWorker::Failed { .. }) {
            self.model = None;
        }
    }

    fn reply(&mut self, request: u64, message: &FromWorker) -> Result<(), WorkerError> {
        let packet = Packet::message(request, message, Vec::new())?;
        self.writer
            .send(&packet, &[])
            .map_err(|error| WorkerError::Protocol(ProtocolError::Io(error)))
    }

    /// Every file a sealed copy of the size named, the model opened from them on a device the
    /// runtime lists.
    fn load(
        &mut self,
        entry: &str,
        device: &str,
        threads: u32,
        context_tokens: u32,
        files: &[SealedFile],
        descriptors: Vec<ReceivedDescriptor>,
    ) -> Result<FromWorker, Refusal> {
        if self.model.is_some() {
            return Err(refusal(
                RefusalCode::OutOfOrder,
                "the worker already holds a model",
            ));
        }
        if !self.devices.iter().any(|listed| listed == device) {
            let listed = match &self.scan_failure {
                Some(failure) => format!("the devices could not be listed: {failure}"),
                None => format!("the runtime lists {}", self.devices.join(", ")),
            };
            return Err(refusal(
                RefusalCode::NoDevice,
                format!("no device {device} is present; {listed}"),
            ));
        }
        let mappings = map_all(files, descriptors)?;
        let opened = B::open(ModelFiles {
            entry,
            device,
            threads,
            context_tokens,
            names: files.iter().map(|file| file.name.clone()).collect(),
            mappings,
        })?;
        self.model = Some(opened.model);
        Ok(FromWorker::LanguageModelLoaded {
            device: device.to_string(),
            resources: opened.resources,
            kind: opened.kind,
        })
    }

    /// The prompt's count, then each piece as it comes; the returned message ends it.
    fn generate(
        &mut self,
        request: u64,
        messages: &[String],
        template_settings: &BTreeMap<String, bool>,
        tools: &[String],
        settings: &GenerationSettings,
        json_schema: Option<&str>,
    ) -> Result<FromWorker, WorkerError> {
        if let Err(reason) = settings.check() {
            return Ok(refused(refusal(RefusalCode::InvalidInput, reason)));
        }
        let Some(model) = self.model.as_mut() else {
            return Ok(refused(refusal(
                RefusalCode::OutOfOrder,
                "an answer was asked before a language model",
            )));
        };
        let (messages_json, tools_json) = match (json_array(messages), json_array(tools)) {
            (Ok(messages), Ok(tools)) => (messages, tools),
            (Err(reason), _) | (_, Err(reason)) => {
                return Ok(refused(refusal(RefusalCode::InvalidInput, reason)));
            }
        };
        let answer_request = AnswerRequest {
            prompt: Prompt {
                messages_json: &messages_json,
                tools_json: &tools_json,
                template_settings,
                has_tools: !tools.is_empty(),
            },
            settings,
            json_schema,
        };
        let sender = std::cell::RefCell::new(AnswerSender {
            writer: &mut self.writer,
            request,
            failure: None,
        });
        let mut on_prompted = |prompt_tokens: u32| {
            sender.borrow_mut().send(&FromWorker::Prompted {
                prompt_tokens,
                cached_tokens: 0,
            });
        };
        let mut on_piece = |text: &str| {
            sender.borrow_mut().send(&FromWorker::Piece {
                text: text.to_string(),
            })
        };
        let answer = model.generate(
            &answer_request,
            AnswerEvents {
                on_prompted: &mut on_prompted,
                on_piece: &mut on_piece,
            },
        );
        if let Some(error) = sender.into_inner().failure {
            return Err(WorkerError::Protocol(ProtocolError::Io(error)));
        }
        Ok(match answer {
            Ok((pieces, end)) => FromWorker::Generated {
                end: match end {
                    AnswerEnd::Finished => GenerationEnd::Finished,
                    AnswerEnd::MaxTokens => GenerationEnd::MaxTokens,
                    AnswerEnd::Aborted => GenerationEnd::Aborted,
                },
                pieces,
                tool_calls: Vec::new(),
            },
            Err(RuntimeError::Refused(message)) => {
                refused(refusal(RefusalCode::InvalidInput, message))
            }
            Err(RuntimeError::Failed(message)) => FromWorker::Failed { message },
        })
    }

    /// specs/0108 INP-4: the prompt's token count as the chat template renders it.
    fn count(
        &mut self,
        messages: &[String],
        template_settings: &BTreeMap<String, bool>,
        tools: &[String],
    ) -> Result<FromWorker, Refusal> {
        let Some(model) = self.model.as_mut() else {
            return Err(refusal(
                RefusalCode::OutOfOrder,
                "a count was asked before a language model",
            ));
        };
        let messages_json =
            json_array(messages).map_err(|reason| refusal(RefusalCode::InvalidInput, reason))?;
        let tools_json =
            json_array(tools).map_err(|reason| refusal(RefusalCode::InvalidInput, reason))?;
        let prompt = Prompt {
            messages_json: &messages_json,
            tools_json: &tools_json,
            template_settings,
            has_tools: !tools.is_empty(),
        };
        match model.count(&prompt) {
            Ok(prompt_tokens) => Ok(FromWorker::Counted { prompt_tokens }),
            Err(RuntimeError::Refused(message)) => Err(refusal(RefusalCode::InvalidInput, message)),
            Err(RuntimeError::Failed(message)) => Ok(FromWorker::Failed { message }),
        }
    }
}

/// Sends an answer's messages as the runtime produces them; once the channel fails, the answer is
/// stopped and the failure ends the worker.
struct AnswerSender<'a> {
    writer: &'a mut ChannelWriter,
    request: u64,
    failure: Option<std::io::Error>,
}

impl AnswerSender<'_> {
    /// Whether the message went out, so the answer goes on.
    fn send(&mut self, message: &FromWorker) -> bool {
        if self.failure.is_some() {
            return false;
        }
        let sent = Packet::message(self.request, message, Vec::new())
            .map_err(|error| std::io::Error::other(error.to_string()))
            .and_then(|packet| self.writer.send(&packet, &[]));
        match sent {
            Ok(()) => true,
            Err(error) => {
                self.failure = Some(error);
                false
            }
        }
    }
}

/// Each handed file mapped from its descriptor, in the order of `files`.
fn map_all(
    files: &[SealedFile],
    descriptors: Vec<ReceivedDescriptor>,
) -> Result<Vec<SealedMapping>, Refusal> {
    if descriptors.len() != files.len() {
        return Err(refusal(
            RefusalCode::NotSealed,
            format!(
                "{} files were named and {} descriptors handed",
                files.len(),
                descriptors.len()
            ),
        ));
    }
    let mut slots: Vec<Option<ReceivedDescriptor>> = descriptors.into_iter().map(Some).collect();
    let mut mappings = Vec::with_capacity(files.len());
    for file in files {
        let WireFile::Descriptor { index } = file.file else {
            return Err(refusal(
                RefusalCode::NotSealed,
                format!("{} was not handed as a descriptor", file.name),
            ));
        };
        let descriptor = usize::try_from(index)
            .ok()
            .and_then(|index| slots.get_mut(index))
            .and_then(Option::take)
            .ok_or_else(|| {
                refusal(
                    RefusalCode::NotSealed,
                    format!(
                        "{} names descriptor {index}, which was not handed or was named twice",
                        file.name
                    ),
                )
            })?;
        mappings.push(
            map_sealed(descriptor, file.bytes).map_err(|error| {
                refusal(RefusalCode::NotSealed, format!("{} {error}", file.name))
            })?,
        );
    }
    Ok(mappings)
}

/// The service sends each chat message and tool definition as a JSON object; the chat template
/// takes them as one array.
fn json_array(objects: &[String]) -> Result<String, String> {
    let parsed = objects
        .iter()
        .map(|object| {
            serde_json::from_str::<serde_json::Value>(object)
                .ok()
                .filter(serde_json::Value::is_object)
                .ok_or_else(|| "a chat message or tool is not a JSON object".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    serde_json::to_string(&parsed).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Opened;

    const DEVICE: &str = "CPU";

    /// A runtime whose every answer fails.
    struct FailingRuntime;

    impl LanguageBackend for FailingRuntime {
        const RUNTIME: &'static str = "the failing test runtime";
        const LABEL: &'static str = "the test language worker";

        fn devices() -> Result<Vec<String>, RuntimeError> {
            Ok(vec![DEVICE.to_string()])
        }

        fn open(_files: ModelFiles<'_>) -> Result<Opened<Self>, Refusal> {
            Err(refusal(
                RefusalCode::UnsupportedModel,
                "the test runtime opens nothing",
            ))
        }

        fn generate(
            &mut self,
            _request: &AnswerRequest<'_>,
            _events: AnswerEvents<'_>,
        ) -> Result<(u32, AnswerEnd), RuntimeError> {
            Err(RuntimeError::Failed("the test runtime failed".to_string()))
        }

        fn count(&mut self, _prompt: &Prompt<'_>) -> Result<u32, RuntimeError> {
            Err(RuntimeError::Failed("the test runtime failed".to_string()))
        }
    }

    fn ask(worker: &mut Worker<FailingRuntime>) -> FromWorker {
        let settings = GenerationSettings {
            max_tokens: 4,
            temperature: 0.0,
            top_p: None,
            top_k: None,
            seed: None,
        };
        let answer = worker
            .generate(
                1,
                &[r#"{"role":"user","content":"Hi"}"#.to_string()],
                &BTreeMap::new(),
                &[],
                &settings,
                None,
            )
            .unwrap();
        worker.after_answer(&answer);
        answer
    }

    /// specs/0144 LCF-27: a runtime failure leaves the worker holding no model, so the next
    /// request is refused instead of run on a model that may be broken.
    #[test]
    fn a_failed_answer_drops_the_model() {
        let (reader, writer, _worker_end) =
            anet_worker_channel::transport::service_channel().unwrap();
        let mut worker = Worker {
            reader,
            writer,
            devices: vec![DEVICE.to_string()],
            scan_failure: None,
            model: Some(FailingRuntime),
        };
        assert!(matches!(ask(&mut worker), FromWorker::Failed { .. }));
        assert!(worker.model.is_none());
        assert!(matches!(
            ask(&mut worker),
            FromWorker::Refused {
                code: RefusalCode::OutOfOrder,
                ..
            }
        ));
    }
}

//! The Intel language-model worker (specs/0100 ILM-4 to ILM-7): started by `anet serve` with the
//! private channel as its standard input, it lists the runtime's devices, takes one language model
//! as sealed in-memory files, builds it on the device asked for, and answers one chat request at a
//! time with its pieces as they come.

use crate::bridge::{self, AnswerEnd, BridgeError, LanguageModel, ModelBytes, Settings};
use crate::files;
use anet_worker_channel::framing::{Packet, ProtocolError, WireFile};
use anet_worker_channel::sealed::{SealedMapping, map_sealed};
use anet_worker_channel::transport::{ChannelReader, ChannelWriter, ReceivedDescriptor};
use anet_worker_protocol::{
    FromWorker, GenerationEnd, GenerationSettings, LanguageKind, RefusalCode, SealedFile, ToWorker,
    WORKER_PACKET_LIMITS, WORKER_PROTOCOL_VERSION,
};
use std::collections::BTreeMap;

const RUNTIME: &str = "anet_lm 2026.4.1";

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

struct Refusal {
    code: RefusalCode,
    message: String,
}

fn refusal(code: RefusalCode, message: impl Into<String>) -> Refusal {
    Refusal {
        code,
        message: message.into(),
    }
}

fn refused(refusal: Refusal) -> FromWorker {
    FromWorker::Refused {
        code: refusal.code,
        message: refusal.message,
    }
}

/// The model and the sealed copies its weights are read from, which live as long as it does.
struct Loaded {
    model: LanguageModel,
    stop_tokens: Vec<i64>,
    _mappings: Vec<SealedMapping>,
}

struct Worker {
    reader: ChannelReader,
    writer: ChannelWriter,
    devices: Vec<String>,
    scan_failure: Option<String>,
    loaded: Option<Loaded>,
}

/// Serves the service until it says to stop or closes the channel.
pub fn run() -> Result<(), WorkerError> {
    let (mut reader, writer) =
        anet_worker_channel::transport::inherited_channel().map_err(WorkerError::Channel)?;
    let greeting = reader.receive(&WORKER_PACKET_LIMITS)?;
    match greeting.packet.parse::<ToWorker>()? {
        ToWorker::Hello {
            version: WORKER_PROTOCOL_VERSION,
        } => {}
        _ => return Err(WorkerError::Greeting),
    }
    let (devices, scan_failure) = match bridge::devices() {
        Ok(devices) => (devices, None),
        Err(BridgeError::Refused(message) | BridgeError::Failed(message)) => {
            (Vec::new(), Some(message))
        }
    };
    let mut worker = Worker {
        reader,
        writer,
        devices,
        scan_failure,
        loaded: None,
    };
    let started = FromWorker::Started {
        version: WORKER_PROTOCOL_VERSION,
        runtime: RUNTIME.to_string(),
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
                files,
            } => match worker.load(&entry, &device, threads, &files, received.descriptors) {
                Ok(loaded) => loaded,
                Err(refusal) => refused(refusal),
            },
            ToWorker::Generate {
                messages,
                template_settings,
                tools,
                settings,
                ..
            } => {
                if !received.packet.blobs.is_empty() {
                    refused(refusal(
                        RefusalCode::InvalidInput,
                        "the Intel language worker reads no images",
                    ))
                } else {
                    worker.generate(request, &messages, &template_settings, &tools, &settings)?
                }
            }
            ToWorker::Hello { .. } => refused(refusal(
                RefusalCode::OutOfOrder,
                "the worker was greeted twice",
            )),
            ToWorker::Model { .. }
            | ToWorker::Infer { .. }
            | ToWorker::LanguageModel { .. }
            | ToWorker::Transcribe { .. } => refused(refusal(
                RefusalCode::UnsupportedModel,
                "the Intel language worker runs language models in OpenVINO IR handed as their files",
            )),
        };
        worker.reply(request, &answer)?;
    }
}

impl Worker {
    fn reply(&mut self, request: u64, message: &FromWorker) -> Result<(), WorkerError> {
        let packet = Packet::message(request, message, Vec::new())?;
        self.writer
            .send(&packet, &[])
            .map_err(|error| WorkerError::Protocol(ProtocolError::Io(error)))
    }

    /// ILM-5: every file a sealed copy of the size named, the model built from their memory.
    fn load(
        &mut self,
        entry: &str,
        device: &str,
        threads: u32,
        files: &[SealedFile],
        descriptors: Vec<ReceivedDescriptor>,
    ) -> Result<FromWorker, Refusal> {
        if self.loaded.is_some() {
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
        let names: Vec<String> = files.iter().map(|file| file.name.clone()).collect();
        let selected = files::select(entry, &names)
            .map_err(|reason| refusal(RefusalCode::UnsupportedModel, reason))?;
        let mappings = map_all(files, descriptors)?;
        let stop_tokens = match selected.generation_configuration {
            Some(position) => files::stop_tokens(mappings[position].bytes())
                .map_err(|reason| refusal(RefusalCode::UnsupportedModel, reason))?,
            None => Vec::new(),
        };
        let bytes = ModelBytes {
            model_xml: mappings[selected.model].bytes(),
            weights: mappings[selected.weights].bytes(),
            tokenizer_xml: mappings[selected.tokenizer_model].bytes(),
            tokenizer_weights: mappings[selected.tokenizer_weights].bytes(),
            detokenizer_xml: mappings[selected.detokenizer_model].bytes(),
            detokenizer_weights: mappings[selected.detokenizer_weights].bytes(),
        };
        let model = LanguageModel::open(&bytes, device, threads).map_err(|error| match error {
            BridgeError::Refused(message) => refusal(RefusalCode::UnsupportedModel, message),
            BridgeError::Failed(message) => refusal(RefusalCode::NotACompiledModel, message),
        })?;
        self.loaded = Some(Loaded {
            model,
            stop_tokens,
            _mappings: mappings,
        });
        Ok(FromWorker::LanguageModelLoaded {
            device: device.to_string(),
            resources: vec![
                files::TOKENIZER_MODEL.to_string(),
                files::DETOKENIZER_MODEL.to_string(),
            ],
            kind: LanguageKind::Text,
        })
    }

    /// ILM-6: the prompt's count, then each piece as it comes; the returned message ends it. Every
    /// answer starts from an empty context, so nothing of one caller's conversation reaches another.
    fn generate(
        &mut self,
        request: u64,
        messages: &[String],
        template_settings: &BTreeMap<String, bool>,
        tools: &[String],
        settings: &GenerationSettings,
    ) -> Result<FromWorker, WorkerError> {
        if !tools.is_empty() {
            return Ok(refused(refusal(
                RefusalCode::InvalidInput,
                "the Intel language worker takes no tools",
            )));
        }
        if let Err(reason) = settings.check() {
            return Ok(refused(refusal(RefusalCode::InvalidInput, reason)));
        }
        let Some(loaded) = self.loaded.as_mut() else {
            return Ok(refused(refusal(
                RefusalCode::OutOfOrder,
                "an answer was asked before a language model",
            )));
        };
        let messages_json = match messages_array(messages) {
            Ok(json) => json,
            Err(reason) => return Ok(refused(refusal(RefusalCode::InvalidInput, reason))),
        };
        let extra_context = serde_json::to_string(template_settings)
            .map_err(|error| ProtocolError::Io(std::io::Error::other(error)))?;
        let runtime_settings = Settings {
            max_tokens: settings.max_tokens,
            temperature: settings.temperature,
            top_p: settings.top_p.unwrap_or(-1.0),
            top_k: settings.top_k.unwrap_or(0),
            has_seed: i32::from(settings.seed.is_some()),
            seed: settings.seed.unwrap_or(0),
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
        let answer = loaded.model.generate(
            &messages_json,
            &extra_context,
            &runtime_settings,
            &loaded.stop_tokens,
            &mut on_prompted,
            &mut on_piece,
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
            Err(BridgeError::Refused(message)) => {
                refused(refusal(RefusalCode::InvalidInput, message))
            }
            Err(BridgeError::Failed(message)) => FromWorker::Failed { message },
        })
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

/// The service sends each chat message as a JSON object; the template takes them as one array.
fn messages_array(messages: &[String]) -> Result<String, String> {
    let parsed = messages
        .iter()
        .map(|message| {
            serde_json::from_str::<serde_json::Value>(message)
                .ok()
                .filter(serde_json::Value::is_object)
                .ok_or_else(|| "a chat message is not a JSON object".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    serde_json::to_string(&parsed).map_err(|error| error.to_string())
}

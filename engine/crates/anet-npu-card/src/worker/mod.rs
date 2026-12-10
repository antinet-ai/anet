//! The card worker (specs/0088 NPC-2 to NPC-5): started by `anet serve` with the private channel as
//! its standard input, it lists the cards, takes one compiled model as a sealed in-memory file,
//! configures it on the card and answers one inference at a time.

use crate::bridge::{self, BridgeError, CardModel};
use anet_worker_channel::framing::{Packet, ProtocolError, WireFile};
use anet_worker_channel::transport::{ChannelReader, ChannelWriter, ReceivedDescriptor};
use anet_worker_protocol::streams;
use anet_worker_protocol::{
    FromWorker, RefusalCode, StreamDescription, ToWorker, WORKER_PACKET_LIMITS,
    WORKER_PROTOCOL_VERSION,
};

mod language;

#[cfg(card_language_models)]
pub(crate) use language::Generation;

/// The runtime line this worker is built against, from the build script.
const LINE: &str = env!("ANET_NPU_CARD_LINE");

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

/// A refusal sent back to the service, which leaves the worker usable.
pub(crate) struct Refusal {
    code: RefusalCode,
    message: String,
}

pub(crate) fn refusal(code: RefusalCode, message: impl Into<String>) -> Refusal {
    Refusal {
        code,
        message: message.into(),
    }
}

pub(crate) use anet_worker_channel::sealed::SealedMapping as Mapping;

/// NPC-3: the descriptor must be a sealed in-memory file of exactly the size the service named.
fn map_sealed(file: ReceivedDescriptor, expected_bytes: u64) -> Result<Mapping, Refusal> {
    anet_worker_channel::sealed::map_sealed(file, expected_bytes)
        .map_err(|error| refusal(RefusalCode::NotSealed, format!("the model's file {error}")))
}

struct LoadedModel {
    card: CardModel,
    inputs: Vec<StreamDescription>,
    outputs: Vec<StreamDescription>,
    _mapping: Mapping,
}

struct Worker {
    reader: ChannelReader,
    writer: ChannelWriter,
    cards: Vec<String>,
    scan_failure: Option<String>,
    model: Option<LoadedModel>,
    /// A worker holds a decision model or a language model, never both (specs/0092 CLM-3).
    #[cfg(card_language_models)]
    language: Option<crate::language::LanguageOnCard>,
}

impl Worker {
    fn holds_a_model(&self) -> bool {
        #[cfg(card_language_models)]
        let holds_language = self.language.is_some();
        #[cfg(not(card_language_models))]
        let holds_language = false;
        self.model.is_some() || holds_language
    }

    fn drop_models(&mut self) {
        self.model = None;
        #[cfg(card_language_models)]
        {
            self.language = None;
        }
    }

    /// Why no card can take a model: the scan's failure, or that none was found.
    fn no_card_reason(&self) -> String {
        match &self.scan_failure {
            Some(failure) => failure.clone(),
            None => "no card is present".to_string(),
        }
    }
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
    let (cards, scan_failure) = match bridge::scan() {
        Ok(cards) => (cards, None),
        Err(BridgeError::Refused { message, .. } | BridgeError::Failed(message)) => {
            (Vec::new(), Some(message))
        }
    };
    let mut worker = Worker {
        reader,
        writer,
        cards,
        scan_failure,
        model: None,
        #[cfg(card_language_models)]
        language: None,
    };
    let started = FromWorker::Started {
        version: WORKER_PROTOCOL_VERSION,
        runtime: format!("runtime line {LINE}"),
        devices: worker.cards.clone(),
        scan_failure: worker.scan_failure.clone(),
    };
    worker.reply(greeting.packet.request, &started, Vec::new())?;
    loop {
        let received = match worker.reader.receive(&WORKER_PACKET_LIMITS) {
            Ok(received) => received,
            Err(ProtocolError::Closed) => return Ok(()),
            Err(error) => return Err(error.into()),
        };
        let request = received.packet.request;
        let message = received.packet.parse::<ToWorker>()?;
        let (reply, blobs) = match message {
            ToWorker::Hello { .. } => (
                refused(refusal(
                    RefusalCode::OutOfOrder,
                    "the worker is already greeted",
                )),
                Vec::new(),
            ),
            ToWorker::Shutdown => return Ok(()),
            ToWorker::LanguageModelFiles { entry, .. } => (
                refused(refusal(
                    RefusalCode::UnsupportedModel,
                    format!(
                        "{entry}: the card worker runs models compiled for the card, handed as one file"
                    ),
                )),
                Vec::new(),
            ),
            ToWorker::Model { name, bytes, file } => {
                match worker.load(&name, bytes, &file, received.descriptors) {
                    Ok(loaded) => (loaded, Vec::new()),
                    Err(refusal) => (refused(refusal), Vec::new()),
                }
            }
            ToWorker::Infer { inputs } => match worker.infer(&inputs, &received.packet.blobs) {
                Ok(answer) => answer,
                Err(refusal) => (refused(refusal), Vec::new()),
            },
            ToWorker::LanguageModel { name, bytes, file } => {
                match worker.load_language(&name, bytes, &file, received.descriptors) {
                    Ok(loaded) => (loaded, Vec::new()),
                    Err(refusal) => (refused(refusal), Vec::new()),
                }
            }
            ToWorker::Transcribe { task, language } => (
                worker.transcribe(task, language.as_deref(), &received.packet.blobs),
                Vec::new(),
            ),
            ToWorker::Count { .. } => (
                refused(refusal(
                    RefusalCode::InvalidInput,
                    "the card worker cannot count a prompt's tokens without answering it",
                )),
                Vec::new(),
            ),
            ToWorker::Generate {
                json_schema: Some(_),
                ..
            } => (
                refused(refusal(
                    RefusalCode::InvalidInput,
                    "the card worker cannot hold an answer to a JSON schema",
                )),
                Vec::new(),
            ),
            #[cfg(card_language_models)]
            ToWorker::Generate {
                owner,
                messages,
                template_settings,
                tools,
                settings,
                json_schema: None,
            } => (
                worker.generate(
                    request,
                    Generation {
                        owner,
                        messages,
                        template_settings,
                        tools,
                        settings,
                        frames: received.packet.blobs,
                    },
                )?,
                Vec::new(),
            ),
            #[cfg(not(card_language_models))]
            ToWorker::Generate { .. } => (
                refused(refusal(
                    RefusalCode::OutOfOrder,
                    "an answer was asked before a language model",
                )),
                Vec::new(),
            ),
        };
        // specs/0144 LCF-27: after a runtime failure the card's model may be unusable, so the
        // worker holds none and the service loads it again or stops the worker.
        if matches!(reply, FromWorker::Failed { .. }) {
            worker.drop_models();
        }
        worker.reply(request, &reply, blobs)?;
    }
}

pub(crate) fn refused(refusal: Refusal) -> FromWorker {
    FromWorker::Refused {
        code: refusal.code,
        message: refusal.message,
    }
}

impl Worker {
    fn reply(
        &mut self,
        request: u64,
        message: &FromWorker,
        blobs: Vec<Vec<u8>>,
    ) -> Result<(), WorkerError> {
        let packet = Packet::message(request, message, blobs)?;
        self.writer
            .send(&packet, &[])
            .map_err(|error| WorkerError::Protocol(ProtocolError::Io(error)))
    }

    /// NPC-3 and NPC-4: the sealed file, then the model read from it, then the card.
    fn load(
        &mut self,
        name: &str,
        bytes: u64,
        file: &WireFile,
        descriptors: Vec<ReceivedDescriptor>,
    ) -> Result<FromWorker, Refusal> {
        let mapping = self.take_sealed(bytes, file, descriptors)?;
        let description = bridge::describe(mapping.bytes())
            .map_err(|error| bridge_refusal(error, &format!("{name} could not be read")))?;
        if self.cards.is_empty() {
            let reason = self.no_card_reason();
            return Err(refusal(
                RefusalCode::NoCard,
                format!(
                    "{name} (compiled for {}) has no card to run on: {reason} (runtime line {LINE})",
                    description.compiled_for.join(", ")
                ),
            ));
        }
        let (card, card_architecture) = CardModel::open(mapping.bytes()).map_err(|error| {
            bridge_refusal(
                error,
                &format!(
                    "{name} (compiled for {}) does not load on the card ({})",
                    description.compiled_for.join(", "),
                    self.cards.join(", ")
                ),
            )
        })?;
        let loaded = FromWorker::Loaded {
            compiled_for: description.compiled_for,
            device: card_architecture,
            inputs: description.inputs.clone(),
            outputs: description.outputs.clone(),
        };
        self.model = Some(LoadedModel {
            card,
            inputs: description.inputs,
            outputs: description.outputs,
            _mapping: mapping,
        });
        Ok(loaded)
    }

    /// NPC-3 and CLM-4: one model per worker, handed as a sealed descriptor of the size named.
    fn take_sealed(
        &self,
        bytes: u64,
        file: &WireFile,
        descriptors: Vec<ReceivedDescriptor>,
    ) -> Result<Mapping, Refusal> {
        if self.holds_a_model() {
            return Err(refusal(
                RefusalCode::OutOfOrder,
                "the worker already holds a model",
            ));
        }
        let WireFile::Descriptor { index } = file else {
            return Err(refusal(
                RefusalCode::NotSealed,
                "the worker takes a model only as a sealed descriptor",
            ));
        };
        let descriptor = descriptors
            .into_iter()
            .nth(*index as usize)
            .ok_or_else(|| {
                refusal(
                    RefusalCode::NotSealed,
                    format!("descriptor {index} did not arrive with the model"),
                )
            })?;
        map_sealed(descriptor, bytes)
    }

    /// NPC-5: every input stream once, in the model's order, one float32 frame each.
    fn infer(
        &mut self,
        names: &[String],
        parts: &[Vec<u8>],
    ) -> Result<(FromWorker, Vec<Vec<u8>>), Refusal> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| refusal(RefusalCode::OutOfOrder, "an inference came before a model"))?;
        streams::check(&model.inputs, names, parts)
            .map_err(|error| refusal(RefusalCode::InvalidInput, error.to_string()))?;
        let values: Vec<Vec<f32>> = parts.iter().map(|part| streams::decode_f32(part)).collect();
        let inputs: Vec<(&str, &[f32])> = names
            .iter()
            .zip(&values)
            .map(|(name, values)| (name.as_str(), values.as_slice()))
            .collect();
        let mut outputs: Vec<(&str, Vec<f32>)> = Vec::with_capacity(model.outputs.len());
        for stream in &model.outputs {
            let elements = usize::try_from(stream.elements).map_err(|_| {
                refusal(
                    RefusalCode::InvalidInput,
                    format!("output {} does not fit this process", stream.name),
                )
            })?;
            outputs.push((stream.name.as_str(), vec![0.0; elements]));
        }
        match model.card.run(&inputs, &mut outputs) {
            Ok(()) => {}
            Err(BridgeError::Refused { code, message }) => return Err(refusal(code, message)),
            Err(BridgeError::Failed(message)) => {
                return Ok((FromWorker::Failed { message }, Vec::new()));
            }
        }
        let names = outputs.iter().map(|(name, _)| name.to_string()).collect();
        let blobs = outputs
            .iter()
            .map(|(_, values)| streams::encode_f32(values))
            .collect();
        Ok((FromWorker::Inferred { outputs: names }, blobs))
    }
}

/// A refusal of the bridge keeps its code; a runtime failure while loading is a refusal of the
/// model with the runtime's words, since no model is on the card yet.
fn bridge_refusal(error: BridgeError, context: &str) -> Refusal {
    match error {
        BridgeError::Refused { code, message } => refusal(code, format!("{context}: {message}")),
        BridgeError::Failed(message) => refusal(
            RefusalCode::NotACompiledModel,
            format!("{context}: {message}"),
        ),
    }
}

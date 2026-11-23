//! The card worker (specs/0088 NPC-2 to NPC-5): started by `anet serve` with the private channel as
//! its standard input, it lists the cards, takes one compiled model as a sealed in-memory file,
//! configures it on the card and answers one inference at a time.

use crate::bridge::{self, BridgeError, CardModel};
use crate::protocol::{
    CARD_PACKET_LIMITS, CARD_PROTOCOL_VERSION, FromWorker, RefusalCode, StreamDescription, ToWorker,
};
use crate::streams;
use anet_worker_channel::framing::{Packet, ProtocolError, WireFile};
use anet_worker_channel::transport::{ChannelReader, ChannelWriter, ReceivedDescriptor};
use std::os::fd::{AsFd, AsRawFd};

/// The runtime line this worker is built against, from the build script.
const LINE: &str = env!("ANET_NPU_CARD_LINE");

#[derive(Debug, thiserror::Error)]
pub enum WorkerError {
    #[error("the channel to the service could not be opened: {0}")]
    Channel(#[source] std::io::Error),
    #[error("the channel to the service failed: {0}")]
    Protocol(#[from] ProtocolError),
    #[error(
        "the service's first message was not a greeting of protocol version {CARD_PROTOCOL_VERSION}"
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

/// A sealed in-memory file mapped read-only, for as long as the model on the card lives.
pub(crate) struct Mapping {
    address: *mut libc::c_void,
    length: usize,
    _file: ReceivedDescriptor,
}

impl Mapping {
    fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping is `length` readable bytes of a file sealed against change, and it
        // lives as long as `self`.
        unsafe { std::slice::from_raw_parts(self.address.cast::<u8>(), self.length) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the address and length are those mmap returned, unmapped once, here.
        unsafe { libc::munmap(self.address, self.length) };
    }
}

/// NPC-3: the descriptor must be a sealed in-memory file of exactly the size the service named.
fn map_sealed(file: ReceivedDescriptor, expected_bytes: u64) -> Result<Mapping, Refusal> {
    anet_worker_channel::sealed::check_sealed(file.as_fd())
        .map_err(|error| refusal(RefusalCode::NotSealed, format!("the model's file {error}")))?;
    let size = std::fs::File::from(file.try_clone().map_err(|error| {
        refusal(
            RefusalCode::NotSealed,
            format!("the model's file could not be kept: {error}"),
        )
    })?)
    .metadata()
    .map_err(|error| {
        refusal(
            RefusalCode::NotSealed,
            format!("the model's file size is unknown: {error}"),
        )
    })?
    .len();
    if size != expected_bytes || size == 0 {
        return Err(refusal(
            RefusalCode::NotSealed,
            format!("the model's file holds {size} bytes; the service named {expected_bytes}"),
        ));
    }
    let length = usize::try_from(size).map_err(|_| {
        refusal(
            RefusalCode::NotSealed,
            format!("{size} bytes do not fit this process"),
        )
    })?;
    // SAFETY: a read-only private mapping of a sealed file this process holds open.
    let address = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            length,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    if address == libc::MAP_FAILED {
        return Err(refusal(
            RefusalCode::NotSealed,
            format!(
                "the model's file could not be mapped: {}",
                std::io::Error::last_os_error()
            ),
        ));
    }
    Ok(Mapping {
        address,
        length,
        _file: file,
    })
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
    let greeting = reader.receive(&CARD_PACKET_LIMITS)?;
    match greeting.packet.parse::<ToWorker>()? {
        ToWorker::Hello {
            version: CARD_PROTOCOL_VERSION,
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
        version: CARD_PROTOCOL_VERSION,
        line: LINE
            .parse()
            .expect("the build script sets the line to 4 or 5"),
        cards: worker.cards.clone(),
        scan_failure: worker.scan_failure.clone(),
    };
    worker.reply(greeting.packet.request, &started, Vec::new())?;
    loop {
        let received = match worker.reader.receive(&CARD_PACKET_LIMITS) {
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
            ToWorker::Generate {
                owner,
                messages,
                template_settings,
                tools,
                settings,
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
        };
        worker.reply(request, &reply, blobs)?;
    }
}

/// One `Generate` as the worker reads it.
pub(crate) struct Generation {
    pub(crate) owner: String,
    pub(crate) messages: Vec<String>,
    pub(crate) template_settings: std::collections::BTreeMap<String, bool>,
    pub(crate) tools: Vec<String>,
    pub(crate) settings: crate::protocol::GenerationSettings,
    /// One packed RGB frame per image part, for a vision-language model (specs/0096 CVL-5).
    pub(crate) frames: Vec<Vec<u8>>,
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
            card: card_architecture,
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

    /// CLM-4: the language model is read from memory before the card is asked.
    #[cfg(card_language_models)]
    fn load_language(
        &mut self,
        name: &str,
        bytes: u64,
        file: &WireFile,
        descriptors: Vec<ReceivedDescriptor>,
    ) -> Result<FromWorker, Refusal> {
        let mapping = self.take_sealed(bytes, file, descriptors)?;
        let description = bridge::describe_language(mapping.bytes())
            .map_err(|error| bridge_refusal(error, &format!("{name} could not be read")))?;
        if self.cards.is_empty() {
            return Err(refusal(
                RefusalCode::NoCard,
                format!(
                    "{name} (a {} carrying {}, {} bytes in {} chunks) has no card to run on: {} (runtime line {LINE})",
                    if description.vision {
                        "vision-language model"
                    } else {
                        "language model"
                    },
                    description.resources.join(", "),
                    description.bytes,
                    description.chunks,
                    self.no_card_reason()
                ),
            ));
        }
        let does_not_load = |error| {
            bridge_refusal(
                error,
                &format!(
                    "{name} does not load on the card ({})",
                    self.cards.join(", ")
                ),
            )
        };
        // specs/0096 CVL-2: a vision-language model runs on the runtime's own vision path.
        let (language, frame) = if description.vision {
            let model = bridge::VisionModel::open(mapping.bytes()).map_err(does_not_load)?;
            let frame = model.frame();
            (
                crate::language::LanguageOnCard::Vision(crate::language::LoadedVision::new(
                    model, mapping,
                )),
                Some(frame),
            )
        } else {
            let model = bridge::LanguageModel::open(mapping.bytes()).map_err(does_not_load)?;
            (
                crate::language::LanguageOnCard::Text(crate::language::LoadedLanguage::new(
                    model, mapping,
                )),
                None,
            )
        };
        let loaded = FromWorker::LanguageModelLoaded {
            card: self.cards.join(", "),
            resources: description.resources,
            frame,
        };
        self.language = Some(language);
        Ok(loaded)
    }

    #[cfg(not(card_language_models))]
    fn load_language(
        &mut self,
        name: &str,
        _bytes: u64,
        _file: &WireFile,
        _descriptors: Vec<ReceivedDescriptor>,
    ) -> Result<FromWorker, Refusal> {
        Err(refusal(
            RefusalCode::UnsupportedModel,
            format!("{name}: the worker built for runtime line {LINE} runs no language models"),
        ))
    }

    /// CLM-5: the pieces of the answer go out as they come; the returned message ends it.
    #[cfg(card_language_models)]
    fn generate(
        &mut self,
        request: u64,
        generation: Generation,
    ) -> Result<FromWorker, WorkerError> {
        let Some(language) = self.language.as_mut() else {
            return Ok(refused(refusal(
                RefusalCode::OutOfOrder,
                "an answer was asked before a language model",
            )));
        };
        if let Err(reason) = generation.settings.check() {
            return Ok(refused(refusal(RefusalCode::InvalidInput, reason)));
        }
        language.generate(&mut self.writer, request, generation)
    }

    #[cfg(not(card_language_models))]
    fn generate(
        &mut self,
        _request: u64,
        _generation: Generation,
    ) -> Result<FromWorker, WorkerError> {
        Ok(refused(refusal(
            RefusalCode::OutOfOrder,
            "an answer was asked before a language model",
        )))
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

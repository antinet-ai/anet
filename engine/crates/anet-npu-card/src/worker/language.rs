//! The worker's language models (specs/0092, specs/0094 to specs/0097): loaded from the sealed
//! copy as a text, vision-language or speech-to-text model, and asked to answer or transcribe.

use super::{LINE, Worker, refusal, refused};
#[cfg(card_language_models)]
use super::{WorkerError, bridge_refusal};
#[cfg(card_language_models)]
use crate::bridge;
use crate::worker::Refusal;
use anet_worker_channel::framing::WireFile;
use anet_worker_channel::transport::ReceivedDescriptor;
#[cfg(card_language_models)]
use anet_worker_protocol::LanguageKind;
use anet_worker_protocol::{FromWorker, RefusalCode};

#[cfg(card_language_models)]
/// One `Generate` as the worker reads it.
pub(crate) struct Generation {
    pub(crate) owner: String,
    pub(crate) messages: Vec<String>,
    pub(crate) template_settings: std::collections::BTreeMap<String, bool>,
    pub(crate) tools: Vec<String>,
    pub(crate) settings: anet_worker_protocol::GenerationSettings,
    /// One packed RGB frame per image part, for a vision-language model (specs/0096 CVL-5).
    pub(crate) frames: Vec<Vec<u8>>,
}

impl Worker {
    /// CLM-4: the language model is read from memory before the card is asked.
    #[cfg(card_language_models)]
    pub(super) fn load_language(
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
                    if description.speech {
                        "speech-to-text model"
                    } else if description.vision {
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
        // specs/0096 CVL-2 and specs/0097 CST-2: vision-language and speech models run on the
        // runtime's own paths for them.
        let (language, kind) = if description.speech {
            let model = bridge::SpeechModel::open(mapping.bytes()).map_err(does_not_load)?;
            (
                crate::language::LanguageOnCard::Speech(crate::language::LoadedSpeech::new(
                    model, mapping,
                )),
                LanguageKind::Speech,
            )
        } else if description.vision {
            let model = bridge::VisionModel::open(mapping.bytes()).map_err(does_not_load)?;
            let frame = model.frame();
            (
                crate::language::LanguageOnCard::Vision(crate::language::LoadedVision::new(
                    model, mapping,
                )),
                LanguageKind::Vision { frame },
            )
        } else {
            let model = bridge::LanguageModel::open(mapping.bytes()).map_err(does_not_load)?;
            (
                crate::language::LanguageOnCard::Text(crate::language::LoadedLanguage::new(
                    model, mapping,
                )),
                LanguageKind::Text,
            )
        };
        let loaded = FromWorker::LanguageModelLoaded {
            device: self.cards.join(", "),
            resources: description.resources,
            kind,
        };
        self.language = Some(language);
        Ok(loaded)
    }

    #[cfg(not(card_language_models))]
    pub(super) fn load_language(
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
    pub(super) fn generate(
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

    /// specs/0097 CST-6: the clip is one binary part of float32 samples.
    #[cfg(card_language_models)]
    pub(super) fn transcribe(
        &mut self,
        task: anet_worker_protocol::SpeechTask,
        language: Option<&str>,
        blobs: &[Vec<u8>],
    ) -> FromWorker {
        let Some(crate::language::LanguageOnCard::Speech(speech)) = self.language.as_mut() else {
            return refused(refusal(
                RefusalCode::OutOfOrder,
                "a transcription was asked of a worker that holds no speech model",
            ));
        };
        let [clip] = blobs else {
            return refused(refusal(
                RefusalCode::InvalidInput,
                format!("a transcription takes one clip, not {}", blobs.len()),
            ));
        };
        speech.transcribe(clip, task, language)
    }

    #[cfg(not(card_language_models))]
    pub(super) fn transcribe(
        &mut self,
        _task: anet_worker_protocol::SpeechTask,
        _language: Option<&str>,
        _blobs: &[Vec<u8>],
    ) -> FromWorker {
        refused(refusal(
            RefusalCode::OutOfOrder,
            "a transcription was asked of a worker that holds no speech model",
        ))
    }
}

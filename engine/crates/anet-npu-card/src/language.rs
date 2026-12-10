//! The card worker's language model (specs/0092, specs/0094, specs/0096): the model loaded on the card from the
//! sealed copy, kept mapped for as long as the model lives, and one answer at a time sent back as
//! the prompt's counts, then pieces. A conversation continues on the card only for the same owner
//! with the same template settings and tools.

use crate::answer::samples_of;
use crate::answer::{ConversationKey, PendingText, may_continue};
use crate::bridge::{
    AnswerPrompt, AnswerSink, BridgeError, LanguageModel, SpeechModel, VisionModel,
};
use crate::worker::{Generation, Mapping, WorkerError, refusal, refused};
use anet_worker_channel::framing::{Packet, ProtocolError};
use anet_worker_channel::transport::ChannelWriter;
use anet_worker_protocol::RefusalCode;
use anet_worker_protocol::{FromWorker, SpeechTask};

/// The language model a worker holds: a text model through the chat library, or a
/// vision-language model through the runtime's vision path (specs/0096).
pub(crate) enum LanguageOnCard {
    Text(LoadedLanguage),
    Vision(LoadedVision),
    Speech(LoadedSpeech),
}

impl LanguageOnCard {
    pub(crate) fn generate(
        &mut self,
        writer: &mut ChannelWriter,
        request: u64,
        generation: Generation,
    ) -> Result<FromWorker, WorkerError> {
        match self {
            Self::Text(language) => {
                if !generation.frames.is_empty() {
                    return Ok(refused(refusal(
                        RefusalCode::InvalidInput,
                        "a text model takes no images",
                    )));
                }
                language.generate(writer, request, generation)
            }
            Self::Vision(vision) => vision.generate(writer, request, generation),
            // specs/0097 CST-2: a speech model is never asked to chat.
            Self::Speech(_) => Ok(refused(refusal(
                RefusalCode::InvalidInput,
                "a speech-to-text model answers transcriptions, not chat",
            ))),
        }
    }
}

/// A speech-to-text model on the card (specs/0097).
pub(crate) struct LoadedSpeech {
    model: SpeechModel,
    _mapping: Mapping,
}

impl LoadedSpeech {
    pub(crate) fn new(model: SpeechModel, mapping: Mapping) -> Self {
        Self {
            model,
            _mapping: mapping,
        }
    }

    /// CST-6: `clip` is float32 samples, little-endian, which must lie in [-1, 1].
    pub(crate) fn transcribe(
        &mut self,
        clip: &[u8],
        task: SpeechTask,
        language: Option<&str>,
    ) -> FromWorker {
        let samples = match samples_of(clip) {
            Ok(samples) => samples,
            Err(reason) => return refused(refusal(RefusalCode::InvalidInput, reason)),
        };
        match self.model.transcribe(&samples, task, language) {
            Ok(segments) => FromWorker::Transcribed { segments },
            Err(BridgeError::Refused { code, message }) => refused(refusal(code, message)),
            Err(BridgeError::Failed(message)) => FromWorker::Failed { message },
        }
    }
}

/// A vision-language model on the card; every answer starts from a cleared context (specs/0096).
pub(crate) struct LoadedVision {
    model: VisionModel,
    _mapping: Mapping,
}

impl LoadedVision {
    pub(crate) fn new(model: VisionModel, mapping: Mapping) -> Self {
        Self {
            model,
            _mapping: mapping,
        }
    }

    fn generate(
        &mut self,
        writer: &mut ChannelWriter,
        request: u64,
        generation: Generation,
    ) -> Result<FromWorker, WorkerError> {
        if !generation.tools.is_empty() {
            return Ok(refused(refusal(
                RefusalCode::InvalidInput,
                "a vision-language model on the card takes no tools",
            )));
        }
        let mut sink = ChannelSink {
            writer,
            request,
            pending: PendingText::default(),
            failure: None,
        };
        let generated = self.model.generate(
            &generation.messages,
            &generation.frames,
            &generation.settings,
            &mut sink,
        );
        if let Some(error) = sink.failure.take() {
            return Err(error);
        }
        let rest = sink.pending.take_rest();
        if !rest.is_empty() {
            send(writer, request, &FromWorker::Piece { text: rest })?;
        }
        Ok(match generated {
            Ok((end, pieces)) => FromWorker::Generated {
                end,
                pieces,
                tool_calls: Vec::new(),
            },
            Err(BridgeError::Refused { code, message }) => refused(refusal(code, message)),
            Err(BridgeError::Failed(message)) => FromWorker::Failed { message },
        })
    }
}

pub(crate) struct LoadedLanguage {
    model: LanguageModel,
    /// What the last completed answer belonged to; `None` before the first.
    last: Option<ConversationKey>,
    _mapping: Mapping,
}

fn send(writer: &mut ChannelWriter, request: u64, message: &FromWorker) -> Result<(), WorkerError> {
    let packet = Packet::message(request, message, Vec::new())?;
    writer
        .send(&packet, &[])
        .map_err(|error| WorkerError::Protocol(ProtocolError::Io(error)))
}

/// Sends the answer's messages to the service as the card gives them.
struct ChannelSink<'a> {
    writer: &'a mut ChannelWriter,
    request: u64,
    pending: PendingText,
    failure: Option<WorkerError>,
}

impl ChannelSink<'_> {
    fn send(&mut self, message: &FromWorker) -> bool {
        match send(self.writer, self.request, message) {
            Ok(()) => true,
            Err(error) => {
                self.failure = Some(error);
                false
            }
        }
    }
}

impl AnswerSink for ChannelSink<'_> {
    fn prompted(&mut self, prompt_tokens: u32, cached_tokens: u32) -> bool {
        self.send(&FromWorker::Prompted {
            prompt_tokens,
            cached_tokens,
        })
    }

    fn piece(&mut self, bytes: &[u8]) -> bool {
        let text = self.pending.take_whole(bytes);
        if text.is_empty() {
            return true;
        }
        self.send(&FromWorker::Piece { text })
    }
}

impl LoadedLanguage {
    pub(crate) fn new(model: LanguageModel, mapping: Mapping) -> Self {
        Self {
            model,
            last: None,
            _mapping: mapping,
        }
    }

    fn generate(
        &mut self,
        writer: &mut ChannelWriter,
        request: u64,
        generation: Generation,
    ) -> Result<FromWorker, WorkerError> {
        let template_json = serde_json::to_string(&generation.template_settings)
            .map_err(|error| WorkerError::Protocol(ProtocolError::Json(error)))?;
        let key = ConversationKey {
            owner: generation.owner,
            template_settings: generation.template_settings,
            tools: generation.tools,
        };
        let fresh = !may_continue(self.last.as_ref(), &key);
        // Whatever happens next, the card's context is no longer one this owner may continue
        // unless the answer completes.
        self.last = None;
        let mut sink = ChannelSink {
            writer,
            request,
            pending: PendingText::default(),
            failure: None,
        };
        let prompt = AnswerPrompt {
            messages: &generation.messages,
            tools: &key.tools,
            template_settings_json: &template_json,
        };
        let generated = self
            .model
            .generate(&prompt, fresh, &generation.settings, &mut sink);
        if let Some(error) = sink.failure.take() {
            return Err(error);
        }
        let rest = sink.pending.take_rest();
        if !rest.is_empty() {
            send(writer, request, &FromWorker::Piece { text: rest })?;
        }
        Ok(match generated {
            Ok((end, pieces, tool_calls)) => {
                if end.leaves_a_conversation() {
                    self.last = Some(key);
                }
                FromWorker::Generated {
                    end: end.reported(),
                    pieces,
                    tool_calls,
                }
            }
            Err(BridgeError::Refused { code, message }) => refused(refusal(code, message)),
            Err(BridgeError::Failed(message)) => FromWorker::Failed { message },
        })
    }
}

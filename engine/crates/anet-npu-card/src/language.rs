//! The card worker's language model (specs/0092, specs/0094): the model loaded on the card from the
//! sealed copy, kept mapped for as long as the model lives, and one answer at a time sent back as
//! the prompt's counts, then pieces. A conversation continues on the card only for the same owner
//! with the same template settings.

use crate::answer::{PendingText, may_continue};
use crate::bridge::{AnswerSink, BridgeError, LanguageModel};
use crate::protocol::{FromWorker, GenerationSettings};
use crate::worker::{Mapping, WorkerError, refusal, refused};
use anet_worker_channel::framing::{Packet, ProtocolError};
use anet_worker_channel::transport::ChannelWriter;
use std::collections::BTreeMap;

pub(crate) struct LoadedLanguage {
    model: LanguageModel,
    /// Who asked the last answer, and with which template settings; `None` before the first.
    last: Option<(String, BTreeMap<String, bool>)>,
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

    pub(crate) fn generate(
        &mut self,
        writer: &mut ChannelWriter,
        request: u64,
        owner: &str,
        messages: &[String],
        template_settings: &BTreeMap<String, bool>,
        settings: &GenerationSettings,
    ) -> Result<FromWorker, WorkerError> {
        let template_json = serde_json::to_string(template_settings)
            .map_err(|error| WorkerError::Protocol(ProtocolError::Json(error)))?;
        let fresh = !may_continue(self.last.as_ref(), owner, template_settings);
        // Whatever happens next, the card's context is no longer one this owner may continue
        // unless the answer completes.
        self.last = None;
        let mut sink = ChannelSink {
            writer,
            request,
            pending: PendingText::default(),
            failure: None,
        };
        let generated = self
            .model
            .generate(messages, &template_json, fresh, settings, &mut sink);
        if let Some(error) = sink.failure.take() {
            return Err(error);
        }
        let rest = sink.pending.take_rest();
        if !rest.is_empty() {
            send(writer, request, &FromWorker::Piece { text: rest })?;
        }
        Ok(match generated {
            Ok((end, pieces)) => {
                self.last = Some((owner.to_string(), template_settings.clone()));
                FromWorker::Generated { end, pieces }
            }
            Err(BridgeError::Refused { code, message }) => refused(refusal(code, message)),
            Err(BridgeError::Failed(message)) => FromWorker::Failed { message },
        })
    }
}

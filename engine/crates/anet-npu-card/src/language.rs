//! The card worker's language model (specs/0092): the model loaded on the card from the sealed copy,
//! kept mapped for as long as the model lives, and one answer at a time sent back as pieces.

use crate::bridge::{BridgeError, LanguageModel};
use crate::protocol::{FromWorker, GenerationSettings};
use crate::worker::{Mapping, WorkerError, refusal, refused};
use anet_worker_channel::framing::{Packet, ProtocolError};
use anet_worker_channel::transport::ChannelWriter;
use std::collections::BTreeMap;

pub(crate) struct LoadedLanguage {
    model: LanguageModel,
    _mapping: Mapping,
}

/// Bytes of generated text not yet sent: a token can end inside a multi-byte character, whose rest
/// comes with the next token.
#[derive(Default)]
struct PendingText {
    bytes: Vec<u8>,
}

impl PendingText {
    /// The text that is whole so far; an incomplete character at the end waits for the next bytes.
    fn take_whole(&mut self, more: &[u8]) -> String {
        self.bytes.extend_from_slice(more);
        let whole = match std::str::from_utf8(&self.bytes) {
            Ok(_) => self.bytes.len(),
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            // An invalid sequence, not an unfinished one: sent with the replacement character.
            Err(_) => self.bytes.len(),
        };
        let rest = self.bytes.split_off(whole);
        let text = String::from_utf8_lossy(&self.bytes).into_owned();
        self.bytes = rest;
        text
    }

    fn take_rest(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.bytes).into_owned();
        self.bytes.clear();
        text
    }
}

fn send_piece(writer: &mut ChannelWriter, request: u64, text: String) -> Result<(), WorkerError> {
    let packet = Packet::message(request, &FromWorker::Piece { text }, Vec::new())?;
    writer
        .send(&packet, &[])
        .map_err(|error| WorkerError::Protocol(ProtocolError::Io(error)))
}

impl LoadedLanguage {
    pub(crate) fn new(model: LanguageModel, mapping: Mapping) -> Self {
        Self {
            model,
            _mapping: mapping,
        }
    }

    pub(crate) fn generate(
        &mut self,
        writer: &mut ChannelWriter,
        request: u64,
        messages: &[String],
        template_settings: &BTreeMap<String, bool>,
        settings: &GenerationSettings,
    ) -> Result<FromWorker, WorkerError> {
        let template_json = serde_json::to_string(template_settings)
            .map_err(|error| WorkerError::Protocol(ProtocolError::Json(error)))?;
        let mut pending = PendingText::default();
        let mut send_failure: Option<WorkerError> = None;
        let mut on_piece = |bytes: &[u8]| {
            let text = pending.take_whole(bytes);
            if text.is_empty() {
                return true;
            }
            match send_piece(writer, request, text) {
                Ok(()) => true,
                Err(error) => {
                    send_failure = Some(error);
                    false
                }
            }
        };
        let generated = self
            .model
            .generate(messages, &template_json, settings, &mut on_piece);
        if let Some(error) = send_failure {
            return Err(error);
        }
        let rest = pending.take_rest();
        if !rest.is_empty() {
            send_piece(writer, request, rest)?;
        }
        Ok(match generated {
            Ok((end, pieces)) => FromWorker::Generated { end, pieces },
            Err(BridgeError::Refused { code, message }) => refused(refusal(code, message)),
            Err(BridgeError::Failed(message)) => FromWorker::Failed { message },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::PendingText;

    #[test]
    fn a_character_split_across_tokens_is_sent_whole() {
        let mut pending = PendingText::default();
        let pump = "pompa ü".as_bytes();
        let (first, second) = pump.split_at(pump.len() - 1);
        assert_eq!(pending.take_whole(first), "pompa ");
        assert_eq!(pending.take_whole(second), "ü");
        assert_eq!(pending.take_rest(), "");
    }

    #[test]
    fn an_invalid_sequence_is_sent_replaced_and_a_cut_end_is_flushed() {
        let mut pending = PendingText::default();
        assert_eq!(pending.take_whole(&[b'a', 0xff, b'b']), "a\u{fffd}b");
        assert_eq!(pending.take_whole(&[0xc3]), "");
        assert_eq!(pending.take_rest(), "\u{fffd}");
    }
}

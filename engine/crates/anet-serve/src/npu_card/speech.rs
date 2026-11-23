//! Speech-to-text models on the NPU card (specs/0097): a card worker of its own holds the model and
//! answers one clip at a time with its segments. A worker that fails is dropped, and the next clip
//! starts a new one (CST-5).

use super::chat::{CardModelSource, card_error, start_language_worker};
use super::{CardWorker, failed};
use crate::errors::ServeError;
use anet_decide::elsewhere::ElsewhereError;
use anet_explain::MemoryReservation;
use anet_npu_card::protocol::{FromWorker, LanguageKind, SpeechSegment, SpeechTask, ToWorker};
use std::sync::{Mutex, PoisonError};

pub struct CardSpeechModel {
    /// The worker that holds the model; `None` once it failed, until the next clip.
    worker: Mutex<Option<CardWorker>>,
    source: CardModelSource,
    _reservation: MemoryReservation,
}

fn start_speech_worker(source: &CardModelSource) -> Result<CardWorker, ElsewhereError> {
    let (worker, kind) = start_language_worker(source)?;
    if kind != LanguageKind::Speech {
        return Err(ElsewhereError::Refused {
            code: "unsupported-model".to_string(),
            message: format!(
                "the model is a {kind:?} model, not a speech-to-text model; only a speech-to-text model takes the role transcription"
            ),
        });
    }
    Ok(worker)
}

impl CardSpeechModel {
    /// CST-5: starts a card worker and loads the model on the card from the sealed copy.
    pub(crate) fn load(
        source: CardModelSource,
        reservation: MemoryReservation,
    ) -> Result<Self, ServeError> {
        let worker = start_speech_worker(&source).map_err(card_error)?;
        Ok(Self {
            worker: Mutex::new(Some(worker)),
            source,
            _reservation: reservation,
        })
    }

    pub(crate) fn runtime_digest(&self) -> anet_trust::Sha256Digest {
        self.source.runtime_digest
    }

    /// The segments of one clip of 16 kHz mono samples. Blocking.
    pub fn transcribe(
        &self,
        samples: &[f32],
        task: SpeechTask,
        language: Option<String>,
    ) -> Result<Vec<SpeechSegment>, ServeError> {
        let mut slot = self.worker.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(start_speech_worker(&self.source).map_err(card_error)?);
        }
        let Some(worker) = slot.as_mut() else {
            return Err(ServeError::Engine(
                "the speech model's worker could not be held".to_string(),
            ));
        };
        let clip: Vec<u8> = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        let message = ToWorker::Transcribe { task, language };
        let answer = worker
            .send(&message, vec![clip], &[])
            .and_then(|request| worker.receive(request));
        let reply = match answer {
            Ok((reply, _)) => reply,
            Err(error) => {
                // A worker that failed is not asked again; the next clip starts a new one.
                *slot = None;
                return Err(card_error(error));
            }
        };
        match reply {
            FromWorker::Transcribed { segments } => Ok(segments),
            FromWorker::Refused { code, message } => Err(card_error(ElsewhereError::Refused {
                code: code.to_string(),
                message,
            })),
            FromWorker::Failed { message } => {
                *slot = None;
                Err(card_error(failed(format!("failed: {message}"))))
            }
            other => {
                *slot = None;
                Err(card_error(failed(format!(
                    "answered a transcription with {}",
                    super::describe(&other)
                ))))
            }
        }
    }
}

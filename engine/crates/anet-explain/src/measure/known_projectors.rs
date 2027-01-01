//! The judgements of projectors this process has asked for (specs/0203,
//! PRJ-4 and PRJ-17). Everything that reckons with a projector asks here, so
//! that the load, the listing and the check of a pull know the same.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use anet_gguf::HeaderFile;

use super::known::{digest_of, is_only_what_is_known, method, FAILURE_COUNTS_FOR};
use super::{MeasureError, Measurer, ProjectorMemory, ProjectorQuestion, ProjectorRefusal};

/// Pairs whose judgement is kept; the one asked for longest ago goes first.
const MOST_PAIRS: usize = 256;

/// Why a projector is not set up beside its model.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ProjectorProblem {
    /// This release's runtime cannot open it, and why.
    #[error("{0}")]
    DoesNotOpen(String),
    /// Nothing is known of it: that says nothing about the file.
    #[error("whether the projector opens could not be told: {0}")]
    NotJudged(MeasureError),
}

type Judgement = Result<ProjectorMemory, ProjectorProblem>;

#[derive(Clone, PartialEq, Eq, Hash)]
struct PairKey {
    model: Vec<([u8; 32], u64)>,
    projector: ([u8; 32], u64),
}

#[derive(Default)]
struct KnownPair {
    judgement: Option<(Judgement, Instant)>,
    /// Held while the pair is set up, so that two who ask the same at once
    /// do not both start a process.
    being_judged: Arc<Mutex<()>>,
    last_asked: u64,
}

impl KnownPair {
    /// The judgement as far as it answers who asked at `asked_at`. What the
    /// runtime said of the files stays; a run without an answer is tried
    /// again, since a busy machine may have been the cause.
    fn answer(&self, asked_at: Instant) -> Option<Judgement> {
        let (judgement, at) = self.judgement.as_ref()?;
        let still_counts = match judgement {
            Ok(_) | Err(ProjectorProblem::DoesNotOpen(_)) => true,
            Err(ProjectorProblem::NotJudged(MeasureError::NoRoom { .. })) => false,
            Err(ProjectorProblem::NotJudged(_)) => at.elapsed() < FAILURE_COUNTS_FOR,
        };
        (still_counts || asked_at < *at).then(|| judgement.clone())
    }
}

#[derive(Default)]
struct KnownPairs {
    pairs: HashMap<PairKey, KnownPair>,
    clock: u64,
}

impl KnownPairs {
    fn pair(&mut self, key: &PairKey) -> &mut KnownPair {
        self.clock += 1;
        if !self.pairs.contains_key(key) && self.pairs.len() >= MOST_PAIRS {
            let oldest = self
                .pairs
                .iter()
                .min_by_key(|(_, pair)| pair.last_asked)
                .map(|(key, _)| key.clone());
            if let Some(oldest) = oldest {
                self.pairs.remove(&oldest);
            }
        }
        let pair = self.pairs.entry(key.clone()).or_default();
        pair.last_asked = self.clock;
        pair
    }
}

static KNOWN: LazyLock<Mutex<KnownPairs>> = LazyLock::new(Mutex::default);

fn known() -> MutexGuard<'static, KnownPairs> {
    KNOWN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the projector takes beside the model, or why it cannot be had, by
/// the headers of their files. Only what was not judged before is set up.
pub fn projector_beside(model: &[HeaderFile], projector: &HeaderFile) -> Judgement {
    let key = PairKey {
        model: model.iter().map(digest_of).collect(),
        projector: digest_of(projector),
    };
    let asked_at = Instant::now();
    let being_judged = {
        let mut known = known();
        let pair = known.pair(&key);
        if let Some(judgement) = pair.answer(asked_at) {
            return judgement;
        }
        Arc::clone(&pair.being_judged)
    };
    if is_only_what_is_known() {
        return Err(ProjectorProblem::NotJudged(MeasureError::NotYet));
    }
    let _judging = being_judged.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(judgement) = known().pair(&key).answer(asked_at) {
        return judgement;
    }
    let (measurer, threads) = method();
    let question = ProjectorQuestion {
        model: model.to_vec(),
        projector: projector.clone(),
        threads,
    };
    let judgement = judge(measurer.as_ref(), question);
    known().pair(&key).judgement = Some((judgement.clone(), Instant::now()));
    judgement
}

fn judge(measurer: &dyn Measurer, question: ProjectorQuestion) -> Judgement {
    match measurer.set_up_projector(&question) {
        Ok(Ok(memory)) => Ok(memory),
        Ok(Err(ProjectorRefusal::Projector(reason))) => Err(ProjectorProblem::DoesNotOpen(reason)),
        // A model that only a card can hold: the projector is asked of by
        // itself, without what depends on the model.
        Ok(Err(ProjectorRefusal::Model)) if !question.model.is_empty() => judge(
            measurer,
            ProjectorQuestion {
                model: Vec::new(),
                ..question
            },
        ),
        Ok(Err(ProjectorRefusal::Model)) => Err(ProjectorProblem::NotJudged(MeasureError::Ended(
            "it spoke of a model that was not asked about".to_string(),
        ))),
        Err(MeasureError::Ended(how)) => Err(ProjectorProblem::DoesNotOpen(format!(
            "the runtime stopped while it set the projector up ({how})"
        ))),
        Err(error) => Err(ProjectorProblem::NotJudged(error)),
    }
}

#[cfg(test)]
#[path = "known_projectors_tests.rs"]
mod tests;

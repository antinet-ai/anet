//! The measurements of this process: who makes them, and those made before
//! (specs/0191, MSR-8 and MSR-11). They are kept in memory alone, since a
//! changed file could make the engine take too much of it.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, RwLock};
use std::thread::LocalKey;
use std::time::{Duration, Instant};

use anet_gguf::HeaderFile;
use anet_trust::Sha256Digest;

use super::{
    measure, set_up_projector, ContextPair, MeasureError, MeasuredModel, MeasuredPair, Measurement,
    ProjectorMemory, ProjectorQuestion, ProjectorRefusal, Question, WeightsMemory, WeightsPlace,
};

/// Models whose figures are kept; the one asked for longest ago goes first.
const MOST_MODELS: usize = 256;
/// How long a measurement that ended without an answer counts as one. A busy
/// machine may have been the cause, so it is tried again after that.
pub(super) const FAILURE_COUNTS_FOR: Duration = Duration::from_secs(60);

/// Whoever answers a question that was not answered before.
pub trait Measurer: Send + Sync {
    fn measure(&self, question: &Question) -> Result<Measurement, MeasureError>;

    /// What the runtime says of a projector, or why it could not be asked
    /// (specs/0203, PRJ-1). One that cannot ask says so, and the projector
    /// counts as not judged.
    fn set_up_projector(
        &self,
        _question: &ProjectorQuestion,
    ) -> Result<Result<ProjectorMemory, ProjectorRefusal>, MeasureError> {
        Err(MeasureError::Process(
            "this measurer judges no projector".to_string(),
        ))
    }

    /// Waits until a question that was refused for want of `bytes` can be
    /// asked again, at most for `longest`, and answers whether it can.
    fn wait_for_room(&self, _bytes: u64, _longest: Duration) -> bool {
        true
    }
}

/// Measures in this process: for a program that uses the engine as a
/// library and for a worker, whose end costs one load and no service.
struct InThisProcess;

impl Measurer for InThisProcess {
    fn measure(&self, question: &Question) -> Result<Measurement, MeasureError> {
        measure(question)
    }

    fn set_up_projector(
        &self,
        question: &ProjectorQuestion,
    ) -> Result<Result<ProjectorMemory, ProjectorRefusal>, MeasureError> {
        Ok(set_up_projector(question))
    }
}

/// How this process measures.
struct Method {
    measurer: Arc<dyn Measurer>,
    threads: u32,
}

static METHOD: LazyLock<RwLock<Method>> = LazyLock::new(|| {
    RwLock::new(Method {
        measurer: Arc::new(InThisProcess),
        threads: std::thread::available_parallelism()
            .ok()
            .and_then(|cores| u32::try_from(cores.get()).ok())
            .unwrap_or(1),
    })
});

/// Has every later question of this process answered by `measurer`, for
/// loads with up to `threads` threads.
pub fn measure_with(measurer: Arc<dyn Measurer>, threads: u32) {
    *METHOD.write().unwrap_or_else(PoisonError::into_inner) = Method { measurer, threads };
}

/// Who answers the questions of this process, and for how many threads.
pub(super) fn method() -> (Arc<dyn Measurer>, u32) {
    let method = METHOD.read().unwrap_or_else(PoisonError::into_inner);
    (Arc::clone(&method.measurer), method.threads)
}

/// Waits as the measurer of this process does.
pub fn wait_for_room(bytes: u64, longest: Duration) -> bool {
    method().0.wait_for_room(bytes, longest)
}

/// Has questions answered in this process, for loads with up to `threads`
/// threads.
pub fn measure_here(threads: u32) {
    measure_with(Arc::new(InThisProcess), threads);
}

thread_local! {
    static ONLY_WHAT_IS_KNOWN: Cell<bool> = const { Cell::new(false) };
}

/// Runs `ask`, in which a question that was not answered before is refused
/// with [`MeasureError::NotYet`] instead of being measured.
pub fn only_what_is_known<T>(ask: impl FnOnce() -> T) -> T {
    with_flag(&ONLY_WHAT_IS_KNOWN, ask)
}

pub(super) fn is_only_what_is_known() -> bool {
    ONLY_WHAT_IS_KNOWN.get()
}

thread_local! {
    static A_STORED_MODEL: Cell<bool> = const { Cell::new(false) };
}

/// Runs `ask`, whose questions are about a model that is signed and stored
/// here, and not about a header that somebody sent.
pub fn for_a_stored_model<T>(ask: impl FnOnce() -> T) -> T {
    with_flag(&A_STORED_MODEL, ask)
}

/// Whether the question that is being answered is one of those.
pub fn is_for_a_stored_model() -> bool {
    A_STORED_MODEL.get()
}

/// Runs `ask` with `flag` set, and puts back what it was.
fn with_flag<T>(flag: &'static LocalKey<Cell<bool>>, ask: impl FnOnce() -> T) -> T {
    struct Before(&'static LocalKey<Cell<bool>>, bool);
    impl Drop for Before {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    let _before = Before(flag, flag.replace(true));
    ask()
}

/// Held by every measurement for a card, whose driver takes some of the
/// card's memory while it runs.
static A_CARD_IS_ASKED: RwLock<()> = RwLock::new(());

/// Runs `look` while no measurement holds memory of a card.
pub(crate) fn between_measurements<T>(look: impl FnOnce() -> T) -> T {
    let _none_runs = A_CARD_IS_ASKED
        .write()
        .unwrap_or_else(PoisonError::into_inner);
    look()
}

/// The files of one or two models and where their weights go.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ModelKey {
    model: PlacedFiles,
    drafter: Option<PlacedFiles>,
    threads: u32,
}

type PlacedFiles = (Vec<([u8; 32], u64)>, WeightsPlace);

/// A file by its header and its size.
pub(super) fn digest_of(file: &HeaderFile) -> ([u8; 32], u64) {
    let digest = file.digest(|bytes| *Sha256Digest::of_bytes(bytes).as_bytes());
    (digest, file.file_bytes())
}

fn key_of(model: &MeasuredModel) -> PlacedFiles {
    (model.files.iter().map(digest_of).collect(), model.place)
}

/// What was asked for in vain.
#[derive(Clone)]
struct Failure {
    contexts: Vec<ContextPair>,
    error: MeasureError,
    at: Instant,
}

impl Failure {
    /// A refusal of the runtime stays one. Whoever asked before `at` waited
    /// for this very measurement, so it answers them whatever it was.
    fn answers(&self, contexts: &[ContextPair], asked_at: Instant) -> bool {
        let still_counts = match self.error {
            MeasureError::Refused { .. } => true,
            MeasureError::NoRoom { .. } => false,
            _ => self.at.elapsed() < FAILURE_COUNTS_FOR,
        };
        self.contexts == contexts && (still_counts || asked_at < self.at)
    }
}

#[derive(Clone, Default)]
struct KnownModel {
    weights: Option<WeightsMemory>,
    drafter_weights: Option<WeightsMemory>,
    contexts: HashMap<ContextPair, MeasuredPair>,
    /// Held while the model is measured, so that two who ask the same at
    /// once do not both measure it.
    being_measured: Arc<Mutex<()>>,
    failure: Option<Failure>,
    last_asked: u64,
}

impl KnownModel {
    /// The first answer stays, so that every plan of this process reckons
    /// with one figure.
    fn add(&mut self, question: &Question, answer: &Measurement) {
        self.weights.get_or_insert(answer.weights);
        if let Some(weights) = answer.drafter_weights {
            self.drafter_weights.get_or_insert(weights);
        }
        for (pair, measured) in question.contexts.iter().zip(&answer.contexts) {
            self.contexts.entry(*pair).or_insert(*measured);
        }
    }

    /// What is known of `contexts`, as far as it answers who asked at
    /// `asked_at`.
    fn outcome(
        &self,
        contexts: &[ContextPair],
        asked_at: Instant,
    ) -> Option<Result<Measurement, MeasureError>> {
        self.answer(contexts).map(Ok).or_else(|| {
            let failure = self.failure.as_ref()?;
            failure
                .answers(&self.missing(contexts), asked_at)
                .then(|| Err(failure.error.clone()))
        })
    }

    fn missing(&self, contexts: &[ContextPair]) -> Vec<ContextPair> {
        let mut missing: Vec<ContextPair> = Vec::new();
        for pair in contexts {
            if !self.contexts.contains_key(pair) && !missing.contains(pair) {
                missing.push(*pair);
            }
        }
        missing
    }

    fn answer(&self, contexts: &[ContextPair]) -> Option<Measurement> {
        Some(Measurement {
            weights: self.weights?,
            drafter_weights: self.drafter_weights,
            contexts: contexts
                .iter()
                .map(|pair| self.contexts.get(pair).copied())
                .collect::<Option<Vec<_>>>()?,
        })
    }
}

#[derive(Default)]
struct Known {
    models: HashMap<ModelKey, KnownModel>,
    clock: u64,
}

impl Known {
    fn model(&mut self, key: &ModelKey) -> &mut KnownModel {
        self.clock += 1;
        if !self.models.contains_key(key) && self.models.len() >= MOST_MODELS {
            let oldest = self
                .models
                .iter()
                .min_by_key(|(_, model)| model.last_asked)
                .map(|(key, _)| key.clone());
            if let Some(oldest) = oldest {
                self.models.remove(&oldest);
            }
        }
        let model = self.models.entry(key.clone()).or_default();
        model.last_asked = self.clock;
        model
    }
}

static KNOWN: LazyLock<Mutex<Known>> = LazyLock::new(Mutex::default);

fn known() -> std::sync::MutexGuard<'static, Known> {
    KNOWN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the contexts of `model` take, each beside the drafter's where a
/// pair names one. Only what was not measured before is measured.
pub fn measured(
    model: &MeasuredModel,
    drafter: Option<&MeasuredModel>,
    contexts: &[ContextPair],
) -> Result<Measurement, MeasureError> {
    let (measurer, threads) = method();
    let key = ModelKey {
        model: key_of(model),
        drafter: drafter.map(key_of),
        threads,
    };
    let asked_at = Instant::now();
    let being_measured = {
        let mut known = known();
        let model = known.model(&key);
        if let Some(outcome) = model.outcome(contexts, asked_at) {
            return outcome;
        }
        Arc::clone(&model.being_measured)
    };
    if is_only_what_is_known() {
        return Err(MeasureError::NotYet);
    }
    let _measuring = being_measured
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let missing = {
        let mut known = known();
        let model = known.model(&key);
        if let Some(outcome) = model.outcome(contexts, asked_at) {
            return outcome;
        }
        model.missing(contexts)
    };
    let question = Question {
        model: model.clone(),
        drafter: drafter.cloned(),
        contexts: missing,
        threads,
    };
    let _on_a_card = matches!(model.place, WeightsPlace::Gpu { .. }).then(|| {
        A_CARD_IS_ASKED
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    });
    let answer = measurer.measure(&question).and_then(|answer| {
        if answer.contexts.len() == question.contexts.len() {
            return Ok(answer);
        }
        Err(MeasureError::Ended(format!(
            "{} contexts were asked for and {} answered",
            question.contexts.len(),
            answer.contexts.len()
        )))
    });
    let mut known = known();
    let model = known.model(&key);
    match answer {
        Ok(answer) => model.add(&question, &answer),
        Err(error) => {
            model.failure = Some(Failure {
                contexts: question.contexts,
                error: error.clone(),
                at: Instant::now(),
            });
            return Err(error);
        }
    }
    model.answer(contexts).ok_or(MeasureError::NoContext)
}

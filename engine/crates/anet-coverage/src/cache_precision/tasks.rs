//! Generated tasks answered greedily at both precisions (specs/0173,
//! Measurement B). A document is read once at each precision and its state
//! used again for each of its questions. The run stops after full
//! precision where that alone answers too few or too many items right to
//! show a loss, and continues where an interrupted run ended.

use super::items::{Document, Task};
use super::seeded::SeededNumbers;
use super::texts::{TextFile, Texts, share_of, shuffled};
use super::{code, reasoning, retrieval};
use crate::speed::site_error;
use crate::{CoverageError, error_kind};
use anet_explain::chat::{CompletionRequest, Message};
use anet_explain::engine_loop::{EngineSettings, ModelEngine, RequestClass};
use anet_explain::llm::Model;
use anet_explain::memory::CacheChoice;
use anet_explain::memory::precision::{CachePrecision, PrecisionReason};
use anet_explain::sampler_config::{SampleStep, SamplerConfig};
use anet_explain::shared_steps::SharedStepContext;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

const TEST_SEED: u64 = 0x0173_0001;
/// The pilot asks about documents of its own.
const PILOT_SEED: u64 = 0x0173_0002;
const QUESTIONS_OF_A_DOCUMENT: usize = 15;
const DOCUMENTS_BY_LENGTH: [(usize, u32); 3] = [(20, 8_192), (12, 16_384), (8, 32_768)];
const REASONING_PROBLEMS: usize = 600;
const TRIES_FOR_A_SOURCE: u64 = 20;
/// Room for a question beside the document and the answer.
const QUESTION_TOKENS: u32 = 1_024;
const SHORT_ANSWER_TOKENS: u32 = 1_024;
const REASONING_ANSWER_TOKENS: u32 = 6_144;
const STORED_PREFIXES: u32 = 2;
/// Full precision outside this share of right answers shows no loss.
pub(super) const VALID_SHARE: std::ops::RangeInclusive<f64> = 0.2..=0.95;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct TaskSettings {
    /// Set on full precision alone: false leads beside each fact, or steps
    /// of a problem.
    pub(super) difficulty: usize,
    pub(super) is_pilot: bool,
    /// Fewer documents than the test has, for a trial.
    pub(super) documents: Option<usize>,
}

impl TaskSettings {
    /// Neither a pilot nor a trial, so its result counts.
    pub(super) fn is_whole_test(self) -> bool {
        !self.is_pilot && self.documents.is_none()
    }
}

/// The answers to one document's questions: right or wrong, in order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct DocumentResult {
    pub(super) tokens: u32,
    pub(super) full: Vec<bool>,
    pub(super) eight_bit: Option<Vec<bool>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct TaskResult {
    pub(super) task: Task,
    pub(super) settings: TaskSettings,
    /// `None` until full precision has answered every item.
    pub(super) is_valid: Option<bool>,
    pub(super) documents: Vec<DocumentResult>,
}

/// What a pilot may say: how often the precisions differ, and not which of
/// them was right.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(super) struct PilotResult {
    pub(super) task: Task,
    pub(super) difficulty: usize,
    pub(super) items: usize,
    pub(super) changed_between_right_and_wrong: usize,
}

impl TaskResult {
    pub(super) fn new(task: Task, settings: TaskSettings) -> Self {
        Self {
            task,
            settings,
            is_valid: None,
            documents: Vec::new(),
        }
    }

    pub(super) fn is_complete(&self) -> bool {
        match self.is_valid {
            Some(true) => self
                .documents
                .iter()
                .all(|document| document.eight_bit.is_some()),
            Some(false) => true,
            None => false,
        }
    }

    pub(super) fn full_share(&self) -> f64 {
        share_of_right(self.documents.iter().flat_map(|document| &document.full))
    }

    pub(super) fn pilot(&self) -> PilotResult {
        let pairs: Vec<(bool, bool)> = self
            .documents
            .iter()
            .filter_map(|document| Some((&document.full, document.eight_bit.as_ref()?)))
            .flat_map(|(full, eight_bit)| full.iter().copied().zip(eight_bit.iter().copied()))
            .collect();
        PilotResult {
            task: self.task,
            difficulty: self.settings.difficulty,
            items: pairs.len(),
            changed_between_right_and_wrong: pairs
                .iter()
                .filter(|(full, eight_bit)| full != eight_bit)
                .count(),
        }
    }
}

fn share_of_right<'answers>(answers: impl Iterator<Item = &'answers bool>) -> f64 {
    let (mut right, mut all) = (0u32, 0u32);
    for answer in answers {
        right += u32::from(*answer);
        all += 1;
    }
    f64::from(right) / f64::from(all)
}

/// Runs what `result` still misses and calls `keep` after each document.
pub(super) fn measure(
    model: &Arc<Model>,
    texts: &Texts,
    result: &mut TaskResult,
    mut keep: impl FnMut(&TaskResult) -> Result<(), CoverageError>,
) -> Result<(), CoverageError> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|error| site_error("runtime", error))?;
    let reader = super::text_reader(model)?;
    let documents = documents_of(&reader, texts, result.task, result.settings)?;
    drop(reader);
    let context_cells = context_cells(result.task, &documents);
    if context_cells > model.max_ctx() {
        return Err(CoverageError::Usage(format!(
            "the task needs a context of {context_cells} tokens and the model has {}",
            model.max_ctx()
        )));
    }
    if result.documents.len() < documents.len() {
        let engine = start_engine(model, context_cells, CachePrecision::Full)?;
        for (tokens, document) in &documents[result.documents.len()..] {
            let full = runtime.block_on(answers(&engine, result.task, document))?;
            result.documents.push(DocumentResult {
                tokens: *tokens,
                full,
                eight_bit: None,
            });
            keep(result)?;
            report(
                result,
                "full precision",
                result.documents.len(),
                documents.len(),
            );
        }
    }
    let share = result.full_share();
    // A pilot may not say how many were right, so it runs in any case.
    let is_valid = result.settings.is_pilot || VALID_SHARE.contains(&share);
    result.is_valid = Some(is_valid);
    keep(result)?;
    if !is_valid {
        eprintln!(
            "anet-coverage: full precision answers {:.1}% right, which shows no loss",
            share * 100.0
        );
        return Ok(());
    }
    if result.is_complete() {
        return Ok(());
    }
    let engine = start_engine(model, context_cells, CachePrecision::EightBit)?;
    for (index, (_, document)) in documents.iter().enumerate() {
        if result.documents[index].eight_bit.is_some() {
            continue;
        }
        let eight_bit = runtime.block_on(answers(&engine, result.task, document))?;
        result.documents[index].eight_bit = Some(eight_bit);
        keep(result)?;
        report(result, "eight bits", index + 1, documents.len());
    }
    Ok(())
}

fn report(result: &TaskResult, precision: &str, done: usize, all: usize) {
    eprintln!(
        "anet-coverage: {} at {precision}: {done} of {all} documents",
        result.task.name()
    );
}

fn context_cells(task: Task, documents: &[(u32, Document)]) -> u32 {
    let longest = documents.iter().map(|(tokens, _)| *tokens).max();
    longest.unwrap_or_default() + QUESTION_TOKENS + answer_tokens(task)
}

fn answer_tokens(task: Task) -> u32 {
    match task {
        Task::Retrieval | Task::Code => SHORT_ANSWER_TOKENS,
        Task::Reasoning => REASONING_ANSWER_TOKENS,
    }
}

/// An engine that answers one request at a time, with its cache at
/// `precision`.
pub(super) fn start_engine(
    model: &Arc<Model>,
    context_cells: u32,
    precision: CachePrecision,
) -> Result<ModelEngine, CoverageError> {
    let cache = match precision {
        CachePrecision::Full => CacheChoice::FULL,
        CachePrecision::EightBit => CacheChoice::eight_bit(PrecisionReason::Setting),
    };
    let engine = ModelEngine::start(
        Arc::clone(model),
        EngineSettings {
            context_cells,
            sequence_count: NonZeroU32::MIN,
            stored_prefixes: STORED_PREFIXES,
            prefix_store_bytes: crate::WIDE_BUDGET / 4,
            max_waiting: 4,
            waiting_limit: Duration::from_secs(30),
            output_reserve_cells: SHORT_ANSWER_TOKENS,
            prompt_chunk_beside_answers: 256,
            max_draft_tokens: 0,
            cache,
            completion_only: false,
        },
    )
    .map_err(|error| site_error("engine", error_kind(&error)))?;
    let made = engine.cache().precision;
    if made != precision {
        return Err(site_error(
            "engine",
            format!("the cache was made in {} precision", made.as_str()),
        ));
    }
    Ok(engine)
}

/// The documents of a task with their lengths in tokens, the same for the
/// same model, texts and settings.
fn documents_of(
    reader: &SharedStepContext<'_>,
    texts: &Texts,
    task: Task,
    settings: TaskSettings,
) -> Result<Vec<(u32, Document)>, CoverageError> {
    let seed_of = |number| seed_of(settings.is_pilot, task, number);
    if task == Task::Reasoning {
        let count = settings.documents.unwrap_or(REASONING_PROBLEMS);
        return Ok((0..count)
            .map(|number| {
                let mut numbers = SeededNumbers::new(seed_of(number));
                (
                    0,
                    reasoning::problem(number, settings.difficulty, &mut numbers),
                )
            })
            .collect());
    }
    let lengths = DOCUMENTS_BY_LENGTH
        .iter()
        .flat_map(|(count, tokens)| std::iter::repeat_n(*tokens, *count));
    let lengths: Vec<u32> = match settings.documents {
        Some(count) => lengths.take(count).collect(),
        None => lengths.collect(),
    };
    let mut documents = Vec::with_capacity(lengths.len());
    let prose: Vec<&TextFile> = texts.prose.iter().collect();
    let mut code = share_of(&texts.code, settings.is_pilot);
    for (number, tokens) in lengths.into_iter().enumerate() {
        let first_item = number * QUESTIONS_OF_A_DOCUMENT;
        let document = match task {
            Task::Retrieval => {
                let (prose, _) = text_of(reader, &prose, tokens, seed_of(number))?;
                retrieval::hide_facts(
                    &prose,
                    first_item,
                    QUESTIONS_OF_A_DOCUMENT,
                    settings.difficulty,
                    &mut SeededNumbers::new(seed_of(number)),
                )
            }
            Task::Code => code_document(reader, &mut code, tokens, first_item, seed_of(number))?,
            Task::Reasoning => return Err(site_error("documents", "a problem has no document")),
        };
        let tokens = token_count(reader, &document.text)?;
        documents.push((tokens, document));
    }
    Ok(documents)
}

fn seed_of(is_pilot: bool, task: Task, number: usize) -> u64 {
    let seed = if is_pilot { PILOT_SEED } else { TEST_SEED };
    seed ^ ((number as u64 + 1) << 32) ^ ((task as u64) << 24)
}

/// The seed of a further choice of files, in bits that tell neither a pilot
/// from the test nor one document from another.
fn seed_of_attempt(seed: u64, attempt: u64) -> u64 {
    seed ^ (attempt << 16)
}

/// A bundle of source files that holds enough of every kind of question;
/// where the first choice of files does not, the next is tried. Its files
/// are taken out of `files`, so no other bundle can ask the same questions.
fn code_document(
    reader: &SharedStepContext<'_>,
    files: &mut Vec<&TextFile>,
    tokens: u32,
    first_item: usize,
    seed: u64,
) -> Result<Document, CoverageError> {
    for attempt in 0..TRIES_FOR_A_SOURCE {
        let seed = seed_of_attempt(seed, attempt);
        let (source, read) = text_of(reader, files, tokens, seed)?;
        let mut numbers = SeededNumbers::new(seed);
        if let Some(document) =
            code::ask_about(&source, first_item, QUESTIONS_OF_A_DOCUMENT, &mut numbers)
        {
            files.retain(|file| !read.contains(&file.name.as_str()));
            return Ok(document);
        }
    }
    Err(site_error(
        "documents",
        "no choice of source files held enough questions",
    ))
}

fn token_count(reader: &SharedStepContext<'_>, text: &str) -> Result<u32, CoverageError> {
    let tokens = reader
        .tokens_of_text(text)
        .map_err(|error| site_error("read a text", error))?;
    u32::try_from(tokens.len()).map_err(|error| site_error("read a text", error))
}

/// Whole lines of files in a seeded order, up to `tokens` tokens, and the
/// names of these files.
fn text_of<'texts>(
    reader: &SharedStepContext<'_>,
    files: &[&'texts TextFile],
    tokens: u32,
    seed: u64,
) -> Result<(String, Vec<&'texts str>), CoverageError> {
    let mut text = String::new();
    let mut read = 0;
    let mut names = Vec::new();
    for file in shuffled(files.iter().copied(), seed) {
        names.push(file.name.as_str());
        for part in file.text.split_inclusive("\n\n") {
            let part_tokens = token_count(reader, part)?;
            if read + part_tokens > tokens {
                return Ok((text, names));
            }
            text.push_str(part);
            read += part_tokens;
        }
        text.push_str("\n\n");
    }
    Err(CoverageError::Usage(format!(
        "the texts hold less than {tokens} tokens"
    )))
}

async fn answers(
    engine: &ModelEngine,
    task: Task,
    document: &Document,
) -> Result<Vec<bool>, CoverageError> {
    let history = if document.text.is_empty() {
        Vec::new()
    } else {
        vec![
            Message::new_user(format!(
                "Read this text. I will ask about it afterwards.\n\n{}",
                document.text
            )),
            Message::new_assistant("I have read it. What do you want to know?".to_string()),
        ]
    };
    let mut results = Vec::with_capacity(document.questions.len());
    for question in &document.questions {
        let answer = answer(engine, task, history.clone(), question.text.clone()).await?;
        results.push(question.expected.is_met_by(&answer));
    }
    Ok(results)
}

async fn answer(
    engine: &ModelEngine,
    task: Task,
    history: Vec<Message>,
    user_message: String,
) -> Result<String, CoverageError> {
    let template_variables =
        (task != Task::Reasoning).then(|| HashMap::from([("enable_thinking".to_string(), false)]));
    let request = CompletionRequest {
        system_prompt: None,
        history,
        user_message,
        tools: None,
        media: Vec::new(),
        sampler_config: SamplerConfig::new().sample(SampleStep::Greedy),
        max_response_tokens: NonZeroU32::new(answer_tokens(task)),
        template_variables,
        fresh_context: false,
        refuse_without_room_for: NonZeroU32::new(SHORT_ANSWER_TOKENS),
        owner: "coverage".to_string(),
    };
    let mut completion = engine.complete(request, RequestClass::Exact).completion;
    (&mut completion.started)
        .await
        .map_err(|_| site_error("completion", "the engine went away"))?
        .map_err(|error| site_error("completion", error_kind(&error)))?;
    completion
        .stream
        .completed()
        .await
        .map_err(|error| site_error("completion", error))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn no_two_documents_are_made_from_one_seed() {
        let mut seeds = HashSet::new();
        for is_pilot in [true, false] {
            for task in Task::ALL {
                for number in 0..REASONING_PROBLEMS {
                    for attempt in 0..TRIES_FOR_A_SOURCE {
                        let seed = seed_of_attempt(seed_of(is_pilot, task, number), attempt);
                        assert!(seeds.insert(seed), "{is_pilot} {task:?} {number} {attempt}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_pilot_counts_only_the_answers_that_changed() {
        let settings = TaskSettings {
            difficulty: 1,
            is_pilot: true,
            documents: None,
        };
        let mut result = TaskResult::new(Task::Code, settings);
        assert!(!result.is_complete());
        result.is_valid = Some(true);
        result.documents = vec![
            DocumentResult {
                tokens: 1,
                full: vec![true, true, false],
                eight_bit: Some(vec![true, false, true]),
            },
            DocumentResult {
                tokens: 1,
                full: vec![true],
                eight_bit: None,
            },
        ];
        assert!(!result.is_complete());
        let pilot = result.pilot();
        assert_eq!((pilot.items, pilot.changed_between_right_and_wrong), (3, 2));
    }
}

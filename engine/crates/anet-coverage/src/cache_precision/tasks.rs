//! Generated tasks answered greedily at both precisions (specs/0173,
//! Measurement B). A document is read once at each precision and its state
//! used again for each of its questions. The run stops after full
//! precision where that alone answers too few or too many items right to
//! show a loss, and continues where an interrupted run ended.

use super::answers::{Answer, answers, ensure_askable, start_engine};
use super::documents::{Run, documents_of};
use super::items::{Document, Task};
use super::settings::{TaskSettings, Thinking};
use super::texts::Texts;
use crate::CoverageError;
use crate::speed::site_error;
use anet_explain::engine_loop::ModelEngine;
use anet_explain::llm::Model;
use anet_explain::memory::precision::CachePrecision;
use anet_explain::shared_steps::SharedStepContext;
use anet_explain::template_clock::RenderingTime;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Room for a question and the template's words beside the document and the
/// answer.
const QUESTION_TOKENS: u32 = 1_024;
/// The most a task's context may have, and what a load on a card is planned
/// for, so that every part of the measurement places the weights alike:
/// the longest document with its question, its longest answer and a margin
/// for texts that count a little more in one piece.
pub(super) const MOST_CONTEXT_CELLS: u32 = 32_768 + 4_096;
/// Full precision outside this share of right answers shows no loss.
pub(super) const VALID_SHARE: std::ops::RangeInclusive<f64> = 0.2..=0.95;

/// The answers to one document's questions: right or wrong, in order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct DocumentResult {
    pub(super) tokens: u32,
    pub(super) full: Vec<bool>,
    /// The tokens of each answer at full precision, its thinking included.
    pub(super) full_tokens: Vec<u32>,
    /// Answers that broke the model's own format, which count as wrong.
    pub(super) full_unreadable: usize,
    pub(super) eight_bit: Option<Vec<bool>>,
    pub(super) eight_bit_unreadable: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct TaskResult {
    pub(super) task: Task,
    pub(super) settings: TaskSettings,
    /// Of the plan a test took its settings from; a trial has none.
    pub(super) plan_sha256: Option<String>,
    /// Whether full precision answered enough and not too much of the
    /// first documents right, `None` until it has answered them all.
    pub(super) is_valid: Option<bool>,
    pub(super) documents: Vec<DocumentResult>,
}

impl TaskResult {
    pub(super) fn new(task: Task, settings: TaskSettings) -> Self {
        Self {
            task,
            settings,
            plan_sha256: None,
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

    pub(super) fn has_eight_bit_answers(&self) -> bool {
        self.documents
            .iter()
            .any(|document| document.eight_bit.is_some())
    }

    pub(super) fn full_share(&self) -> f64 {
        share_of_right(self.documents.iter().flat_map(|document| &document.full))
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

/// The cells a task's context has.
fn context_cells(settings: TaskSettings, documents: &[(u32, Document)]) -> u32 {
    let longest = documents.iter().map(|(tokens, _)| *tokens).max();
    longest.unwrap_or_default() + QUESTION_TOKENS + settings.longest_answer
}

/// The documents of one run with the engine that answers about them.
struct Prepared {
    runtime: tokio::runtime::Runtime,
    documents: Vec<(u32, Document)>,
    context_cells: u32,
}

impl Prepared {
    fn of(
        model: &Arc<Model>,
        texts: &Texts,
        task: Task,
        settings: TaskSettings,
        run: Run,
    ) -> Result<Self, CoverageError> {
        let reader = super::text_reader(model)?;
        if settings.thinking == Thinking::ClosedBlock && !has_thinking_marker(&reader)? {
            return Err(site_error(
                "settings",
                "the model has no token that opens a thinking block, so none can be closed",
            ));
        }
        let documents = documents_of(&reader, texts, task, settings, run)?;
        let context_cells = context_cells(settings, &documents);
        let most = model.max_ctx().min(MOST_CONTEXT_CELLS);
        if context_cells > most {
            return Err(CoverageError::Usage(format!(
                "the task needs a context of {context_cells} tokens and {most} is the most"
            )));
        }
        Ok(Self {
            runtime: tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .map_err(|error| site_error("runtime", error))?,
            documents,
            context_cells,
        })
    }

    /// An engine that is known to take every question.
    fn engine(
        &self,
        model: &Arc<Model>,
        settings: TaskSettings,
        precision: CachePrecision,
        time: RenderingTime,
    ) -> Result<ModelEngine, CoverageError> {
        let engine = start_engine(
            model,
            self.context_cells,
            settings.longest_answer,
            precision,
            time,
        )?;
        for (_, document) in &self.documents {
            self.runtime.block_on(ensure_askable(
                &engine,
                settings,
                self.context_cells,
                document,
            ))?;
        }
        Ok(engine)
    }
}

/// Whether the vocabulary has the opening of a thinking block as one token.
fn has_thinking_marker(reader: &SharedStepContext<'_>) -> Result<bool, CoverageError> {
    let count = |text| {
        reader
            .tokens_of_text(text)
            .map(|tokens| tokens.len())
            .map_err(|error| site_error("read a marker", error))
    };
    Ok(count("<think>")? == count("")? + 1)
}

/// Makes the documents of a run and has the engine count every question,
/// without an answer to any.
pub(super) fn check(
    model: &Arc<Model>,
    texts: &Texts,
    task: Task,
    settings: TaskSettings,
    run: Run,
    time: RenderingTime,
) -> Result<(), CoverageError> {
    let prepared = Prepared::of(model, texts, task, settings, run)?;
    prepared.engine(model, settings, CachePrecision::Full, time)?;
    let lengths: Vec<String> = prepared
        .documents
        .iter()
        .map(|(tokens, _)| tokens.to_string())
        .collect();
    eprintln!(
        "anet-coverage: {run:?} of {} with {settings:?}: every question can be asked in {} cells; tokens of the documents: {}",
        task.name(),
        prepared.context_cells,
        lengths.join(" ")
    );
    Ok(())
}

/// Runs what `result` still misses and calls `keep` after each document.
pub(super) fn measure(
    model: &Arc<Model>,
    texts: &Texts,
    run: Run,
    time: RenderingTime,
    result: &mut TaskResult,
    mut keep: impl FnMut(&TaskResult) -> Result<(), CoverageError>,
) -> Result<(), CoverageError> {
    let settings = result.settings;
    let prepared = Prepared::of(model, texts, result.task, settings, run)?;
    let documents = &prepared.documents;
    if result.documents.len() < documents.len() {
        let engine = prepared.engine(model, settings, CachePrecision::Full, time)?;
        for (tokens, document) in &documents[result.documents.len()..] {
            let answers = prepared
                .runtime
                .block_on(answers(&engine, settings, *tokens, document))?;
            if run == Run::Trial {
                for (question, answer) in document.questions.iter().zip(&answers) {
                    eprintln!("{}", answer.told_for(question));
                }
            }
            result.documents.push(DocumentResult {
                tokens: *tokens,
                full: right_or_wrong(&answers),
                full_tokens: answers.iter().map(|answer| answer.tokens).collect(),
                full_unreadable: unreadable(&answers),
                eight_bit: None,
                eight_bit_unreadable: 0,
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
    // Added documents do not decide it anew: eight-bit answers exist by
    // then.
    let is_valid = match result.is_valid {
        Some(is_valid) => is_valid,
        None => {
            let share = result.full_share();
            eprintln!(
                "anet-coverage: full precision answers {:.1}% of {} at difficulty {} right",
                share * 100.0,
                result.task.name(),
                settings.difficulty
            );
            VALID_SHARE.contains(&share)
        }
    };
    result.is_valid = Some(is_valid);
    keep(result)?;
    if run == Run::Trial || !is_valid || result.is_complete() {
        return Ok(());
    }
    let engine = prepared.engine(model, settings, CachePrecision::EightBit, time)?;
    for (index, (tokens, document)) in documents.iter().enumerate() {
        if result.documents[index].eight_bit.is_some() {
            continue;
        }
        let answers = prepared
            .runtime
            .block_on(answers(&engine, settings, *tokens, document))?;
        result.documents[index].eight_bit_unreadable = unreadable(&answers);
        result.documents[index].eight_bit = Some(right_or_wrong(&answers));
        keep(result)?;
        report(result, "eight bits", index + 1, documents.len());
    }
    Ok(())
}

fn right_or_wrong(answers: &[Answer]) -> Vec<bool> {
    answers.iter().map(|answer| answer.is_right).collect()
}

fn unreadable(answers: &[Answer]) -> usize {
    answers.iter().filter(|answer| answer.is_unreadable).count()
}

fn report(result: &TaskResult, precision: &str, done: usize, all: usize) {
    eprintln!(
        "anet-coverage: {} at {precision}: {done} of {all} documents",
        result.task.name()
    );
}

#[cfg(test)]
mod tests {
    use super::super::settings::Thinking;
    use super::*;

    #[test]
    fn a_test_is_complete_once_every_valid_document_has_both_answers() {
        let settings = TaskSettings {
            difficulty: 1,
            longest_answer: 128,
            thinking: Thinking::Off,
        };
        let mut result = TaskResult::new(Task::Code, settings);
        assert!(!result.is_complete());
        let document = |eight_bit| DocumentResult {
            tokens: 1,
            full: vec![true, false],
            full_tokens: vec![1, 1],
            full_unreadable: 0,
            eight_bit,
            eight_bit_unreadable: 0,
        };
        result.is_valid = Some(true);
        result.documents = vec![document(Some(vec![true, true])), document(None)];
        assert!(!result.is_complete() && result.has_eight_bit_answers());
        result.is_valid = Some(false);
        assert!(result.is_complete());
        assert_eq!(result.full_share(), 0.5);
    }
}

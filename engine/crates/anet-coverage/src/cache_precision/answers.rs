//! Asks a model the questions of a document, one at a time, with its cache
//! at one precision (specs/0173, Measurement B).

use super::items::{Document, Question};
use super::settings::{TaskSettings, Thinking};
use crate::speed::site_error;
use crate::{CoverageError, error_kind};
use anet_explain::chat::{AnswerPiece, CompletionRequest, Message, TokenStreamAsync};
use anet_explain::engine_loop::{EngineSettings, ModelEngine, RequestClass};
use anet_explain::errors::{CompletionError, GenerationFailure};
use anet_explain::llm::{FlashAttention, Model};
use anet_explain::memory::precision::{AttentionKind, CachePrecision, ModelKind, PrecisionReason};
use anet_explain::memory::{CacheChoice, ContextLayout, context_memory};
use anet_explain::sampler_config::SamplerConfig;
use anet_explain::template_clock::RenderingTime;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The questions of a document that may still read a part of it: the first
/// reads it, and at the second some models only find where the two part.
const QUESTIONS_THAT_MAY_READ: usize = 2;
/// The share of a document, in hundredths, that every later question takes
/// from its stored state.
const LEAST_REUSED: u64 = 95;
/// A dense model goes on from any place of a stored state, so the last one
/// serves; others need the state that ends where the document does as well.
const STATES_OF_A_DENSE_MODEL: u32 = 1;
const STATES_OF_OTHER_MODELS: u32 = 3;
const OWNER: &str = "coverage";

/// An engine that answers one request at a time, with its cache at
/// `precision` and every prompt written at `time`.
pub(super) fn start_engine(
    model: &Arc<Model>,
    context_cells: u32,
    longest_answer: u32,
    precision: CachePrecision,
    time: RenderingTime,
) -> Result<ModelEngine, CoverageError> {
    let cache = match precision {
        CachePrecision::Full => CacheChoice::FULL,
        CachePrecision::EightBit => CacheChoice::eight_bit(PrecisionReason::Setting),
    };
    let states = if ModelKind::of(model.shape(), false).attention == AttentionKind::Dense {
        STATES_OF_A_DENSE_MODEL
    } else {
        STATES_OF_OTHER_MODELS
    };
    let layout = ContextLayout {
        precision,
        ..ContextLayout::chat(context_cells, NonZeroU32::MIN, FlashAttention::On)
    };
    let context = context_memory(model.shape(), &layout)
        .map_err(|error| site_error("memory of a stored state", error))?;
    let engine = ModelEngine::start_at(
        Arc::clone(model),
        EngineSettings {
            context_cells,
            sequence_count: NonZeroU32::MIN,
            stored_prefixes: states,
            prefix_store_bytes: u64::from(states) * (context.kv + context.recurrent),
            max_waiting: 4,
            waiting_limit: Duration::from_secs(30),
            output_reserve_cells: longest_answer,
            prompt_chunk_beside_answers: 256,
            max_draft_tokens: 0,
            cache,
            completion_only: false,
        },
        time,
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

pub(super) struct Answer {
    pub(super) is_right: bool,
    /// The model broke its own answer format, so no text could be read out
    /// of it; it counts as wrong at either precision.
    pub(super) is_unreadable: bool,
    text: String,
    /// Its thinking included.
    pub(super) tokens: u32,
    prompt_tokens: u32,
    /// Prompt tokens that were not read again.
    cached_tokens: u32,
    seconds_until_first_token: f64,
    seconds: f64,
}

impl Answer {
    pub(super) fn told_for(&self, question: &Question) -> String {
        format!(
            "trial: right={} unreadable={} tokens={} prompt={} cached={} first={:.1}s all={:.1}s question={:?} answer={:?}",
            self.is_right,
            self.is_unreadable,
            self.tokens,
            self.prompt_tokens,
            self.cached_tokens,
            self.seconds_until_first_token,
            self.seconds,
            question.text,
            self.text
        )
    }
}

/// The conversation every question about `document` goes on from.
fn history_of(document: &Document) -> Vec<Message> {
    if document.text.is_empty() {
        return Vec::new();
    }
    vec![
        Message::new_user(format!(
            "Read this text. I will ask about it afterwards.\n\n{}",
            document.text
        )),
        Message::new_assistant("I have read it. What do you want to know?".to_string()),
    ]
}

/// The question as the model reads it. A model that goes on from a stored
/// state only at its end needs one that ends where the questions part. A
/// letter for each lets them all part at one place, so that no state is stored
/// for a longer start that kinds of questions have in common.
fn asked(document: &Document, number: usize, question: &Question) -> Result<String, CoverageError> {
    if document.text.is_empty() {
        return Ok(question.text.clone());
    }
    let letter = ('A'..='Z').nth(number).ok_or_else(|| {
        site_error(
            "questions",
            format!("there is no letter for question {}", number + 1),
        )
    })?;
    Ok(format!("Question {letter}: {}", question.text))
}

fn request_for(
    settings: TaskSettings,
    history: Vec<Message>,
    user_message: String,
) -> CompletionRequest {
    let sampler_config = SamplerConfig::greedy();
    let (sampler_config, template_variables) = match settings.thinking {
        Thinking::Template => (sampler_config, None),
        Thinking::Off => (
            sampler_config,
            Some(HashMap::from([("enable_thinking".to_string(), false)])),
        ),
        Thinking::ClosedBlock => (sampler_config.with_thinking_budget(0), None),
    };
    CompletionRequest {
        system_prompt: None,
        history,
        user_message,
        tools: None,
        media: Vec::new(),
        sampler_config,
        max_response_tokens: NonZeroU32::new(settings.longest_answer),
        template_variables,
        fresh_context: false,
        refuse_without_room_for: NonZeroU32::new(settings.longest_answer),
        owner: OWNER.to_string(),
    }
}

/// Whether the engine takes every question about `document` and has room
/// for its longest answer, told before any of them is answered.
pub(super) async fn ensure_askable(
    engine: &ModelEngine,
    settings: TaskSettings,
    context_cells: u32,
    document: &Document,
) -> Result<(), CoverageError> {
    let mut document_tokens = 0;
    for (number, question) in document.questions.iter().enumerate() {
        // The document is the same for all of them and is read once.
        let history = if number == 0 {
            history_of(document)
        } else {
            Vec::new()
        };
        let tokens = engine
            .count(request_for(
                settings,
                history,
                asked(document, number, question)?,
            ))
            .await
            .map_err(|_| site_error("count", "the engine went away"))?
            .map_err(|error| site_error("count", error_kind(&error)))?;
        let needed = document_tokens + tokens + settings.longest_answer as usize;
        if needed > context_cells as usize {
            return Err(site_error(
                "count",
                format!(
                    "a question needs {needed} tokens of context and there are {context_cells}"
                ),
            ));
        }
        if number == 0 {
            document_tokens = tokens;
        }
    }
    Ok(())
}

/// Whether so much of a document came from its stored state that it was
/// not read again.
fn is_reused(cached_tokens: u32, document_tokens: u32) -> bool {
    u64::from(cached_tokens) * 100 >= u64::from(document_tokens) * LEAST_REUSED
}

pub(super) async fn answers(
    engine: &ModelEngine,
    settings: TaskSettings,
    document_tokens: u32,
    document: &Document,
) -> Result<Vec<Answer>, CoverageError> {
    // A short start in common with the last document would be stored in place
    // of this one's state, and the second question would read it all again.
    engine.forget_owner(OWNER);
    let history = history_of(document);
    let mut results = Vec::with_capacity(document.questions.len());
    for (number, question) in document.questions.iter().enumerate() {
        let request = request_for(
            settings,
            history.clone(),
            asked(document, number, question)?,
        );
        let answer = answer(engine, request, question).await?;
        if results.len() >= QUESTIONS_THAT_MAY_READ
            && !is_reused(answer.cached_tokens, document_tokens)
        {
            return Err(site_error(
                "answers",
                format!(
                    "a document of {document_tokens} tokens was read again: {} of {} prompt tokens came from its stored state",
                    answer.cached_tokens, answer.prompt_tokens
                ),
            ));
        }
        results.push(answer);
    }
    Ok(results)
}

/// How many tokens an answer had, its thinking and markers included, and
/// how long the first one took.
async fn read_to_end(stream: &mut TokenStreamAsync, asked_at: Instant) -> (u32, f64) {
    let mut tokens = 0;
    let mut seconds_until_first_token = 0.0;
    while let Some(piece) = stream.next_token().await {
        // Text held back belongs to tokens that were already sent.
        if !matches!(piece, AnswerPiece::Answer(_) | AnswerPiece::Reasoning(_)) {
            continue;
        }
        if tokens == 0 {
            seconds_until_first_token = asked_at.elapsed().as_secs_f64();
        }
        tokens += 1;
    }
    (tokens, seconds_until_first_token)
}

/// The text of a finished answer, or `None` where the model wrote one its
/// own format does not allow. Every other failure is the engine's.
fn readable(answer: Result<String, CompletionError>) -> Result<Option<String>, CoverageError> {
    match answer {
        Ok(text) => Ok(Some(text)),
        Err(CompletionError::Failed(
            GenerationFailure::UnreadableChannelHeader { .. }
            | GenerationFailure::UnreadableToolCall
            | GenerationFailure::UnreadableAnswer,
        )) => Ok(None),
        Err(error) => Err(site_error("completion", error)),
    }
}

async fn answer(
    engine: &ModelEngine,
    request: CompletionRequest,
    question: &Question,
) -> Result<Answer, CoverageError> {
    let asked_at = Instant::now();
    let mut completion = engine.complete(request, RequestClass::Exact).completion;
    let start = (&mut completion.started)
        .await
        .map_err(|_| site_error("completion", "the engine went away"))?
        .map_err(|error| site_error("completion", error_kind(&error)))?;
    let (tokens, seconds_until_first_token) = read_to_end(&mut completion.stream, asked_at).await;
    let text = readable(completion.stream.completed().await)?;
    Ok(Answer {
        is_right: text
            .as_deref()
            .is_some_and(|text| question.expected.is_met_by(text)),
        is_unreadable: text.is_none(),
        text: text.unwrap_or_default(),
        tokens,
        prompt_tokens: start.prompt_tokens,
        cached_tokens: start.cached_tokens,
        seconds_until_first_token,
        seconds: asked_at.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache_precision::documents::QUESTIONS_OF_A_DOCUMENT;
    use anet_explain::llm::WriteOutput;

    #[tokio::test]
    async fn every_token_of_an_answer_is_counted_once() {
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        for output in [
            WriteOutput::Token(String::new()),
            WriteOutput::Reasoning("Two and".to_string()),
            WriteOutput::Reasoning(" two.".to_string()),
            WriteOutput::Token(String::new()),
            WriteOutput::Token("4".to_string()),
            WriteOutput::HeldText(".".to_string()),
            WriteOutput::ReasoningTokens(4),
            WriteOutput::Done("4.".to_string()),
        ] {
            sender.send(output).unwrap();
        }
        let mut stream = TokenStreamAsync::new(receiver);
        let (tokens, _) = read_to_end(&mut stream, Instant::now()).await;
        assert_eq!(tokens, 5);
        assert_eq!(
            readable(stream.completed().await).unwrap().as_deref(),
            Some("4.")
        );
    }

    #[test]
    fn only_a_broken_format_is_the_models_own_failure() {
        let failed = |failure| readable(Err(CompletionError::Failed(failure)));
        let header = "<|channel|>?".to_string();
        assert!(
            failed(GenerationFailure::UnreadableChannelHeader { header })
                .unwrap()
                .is_none()
        );
        assert!(
            failed(GenerationFailure::UnreadableToolCall)
                .unwrap()
                .is_none()
        );
        assert!(failed(GenerationFailure::EndedUnfinished).is_err());
        assert!(failed(GenerationFailure::Interrupted("full".to_string())).is_err());
    }

    #[test]
    fn questions_about_a_document_part_at_their_letter() {
        let question = Question {
            text: "What is it?".to_string(),
            expected: crate::cache_precision::items::Expected::Numbers(vec![1]),
        };
        let mut document = Document {
            text: "A text.".to_string(),
            questions: Vec::new(),
        };
        let first = asked(&document, 0, &question).unwrap();
        let last = asked(&document, QUESTIONS_OF_A_DOCUMENT - 1, &question).unwrap();
        assert_eq!(first, "Question A: What is it?");
        assert_eq!(last, "Question X: What is it?");
        assert!(asked(&document, 26, &question).is_err());
        document.text.clear();
        assert_eq!(asked(&document, 26, &question).unwrap(), "What is it?");
    }

    #[test]
    fn a_document_counts_as_reused_from_95_parts_in_a_hundred() {
        assert!(is_reused(9_500, 10_000));
        assert!(!is_reused(9_499, 10_000));
        // A reasoning problem has no document.
        assert!(is_reused(0, 0));
    }
}

//! Speed through the engine thread (specs/0063, BEN-2, MEA-1 and PCH-9):
//! aggregate decode and time to first token with 1, 2 and 4 requests at
//! once, and time to first token for a long prompt on a prefix-cache miss
//! and on a hit.

use crate::CoverageError;
use crate::speed::{RUNS_PER_FIGURE, Summary, site_error, summary};
use anet_explain::chat::CompletionRequest;
use anet_explain::engine_loop::{EngineSettings, ModelEngine, RequestClass};
use anet_explain::llm::Model;
use anet_explain::sampler_config::{SampleStep, SamplerConfig};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

const ENGINE_CONTEXT_CELLS: u32 = 4096;
const SEQUENCES: u32 = 4;
const CACHED_SEQUENCES: u32 = 2;
const PREFIX_STORE_BYTES: u64 = 128 << 20;
const CONCURRENCY_LEVELS: [usize; 3] = [1, 2, 4];
const ANSWER_TOKENS: u32 = 128;
const CACHE_ANSWER_TOKENS: u32 = 4;
const CACHED_PROMPT_SENTENCES: usize = 150;
const DRAFT_TOKENS: u32 = 8;
const OWNER: &str = "coverage";
const STORY_SUBJECTS: [&str; 4] = [
    "a lighthouse keeper",
    "a clock maker",
    "a railway signalman",
    "a river ferryman",
];
const FILLER_SENTENCE: &str = "The harbour light turned slowly over the grey water that night. ";

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct ConcurrencyFigure {
    pub(crate) requests_at_once: usize,
    pub(crate) aggregate_tokens_per_second: Summary,
    pub(crate) first_token_seconds: Summary,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct CacheFigure {
    pub(crate) prompt_tokens: u32,
    pub(crate) cached_tokens_on_a_hit: u32,
    pub(crate) first_token_seconds_on_a_miss: Summary,
    pub(crate) first_token_seconds_on_a_hit: Summary,
    /// The median hit as a share of the median miss (PCH-9).
    pub(crate) hit_share_of_miss: f64,
}

/// Drafting on an answer that copies its input (BEN-2, SPD-3).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct DraftFigure {
    pub(crate) drafted_tokens: u64,
    pub(crate) accepted_draft_tokens: u64,
    /// The accepted share of the drafted tokens.
    pub(crate) acceptance_rate: f64,
    /// Answer tokens per decode turn; 1 without drafts.
    pub(crate) tokens_per_decode_turn: f64,
    pub(crate) tokens_per_second_without_drafts: Summary,
    pub(crate) tokens_per_second_with_drafts: Summary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct EngineRecord {
    pub(crate) sequences: u32,
    pub(crate) concurrency: Vec<ConcurrencyFigure>,
    pub(crate) cache: CacheFigure,
    /// Absent in records taken before drafting existed.
    #[serde(default)]
    pub(crate) drafts: Option<DraftFigure>,
}

struct TimedAnswer {
    prompt_tokens: u32,
    cached_tokens: u32,
    first_token_seconds: f64,
    tokens: u32,
    finished_at: Instant,
}

fn request(user_message: String, max_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        system_prompt: None,
        history: Vec::new(),
        user_message,
        tools: None,
        media: Vec::new(),
        sampler_config: SamplerConfig::new().sample(SampleStep::Greedy),
        max_response_tokens: NonZeroU32::new(max_tokens),
        template_variables: Some(HashMap::from([("enable_thinking".to_string(), false)])),
        fresh_context: false,
        refuse_without_room_for: None,
        owner: OWNER.to_string(),
    }
}

/// Sends one request and reads its answer to the end on the calling
/// thread.
fn timed_answer(engine: &ModelEngine, request: CompletionRequest) -> Result<TimedAnswer, String> {
    let sent_at = Instant::now();
    let mut completion = engine.complete(request, RequestClass::Standard).completion;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .map_err(|error| error.to_string())?;
    runtime.block_on(async {
        let start = (&mut completion.started)
            .await
            .map_err(|_| "the engine went away".to_string())?
            .map_err(|error| crate::error_kind(&error))?;
        let mut first_token_seconds = None;
        let mut tokens = 0u32;
        while completion.stream.next_token().await.is_some() {
            first_token_seconds.get_or_insert_with(|| sent_at.elapsed().as_secs_f64());
            tokens += 1;
        }
        if let Some(failure) = completion.stream.failure() {
            return Err(failure.to_string());
        }
        Ok(TimedAnswer {
            prompt_tokens: start.prompt_tokens,
            cached_tokens: start.cached_tokens,
            first_token_seconds: first_token_seconds
                .ok_or_else(|| "the answer had no token".to_string())?,
            tokens,
            finished_at: Instant::now(),
        })
    })
}

fn engine_with(model: &Arc<Model>, max_draft_tokens: u32) -> Result<ModelEngine, CoverageError> {
    ModelEngine::start(
        Arc::clone(model),
        EngineSettings {
            context_cells: ENGINE_CONTEXT_CELLS.min(model.max_ctx()),
            sequence_count: NonZeroU32::new(SEQUENCES).expect("non-zero"),
            stored_prefixes: CACHED_SEQUENCES,
            prefix_store_bytes: PREFIX_STORE_BYTES,
            max_waiting: 16,
            waiting_limit: Duration::from_secs(30),
            output_reserve_cells: ANSWER_TOKENS,
            prompt_chunk_beside_answers: 256,
            max_draft_tokens,
            cache: anet_explain::memory::CacheChoice::FULL,
            completion_only: false,
        },
    )
    .map_err(|error| site_error("engine", crate::error_kind(&error)))
}

/// Decode speed of an answer that copies its input, with drafting off and
/// on. Each run asks about another report, so none starts from the cached
/// prefix of the one before, and the two engines read the same prompts.
fn measure_drafts(model: &Arc<Model>) -> Result<DraftFigure, CoverageError> {
    let failed = |error: String| site_error("engine", error);
    let copy_request = |run: usize| {
        request(
            format!(
                "Report {run}. Repeat the following two sentences exactly, three times, and write nothing else: {FILLER_SENTENCE}Pump P-{run} on line 3 was inspected and found in good order."
            ),
            ANSWER_TOKENS,
        )
    };
    let decode_rates = |engine: &ModelEngine| -> Result<Vec<f64>, CoverageError> {
        let mut rates = Vec::with_capacity(RUNS_PER_FIGURE);
        for run in 0..RUNS_PER_FIGURE {
            let sent_at = Instant::now();
            let answer = timed_answer(engine, copy_request(run)).map_err(failed)?;
            let decode_seconds = answer.finished_at.duration_since(sent_at).as_secs_f64()
                - answer.first_token_seconds;
            if answer.tokens > 1 && decode_seconds > 0.0 {
                rates.push(f64::from(answer.tokens - 1) / decode_seconds);
            }
        }
        Ok(rates)
    };
    let without_drafts = engine_with(model, 0)?;
    let rates_without = decode_rates(&without_drafts)?;
    drop(without_drafts);
    let with_drafts = engine_with(model, DRAFT_TOKENS)?;
    let rates_with = decode_rates(&with_drafts)?;
    let stats = with_drafts
        .stats()
        .blocking_recv()
        .map_err(|_| site_error("engine", "the engine went away"))?;
    let not_timed = || site_error("engine", "no copying answer was timed");
    Ok(DraftFigure {
        drafted_tokens: stats.drafted_tokens,
        accepted_draft_tokens: stats.accepted_draft_tokens,
        acceptance_rate: if stats.drafted_tokens == 0 {
            0.0
        } else {
            stats.accepted_draft_tokens as f64 / stats.drafted_tokens as f64
        },
        tokens_per_decode_turn: if stats.decode_turns == 0 {
            1.0
        } else {
            stats.decoded_tokens as f64 / stats.decode_turns as f64
        },
        tokens_per_second_without_drafts: summary(&rates_without).ok_or_else(not_timed)?,
        tokens_per_second_with_drafts: summary(&rates_with).ok_or_else(not_timed)?,
    })
}

pub(crate) fn measure(model: &Arc<Model>) -> Result<EngineRecord, CoverageError> {
    let failed = |error: String| site_error("engine", error);
    let engine = engine_with(model, 0)?;

    let mut concurrency = Vec::with_capacity(CONCURRENCY_LEVELS.len());
    for requests_at_once in CONCURRENCY_LEVELS {
        let mut rates = Vec::with_capacity(RUNS_PER_FIGURE);
        let mut first_tokens = Vec::new();
        for run in 0..RUNS_PER_FIGURE {
            let started_at = Instant::now();
            let answers: Vec<Result<TimedAnswer, String>> = std::thread::scope(|scope| {
                let readers: Vec<_> = STORY_SUBJECTS[..requests_at_once]
                    .iter()
                    .map(|subject| {
                        let engine = &engine;
                        // Each run asks for another story, so no run starts
                        // from the cached prefix of the one before.
                        let message = format!(
                            "Story number {run} for {requests_at_once}: write a very long story about {subject}. Keep writing and do not stop."
                        );
                        scope.spawn(move || timed_answer(engine, request(message, ANSWER_TOKENS)))
                    })
                    .collect();
                readers
                    .into_iter()
                    .map(|reader| {
                        reader
                            .join()
                            .unwrap_or_else(|_| Err("a reader panicked".to_string()))
                    })
                    .collect()
            });
            let mut total_tokens = 0u32;
            let mut last_finished_at = started_at;
            for answer in answers {
                let answer = answer.map_err(failed)?;
                total_tokens += answer.tokens;
                last_finished_at = last_finished_at.max(answer.finished_at);
                first_tokens.push(answer.first_token_seconds);
            }
            let seconds = last_finished_at.duration_since(started_at).as_secs_f64();
            rates.push(f64::from(total_tokens) / seconds);
        }
        concurrency.push(ConcurrencyFigure {
            requests_at_once,
            aggregate_tokens_per_second: summary(&rates)
                .ok_or_else(|| site_error("engine", "no run was timed"))?,
            first_token_seconds: summary(&first_tokens)
                .ok_or_else(|| site_error("engine", "no first token was timed"))?,
        });
    }

    let mut misses = Vec::with_capacity(RUNS_PER_FIGURE);
    let mut hits = Vec::with_capacity(RUNS_PER_FIGURE);
    let mut prompt_tokens = 0;
    let mut cached_tokens_on_a_hit = 0;
    for run in 0..RUNS_PER_FIGURE {
        // The text begins with the run's number, so a run shares nothing
        // with the one before and its first request is a miss.
        let long_text = format!(
            "Report {run}. {}",
            FILLER_SENTENCE.repeat(CACHED_PROMPT_SENTENCES)
        );
        let miss = timed_answer(
            &engine,
            request(
                format!("{long_text}How many sentences was that?"),
                CACHE_ANSWER_TOKENS,
            ),
        )
        .map_err(failed)?;
        let hit = timed_answer(
            &engine,
            request(
                format!("{long_text}What was the weather like?"),
                CACHE_ANSWER_TOKENS,
            ),
        )
        .map_err(failed)?;
        if miss.cached_tokens > miss.prompt_tokens / 8 {
            return Err(site_error(
                "engine",
                format!(
                    "a prompt meant to miss the cache had {} of {} tokens cached",
                    miss.cached_tokens, miss.prompt_tokens
                ),
            ));
        }
        prompt_tokens = hit.prompt_tokens;
        cached_tokens_on_a_hit = hit.cached_tokens;
        misses.push(miss.first_token_seconds);
        hits.push(hit.first_token_seconds);
    }
    let first_token_seconds_on_a_miss =
        summary(&misses).ok_or_else(|| site_error("engine", "no miss was timed"))?;
    let first_token_seconds_on_a_hit =
        summary(&hits).ok_or_else(|| site_error("engine", "no hit was timed"))?;
    drop(engine);
    let drafts = measure_drafts(model)?;
    Ok(EngineRecord {
        sequences: SEQUENCES,
        drafts: Some(drafts),
        concurrency,
        cache: CacheFigure {
            prompt_tokens,
            cached_tokens_on_a_hit,
            first_token_seconds_on_a_miss,
            first_token_seconds_on_a_hit,
            hit_share_of_miss: first_token_seconds_on_a_hit.median
                / first_token_seconds_on_a_miss.median,
        },
    })
}

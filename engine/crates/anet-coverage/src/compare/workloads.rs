//! The requests every engine is sent, in the same order and at the same
//! concurrency, and the figures taken from them over every round
//! (specs/0064, CMP-1, CMP-7, CMP-12 and CMP-13).

use super::CompareError;
use super::client::{CallResult, ChatCall, StreamEnd, call};
use super::record::{Better, Cell, measured, percentile};
use super::target::Target;
use std::collections::BTreeMap;
use std::time::Instant;

const SHORT_PROMPT: &str = "short_prompt";
const LONG_PROMPT: &str = "long_prompt";
const SCHEMA: &str = "schema";

/// Qwen3's switch for an answer without a thinking block. It is part of
/// the text, so every engine gets it the same way whatever its template
/// options are.
pub(super) const NO_THINKING: &str = " /no_think";
pub(super) const LONG_ANSWER_REQUEST: &str =
    "Write a detailed description of how a centrifugal pump works, part by part.";
const SCHEMA_REQUEST: &str = "Describe one piece of workshop equipment as JSON.";
pub(super) const FILLER_SENTENCE: &str = "The maintenance crew checked the conveyor bearings on the second shift and logged the readings. ";
const FILLER_SENTENCES_IN_THE_LONG_PROMPT: usize = 112;

fn equipment_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "weight_kg": { "type": "number" },
            "needs_power": { "type": "boolean" },
            "uses": { "type": "array", "items": { "type": "string" }, "minItems": 2, "maxItems": 4 }
        },
        "required": ["name", "weight_kg", "needs_power", "uses"],
        "additionalProperties": false
    })
}

/// A prompt no engine has seen: the pass number comes first, so nothing of
/// an earlier pass's prompt can be reused.
fn long_prompt(workload: &str, pass: usize) -> String {
    format!(
        "Report {workload} number {pass}. {}Summarise the report above in three sentences.{NO_THINKING}",
        FILLER_SENTENCE.repeat(FILLER_SENTENCES_IN_THE_LONG_PROMPT)
    )
}

fn short_prompt(workload: &str, pass: usize, request: usize) -> String {
    format!("Task {workload} {pass}-{request}. {LONG_ANSWER_REQUEST}{NO_THINKING}")
}

fn unavailable(reason: impl Into<String>) -> Cell {
    Cell::Unavailable {
        reason: reason.into(),
    }
}

/// Why a call gave no figure, where it gave none.
pub(super) fn failure_of(result: &CallResult) -> Option<String> {
    if result.status != 200 {
        let body = result.refusal.as_deref().unwrap_or("");
        let shown: String = body.chars().take(200).collect();
        return Some(format!("the engine answered {}: {shown}", result.status));
    }
    if result.stream_end == StreamEnd::CutBeforeEndMarker {
        return Some("the engine's stream ended before its end marker".to_string());
    }
    // Some engines stream the reasoning of such an answer and some do not;
    // both read the same here (CMP-13).
    if result.text.is_empty() && result.finish_reason.as_deref() == Some("length") {
        return Some(
            "the output limit was spent before any answer text (the model was still reasoning)"
                .to_string(),
        );
    }
    if result.seconds_to_first_token.is_none() {
        return Some("the engine sent no token".to_string());
    }
    None
}

/// Output tokens per second between the first and the last token, from
/// the engine's own count (CMP-3).
fn decode_rate(result: &CallResult) -> Result<f64, String> {
    let tokens = result
        .output_tokens
        .ok_or("the engine reported no usage, so its tokens cannot be counted")?;
    let seconds = result
        .seconds_from_first_to_last_token
        .filter(|seconds| *seconds > 0.0)
        .ok_or("the answer was too short to time")?;
    Ok(tokens.saturating_sub(1) as f64 / seconds)
}

pub struct WorkloadSettings {
    pub model: String,
    pub output_token_limit: u32,
    pub concurrency_levels: Vec<usize>,
    pub no_thinking_fields: serde_json::Map<String, serde_json::Value>,
}

pub struct WorkloadResults {
    pub cells: BTreeMap<String, Cell>,
    pub notes: BTreeMap<String, String>,
}

pub(super) struct ConcurrentPass {
    pub(super) seconds: f64,
    pub(super) results: Vec<CallResult>,
}

/// Every recorded call of every round, kept until the run ends so that
/// each figure is taken over all rounds (CMP-12).
#[derive(Default)]
pub struct Samples {
    one_at_a_time: BTreeMap<&'static str, Vec<CallResult>>,
    repeated_prompt: Vec<CallResult>,
    at_once: BTreeMap<usize, Vec<ConcurrentPass>>,
}

fn chat(settings: &WorkloadSettings, user_text: String) -> ChatCall {
    ChatCall {
        model: settings.model.clone(),
        user_text,
        output_token_limit: settings.output_token_limit,
        answer_schema: None,
        no_thinking_fields: settings.no_thinking_fields.clone(),
    }
}

impl Samples {
    /// One round on a freshly started engine: a warm-up pass that is not
    /// recorded, then a recorded pass. `before_concurrency` is called just
    /// before the recorded pass sends requests together. Each pass has a
    /// number of its own, so no prompt of another pass can be reused.
    pub async fn take_round(
        &mut self,
        target: &Target,
        settings: &WorkloadSettings,
        round: usize,
        before_concurrency: impl FnOnce(),
    ) -> Result<(), CompareError> {
        let warm_up_pass = 2 * round;
        let recorded_pass = warm_up_pass + 1;
        Samples::default()
            .take_pass(target, settings, warm_up_pass, || {})
            .await?;
        self.take_pass(target, settings, recorded_pass, before_concurrency)
            .await
    }

    async fn take_pass(
        &mut self,
        target: &Target,
        settings: &WorkloadSettings,
        pass: usize,
        before_concurrency: impl FnOnce(),
    ) -> Result<(), CompareError> {
        let short = call(target, &chat(settings, short_prompt("single", pass, 0))).await?;
        self.one_at_a_time
            .entry(SHORT_PROMPT)
            .or_default()
            .push(short);

        let long = call(target, &chat(settings, long_prompt("single", pass))).await?;
        self.one_at_a_time
            .entry(LONG_PROMPT)
            .or_default()
            .push(long);

        // Workload (d): the long prompt is sent, then sent again, and the
        // second sending is timed.
        let repeated = chat(settings, long_prompt("repeated", pass));
        call(target, &repeated).await?;
        self.repeated_prompt.push(call(target, &repeated).await?);

        let schema_call = ChatCall {
            answer_schema: Some(equipment_schema()),
            ..chat(
                settings,
                format!("Item {pass}. {SCHEMA_REQUEST}{NO_THINKING}"),
            )
        };
        let schema_answer = call(target, &schema_call).await?;
        self.one_at_a_time
            .entry(SCHEMA)
            .or_default()
            .push(schema_answer);

        before_concurrency();
        for &level in &settings.concurrency_levels {
            let name = format!("at_once_{level}");
            let texts = (0..level)
                .map(|request| short_prompt(&name, pass, request))
                .collect();
            let concurrent = send_together(target, settings, texts).await?;
            self.at_once.entry(level).or_default().push(concurrent);
        }
        Ok(())
    }

    pub fn summarise(self) -> Result<WorkloadResults, CompareError> {
        let mut results = WorkloadResults {
            cells: BTreeMap::new(),
            notes: BTreeMap::new(),
        };
        let empty = Vec::new();
        let calls_of = |name| self.one_at_a_time.get(name).unwrap_or(&empty);

        put_one_at_a_time(&mut results, SHORT_PROMPT, calls_of(SHORT_PROMPT));
        let long = calls_of(LONG_PROMPT);
        put_one_at_a_time(&mut results, LONG_PROMPT, long);
        if let Some(tokens) = long.iter().find_map(|result| result.prompt_tokens) {
            results
                .notes
                .insert("long_prompt.prompt_tokens".to_string(), tokens.to_string());
        }
        put_repeated_prompt(&mut results, &self.repeated_prompt);

        let answers = calls_of(SCHEMA);
        put_one_at_a_time(&mut results, SCHEMA, answers);
        results.cells.remove("schema.first_token");
        results
            .cells
            .insert("schema.valid_answers".to_string(), valid_share(answers)?);

        for (level, passes) in &self.at_once {
            put_at_once(&mut results, *level, passes);
        }
        Ok(results)
    }
}

/// One request for each of `user_texts`, all sent together.
pub(super) async fn send_together(
    target: &Target,
    settings: &WorkloadSettings,
    user_texts: Vec<String>,
) -> Result<ConcurrentPass, CompareError> {
    let started_at = Instant::now();
    let mut results = Vec::with_capacity(user_texts.len());
    let calls = user_texts.into_iter().map(|user_text| {
        let chat_call = chat(settings, user_text);
        let target = target.clone();
        tokio::spawn(async move { call(&target, &chat_call).await })
    });
    for running in calls.collect::<Vec<_>>() {
        results.push(running.await.map_err(|_| CompareError::CallAborted)??);
    }
    Ok(ConcurrentPass {
        seconds: started_at.elapsed().as_secs_f64(),
        results,
    })
}

pub(super) fn put_figures(
    results: &mut WorkloadResults,
    name: &str,
    figures: Result<Vec<f64>, String>,
    unit: &str,
    better: Better,
) {
    let cell = match figures {
        Ok(values) => measured(&values, unit, better),
        Err(reason) => unavailable(reason),
    };
    results.cells.insert(name.to_string(), cell);
}

/// Workloads (a), (b) and (e): one request at a time.
fn put_one_at_a_time(results: &mut WorkloadResults, name: &str, recorded: &[CallResult]) {
    let first_failure = recorded.iter().find_map(failure_of);
    let first_token: Result<Vec<f64>, String> = match &first_failure {
        Some(reason) => Err(reason.clone()),
        None => Ok(recorded
            .iter()
            .filter_map(|result| result.seconds_to_first_token)
            .collect()),
    };
    let rate: Result<Vec<f64>, String> = match &first_failure {
        Some(reason) => Err(reason.clone()),
        None => recorded.iter().map(decode_rate).collect(),
    };
    put_figures(
        results,
        &format!("{name}.first_token"),
        first_token,
        "s",
        Better::Lower,
    );
    put_figures(
        results,
        &format!("{name}.output_rate"),
        rate,
        "tokens/s",
        Better::Higher,
    );
}

fn put_repeated_prompt(results: &mut WorkloadResults, again: &[CallResult]) {
    let figures = match again.iter().find_map(failure_of) {
        Some(reason) => Err(reason),
        None => Ok(again
            .iter()
            .filter_map(|result| result.seconds_to_first_token)
            .collect()),
    };
    put_figures(
        results,
        "repeated_prompt.first_token",
        figures,
        "s",
        Better::Lower,
    );
    let cached_note = match again.iter().filter_map(|result| result.cached_tokens).max() {
        Some(tokens) => format!("up to {tokens} prompt tokens reported as cached"),
        None => "the engine reports no cached-token count".to_string(),
    };
    results
        .notes
        .insert("repeated_prompt.cached_tokens".to_string(), cached_note);
}

/// The share of schema answers that parse and validate.
fn valid_share(answers: &[CallResult]) -> Result<Cell, CompareError> {
    if let Some(reason) = answers.iter().find_map(failure_of) {
        return Ok(unavailable(reason));
    }
    if answers.is_empty() {
        return Ok(unavailable("no pass gave an answer"));
    }
    let validator = jsonschema::validator_for(&equipment_schema())
        .map_err(|error| CompareError::Schema(error.to_string()))?;
    let valid = answers
        .iter()
        .filter(|answer| {
            serde_json::from_str::<serde_json::Value>(answer.text.trim())
                .is_ok_and(|value| validator.is_valid(&value))
        })
        .count();
    let share = 100.0 * valid as f64 / answers.len() as f64;
    Ok(Cell::Measured {
        median: share,
        lowest: share,
        highest: share,
        unit: "% valid".to_string(),
        better: Better::Higher,
    })
}

fn put_at_once(results: &mut WorkloadResults, level: usize, passes: &[ConcurrentPass]) {
    let name = format!("at_once_{level}");
    let mut total_rates = Vec::new();
    let mut first_tokens = Vec::new();
    let mut failure = None;
    for pass in passes {
        failure = failure.or_else(|| pass.results.iter().find_map(failure_of));
        let tokens: Option<u64> = pass.results.iter().map(|result| result.output_tokens).sum();
        match tokens {
            Some(tokens) => total_rates.push(tokens as f64 / pass.seconds),
            None => {
                failure = failure.or(Some(
                    "the engine reported no usage, so its tokens cannot be counted".to_string(),
                ));
            }
        }
        first_tokens.extend(
            pass.results
                .iter()
                .filter_map(|result| result.seconds_to_first_token),
        );
    }
    first_tokens.sort_by(f64::total_cmp);
    let (rate, median, late) = match failure {
        Some(reason) => (
            unavailable(reason.clone()),
            unavailable(reason.clone()),
            unavailable(reason),
        ),
        None if first_tokens.is_empty() => {
            let reason = "no request gave a first token";
            (
                unavailable(reason),
                unavailable(reason),
                unavailable(reason),
            )
        }
        None => {
            let lowest = first_tokens[0];
            let highest = first_tokens[first_tokens.len() - 1];
            let first_token_cell = |percent| Cell::Measured {
                median: percentile(&first_tokens, percent),
                lowest,
                highest,
                unit: "s".to_string(),
                better: Better::Lower,
            };
            (
                measured(&total_rates, "tokens/s", Better::Higher),
                first_token_cell(50),
                first_token_cell(95),
            )
        }
    };
    results
        .cells
        .insert(format!("{name}.total_output_rate"), rate);
    results
        .cells
        .insert(format!("{name}.first_token_median"), median);
    results
        .cells
        .insert(format!("{name}.first_token_95th"), late);
}

#[cfg(test)]
#[path = "workloads_tests.rs"]
mod tests;

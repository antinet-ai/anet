//! The requests every engine is sent, in the same order and at the same
//! concurrency (specs/0064, CMP-1, CMP-5 and CMP-7).

use super::CompareError;
use super::client::{CallResult, ChatCall, call};
use super::record::{Better, Cell, measured, percentile};
use super::target::Target;
use std::collections::BTreeMap;
use std::time::Instant;

/// Qwen3's switch for an answer without a thinking block. It is part of
/// the text, so every engine gets it the same way whatever its template
/// options are.
const NO_THINKING: &str = " /no_think";
const LONG_ANSWER_REQUEST: &str =
    "Write a detailed description of how a centrifugal pump works, part by part.";
const SCHEMA_REQUEST: &str = "Describe one piece of workshop equipment as JSON.";
const FILLER_SENTENCE: &str = "The maintenance crew checked the conveyor bearings on the second shift and logged the readings. ";
const FILLER_SENTENCES_IN_THE_LONG_PROMPT: usize = 112;

pub struct WorkloadSettings {
    pub model: String,
    pub recorded_passes: usize,
    pub output_token_limit: u32,
    pub concurrency_levels: Vec<usize>,
}

pub struct WorkloadResults {
    pub cells: BTreeMap<String, Cell>,
    pub notes: BTreeMap<String, String>,
}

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
fn failure_of(result: &CallResult) -> Option<String> {
    if result.status != 200 {
        let body = result.refusal.as_deref().unwrap_or("");
        let shown: String = body.chars().take(200).collect();
        return Some(format!("the engine answered {}: {shown}", result.status));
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

struct Runner<'run> {
    target: &'run Target,
    settings: &'run WorkloadSettings,
    results: WorkloadResults,
}

impl Runner<'_> {
    fn chat(&self, user_text: String) -> ChatCall {
        ChatCall {
            model: self.settings.model.clone(),
            user_text,
            output_token_limit: self.settings.output_token_limit,
            answer_schema: None,
        }
    }

    /// The first pass warms the engine and is not recorded (CMP-5).
    fn passes(&self) -> std::ops::RangeInclusive<usize> {
        0..=self.settings.recorded_passes
    }

    fn put(&mut self, name: &str, cell: Cell) {
        self.results.cells.insert(name.to_string(), cell);
    }

    fn put_figures(
        &mut self,
        name: &str,
        figures: Result<Vec<f64>, String>,
        unit: &str,
        better: Better,
    ) {
        let cell = match figures {
            Ok(values) => measured(&values, unit, better),
            Err(reason) => unavailable(reason),
        };
        self.put(name, cell);
    }

    /// Workloads (a), (b) and (e): one request at a time.
    async fn one_at_a_time(
        &mut self,
        name: &str,
        prompt: impl Fn(usize) -> String,
        answer_schema: Option<serde_json::Value>,
    ) -> Result<Vec<CallResult>, CompareError> {
        let mut recorded = Vec::new();
        for pass in self.passes() {
            let chat_call = ChatCall {
                answer_schema: answer_schema.clone(),
                ..self.chat(prompt(pass))
            };
            let result = call(self.target, &chat_call).await?;
            if pass > 0 {
                recorded.push(result);
            }
        }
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
        self.put_figures(
            &format!("{name}.first_token"),
            first_token,
            "s",
            Better::Lower,
        );
        self.put_figures(
            &format!("{name}.output_rate"),
            rate,
            "tokens/s",
            Better::Higher,
        );
        Ok(recorded)
    }

    /// Workload (d): each long prompt is sent, then sent again, and the
    /// second sending is timed.
    async fn repeated_prompt(&mut self) -> Result<(), CompareError> {
        let mut seconds = Vec::new();
        let mut cached = Vec::new();
        let mut failure = None;
        for pass in self.passes() {
            let chat_call = self.chat(long_prompt("repeated", pass));
            call(self.target, &chat_call).await?;
            let again = call(self.target, &chat_call).await?;
            if pass == 0 {
                continue;
            }
            failure = failure.or_else(|| failure_of(&again));
            seconds.extend(again.seconds_to_first_token);
            cached.extend(again.cached_tokens);
        }
        let figures = match failure {
            Some(reason) => Err(reason),
            None => Ok(seconds),
        };
        self.put_figures("repeated_prompt.first_token", figures, "s", Better::Lower);
        let cached_note = match cached.iter().max() {
            Some(tokens) => format!("up to {tokens} prompt tokens reported as cached"),
            None => "the engine reports no cached-token count".to_string(),
        };
        self.results
            .notes
            .insert("repeated_prompt.cached_tokens".to_string(), cached_note);
        Ok(())
    }

    /// Workload (c): `level` requests sent together.
    async fn at_once(&mut self, level: usize) -> Result<(), CompareError> {
        let name = format!("at_once_{level}");
        let mut total_rates = Vec::new();
        let mut first_tokens = Vec::new();
        let mut failure = None;
        for pass in self.passes() {
            let started_at = Instant::now();
            let calls = (0..level).map(|request| {
                let chat_call = self.chat(short_prompt(&name, pass, request));
                let target = self.target.clone();
                tokio::spawn(async move { call(&target, &chat_call).await })
            });
            let mut results = Vec::with_capacity(level);
            for running in calls.collect::<Vec<_>>() {
                results.push(running.await.map_err(|_| CompareError::CallAborted)??);
            }
            let seconds = started_at.elapsed().as_secs_f64();
            if pass == 0 {
                continue;
            }
            failure = failure.or_else(|| results.iter().find_map(failure_of));
            let tokens: Option<u64> = results.iter().map(|result| result.output_tokens).sum();
            match tokens {
                Some(tokens) => total_rates.push(tokens as f64 / seconds),
                None => {
                    failure = failure.or(Some(
                        "the engine reported no usage, so its tokens cannot be counted".to_string(),
                    ));
                }
            }
            first_tokens.extend(
                results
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
        self.put(&format!("{name}.total_output_rate"), rate);
        self.put(&format!("{name}.first_token_median"), median);
        self.put(&format!("{name}.first_token_95th"), late);
        Ok(())
    }
}

/// Runs every workload but the concurrent ones, then calls
/// `before_concurrency`, then runs those.
pub async fn run_all(
    target: &Target,
    settings: &WorkloadSettings,
    before_concurrency: impl FnOnce(),
) -> Result<WorkloadResults, CompareError> {
    let mut runner = Runner {
        target,
        settings,
        results: WorkloadResults {
            cells: BTreeMap::new(),
            notes: BTreeMap::new(),
        },
    };
    runner
        .one_at_a_time("short_prompt", |pass| short_prompt("single", pass, 0), None)
        .await?;
    let long = runner
        .one_at_a_time("long_prompt", |pass| long_prompt("single", pass), None)
        .await?;
    if let Some(tokens) = long.iter().find_map(|result| result.prompt_tokens) {
        runner
            .results
            .notes
            .insert("long_prompt.prompt_tokens".to_string(), tokens.to_string());
    }
    runner.repeated_prompt().await?;

    let schema = equipment_schema();
    let answers = runner
        .one_at_a_time(
            "schema",
            |pass| format!("Item {pass}. {SCHEMA_REQUEST}{NO_THINKING}"),
            Some(schema.clone()),
        )
        .await?;
    let validator = jsonschema::validator_for(&schema)
        .map_err(|error| CompareError::Schema(error.to_string()))?;
    let valid = answers
        .iter()
        .filter(|answer| {
            serde_json::from_str::<serde_json::Value>(answer.text.trim())
                .is_ok_and(|value| validator.is_valid(&value))
        })
        .count();
    let valid_cell = match answers.iter().find_map(failure_of) {
        Some(reason) => unavailable(reason),
        None => {
            let share = 100.0 * valid as f64 / answers.len() as f64;
            Cell::Measured {
                median: share,
                lowest: share,
                highest: share,
                unit: "% valid".to_string(),
                better: Better::Higher,
            }
        }
    };
    runner.put("schema.valid_answers", valid_cell);
    runner.results.cells.remove("schema.first_token");

    before_concurrency();
    for level in settings.concurrency_levels.clone() {
        runner.at_once(level).await?;
    }
    Ok(runner.results)
}

#[cfg(test)]
#[path = "workloads_tests.rs"]
mod tests;

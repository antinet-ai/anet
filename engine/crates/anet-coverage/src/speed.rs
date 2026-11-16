//! Speed of the engine's own path (specs/0063, BEN-1 to BEN-4): every GGUF
//! file given is signed, imported, verified and loaded the way a site's
//! model is, then timed reading prompts and decoding answers, plain and
//! under a JSON schema. One JSON record per model and setting goes to the
//! results directory and `speed.md` is regenerated from all of them. No
//! prompt or answer text is written anywhere.

use crate::{CoverageError, LoadOutcome, WIDE_BUDGET, error_kind, gguf_files, io_error, load};
use anet_explain::chat::{ChatBuilder, ChatHandleAsync, CompletionRequest};
use anet_explain::memory::RepackCpu;
use anet_explain::sampler_config::{SampleStep, SamplerConfig, ShiftStep};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const SPEED_CONTEXT: u32 = 4096;
const RUNS_PER_FIGURE: usize = 5;
const DECODED_TOKENS: u32 = 128;
const FEWEST_TOKENS_WORTH_TIMING: u32 = 16;
pub(crate) const PROMPT_DEPTHS: [u32; 3] = [0, 512, 2048];
/// Room the chat template and the instruction take beside the filler.
const CONTEXT_MARGIN: u32 = 96;
pub(crate) const RECORD_SUFFIX: &str = ".speed.json";
const FLASH_ATTENTION_SETTING: &str = "llama.cpp default";
const FILLER_SENTENCE: &str = "The harbour light turned slowly over the grey water that night. ";
const PLAIN_INSTRUCTION: &str =
    "Write a very long story about a lighthouse keeper. Keep writing and do not stop.";
const SCHEMA_INSTRUCTION: &str =
    "List one hundred different English words as JSON, in a field named words.";
const WORKSPACE_LOCK_FILE: &str = include_str!("../../../Cargo.lock");
const LLAMA_BINDING_PACKAGE: &str = "llama-cpp-sys-2";

struct Options {
    inputs: Vec<PathBuf>,
    out: PathBuf,
    threads: u32,
    repack: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct Summary {
    pub(crate) median: f64,
    pub(crate) lowest: f64,
    pub(crate) highest: f64,
    pub(crate) runs: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PromptReadingFigure {
    pub(crate) filler_tokens: u32,
    pub(crate) prompt_tokens: u32,
    pub(crate) tokens_per_second: Summary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Constraint {
    Plain,
    JsonSchema,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DecodeFigure {
    pub(crate) filler_tokens: u32,
    pub(crate) prompt_tokens: u32,
    pub(crate) constraint: Constraint,
    pub(crate) fewest_decoded_tokens: u32,
    pub(crate) tokens_per_second: Summary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SpeedRecord {
    pub(crate) file: String,
    pub(crate) recorded_at: String,
    pub(crate) machine: String,
    pub(crate) operating_system: String,
    pub(crate) architecture: String,
    pub(crate) device: String,
    pub(crate) threads: u32,
    pub(crate) repack: bool,
    pub(crate) build_instruction_sets: String,
    pub(crate) flash_attention: String,
    pub(crate) engine_commit: String,
    pub(crate) llama_binding_version: String,
    pub(crate) context_tokens: u32,
    pub(crate) vocabulary_size: i32,
    pub(crate) prompt_reading: Vec<PromptReadingFigure>,
    pub(crate) decode: Vec<DecodeFigure>,
    /// Figures that could not be taken and why; each is absent above, never zero.
    pub(crate) not_measured: Vec<String>,
}

struct RunTiming {
    prompt_tokens: u32,
    prompt_tokens_per_second: f64,
    decoded_tokens: u32,
    decode_tokens_per_second: Option<f64>,
}

pub(crate) fn run(arguments: &[String]) -> Result<bool, CoverageError> {
    let options = parse(arguments)?;
    std::fs::create_dir_all(&options.out).map_err(io_error("create", &options.out))?;
    let files = gguf_files(&options.inputs)?;
    if files.is_empty() {
        return Err(CoverageError::Usage("no .gguf file was found".to_string()));
    }
    let engine_commit = engine_commit()?;
    let llama_binding_version = llama_binding_version()?;
    let mut every_model_measured = true;
    for file in files {
        eprintln!("anet-coverage speed: {}", file.display());
        match measure(&file, &options, &engine_commit, &llama_binding_version) {
            Ok(record) => {
                let stem = file
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "model".to_string());
                let setting = if options.repack { "repack" } else { "norepack" };
                let path = options.out.join(format!(
                    "{stem}.t{}.{setting}{RECORD_SUFFIX}",
                    options.threads
                ));
                std::fs::write(&path, serde_json::to_vec_pretty(&record)?)
                    .map_err(io_error("write", &path))?;
                eprintln!("anet-coverage speed: recorded {}", path.display());
            }
            Err(error) => {
                every_model_measured = false;
                eprintln!("anet-coverage speed: FAILED {}: {error}", file.display());
            }
        }
    }
    crate::speed_table::write_table(&options.out)?;
    Ok(every_model_measured)
}

fn parse(arguments: &[String]) -> Result<Options, CoverageError> {
    let mut inputs = Vec::new();
    let mut out = None;
    let mut threads = crate::FLOOR_THREADS;
    let mut repack = true;
    let mut iter = arguments.iter();
    while let Some(argument) = iter.next() {
        let mut value = |name: &str| -> Result<String, CoverageError> {
            iter.next()
                .cloned()
                .ok_or_else(|| CoverageError::Usage(format!("{name} needs a value")))
        };
        match argument.as_str() {
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--threads" => threads = crate::number("--threads", &value("--threads")?)?,
            "--no-repack" => repack = false,
            other if other.starts_with("--") => {
                return Err(CoverageError::Usage(format!("unknown option {other}")));
            }
            path => inputs.push(PathBuf::from(path)),
        }
    }
    if inputs.is_empty() {
        return Err(CoverageError::Usage(
            "at least one file or directory is required".to_string(),
        ));
    }
    Ok(Options {
        inputs,
        out: out.ok_or_else(|| CoverageError::Usage("--out is required".to_string()))?,
        threads,
        repack,
    })
}

fn site_error(step: &str, detail: impl std::fmt::Display) -> CoverageError {
    CoverageError::Site {
        step: step.to_string(),
        detail: detail.to_string(),
    }
}

/// The commit the engine was built from, marked when the tree had changes.
fn engine_commit() -> Result<String, CoverageError> {
    let git = |arguments: &[&str]| -> Result<String, CoverageError> {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(env!("CARGO_MANIFEST_DIR"))
            .args(arguments)
            .output()
            .map_err(|error| site_error("engine commit", error))?;
        if !output.status.success() {
            return Err(site_error(
                "engine commit",
                String::from_utf8_lossy(&output.stderr),
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    };
    let commit = git(&["rev-parse", "--short", "HEAD"])?;
    let uncommitted_changes = git(&["status", "--porcelain", "--untracked-files=no"])?;
    Ok(if uncommitted_changes.is_empty() {
        commit
    } else {
        format!("{commit} with uncommitted changes")
    })
}

/// The version of the llama.cpp binding the workspace is locked to, which
/// fixes the llama.cpp commit the engine was built with.
fn llama_binding_version() -> Result<String, CoverageError> {
    let mut lines = WORKSPACE_LOCK_FILE.lines();
    let package_line = format!("name = \"{LLAMA_BINDING_PACKAGE}\"");
    while let Some(line) = lines.next() {
        if line == package_line {
            return lines
                .next()
                .and_then(|version_line| version_line.strip_prefix("version = \""))
                .and_then(|rest| rest.strip_suffix('"'))
                .map(|version| format!("{LLAMA_BINDING_PACKAGE} {version}"))
                .ok_or_else(|| {
                    site_error("llama.cpp version", "the lock file entry has no version")
                });
        }
    }
    Err(site_error(
        "llama.cpp version",
        format!("{LLAMA_BINDING_PACKAGE} is not in the lock file"),
    ))
}

fn measure(
    file: &Path,
    options: &Options,
    engine_commit: &str,
    llama_binding_version: &str,
) -> Result<SpeedRecord, CoverageError> {
    let loaded =
        load(file, options.threads, WIDE_BUDGET, options.repack).map_err(
            |outcome| match outcome {
                LoadOutcome::Budget(requested) => {
                    site_error("load", format!("the budget refused {requested} bytes"))
                }
                LoadOutcome::Failed(error) => site_error("load", error),
            },
        )?;
    let model = Arc::clone(&loaded.model);
    if !model.has_chat_template() {
        return Err(site_error("load", "the model has no chat template"));
    }
    let context_tokens = SPEED_CONTEXT.min(model.max_ctx());
    let chat = ChatBuilder::new(Arc::clone(&model))
        .with_context_size(context_tokens)
        .with_template_variable("enable_thinking".to_string(), false)
        .with_sampler(SamplerConfig::new().sample(SampleStep::Greedy))
        .with_max_response_tokens(NonZeroU32::new(DECODED_TOKENS).expect("non-zero"))
        .try_build_async()
        .map_err(|error| site_error("worker", error_kind(&error)))?;
    let mut record = SpeedRecord {
        file: file
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        recorded_at: chrono::Utc::now().to_rfc3339(),
        machine: crate::machine(),
        operating_system: std::env::consts::OS.to_string(),
        architecture: std::env::consts::ARCH.to_string(),
        device: "cpu".to_string(),
        threads: options.threads,
        repack: options.repack,
        build_instruction_sets: format!("{:?}", RepackCpu::of_build()),
        flash_attention: FLASH_ATTENTION_SETTING.to_string(),
        engine_commit: engine_commit.to_string(),
        llama_binding_version: llama_binding_version.to_string(),
        context_tokens,
        vocabulary_size: model.vocabulary_size(),
        prompt_reading: Vec::new(),
        decode: Vec::new(),
        not_measured: Vec::new(),
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|error| site_error("runtime", error))?;
    runtime.block_on(measure_depths(&chat, &mut record))?;
    drop(chat);
    drop(loaded);
    Ok(record)
}

async fn measure_depths(
    chat: &ChatHandleAsync,
    record: &mut SpeedRecord,
) -> Result<(), CoverageError> {
    let schema_grammar = schema_grammar()?;
    for filler_tokens in PROMPT_DEPTHS {
        if filler_tokens + DECODED_TOKENS + CONTEXT_MARGIN > record.context_tokens {
            record.not_measured.push(format!(
                "depth {filler_tokens}: the context of {} tokens is too small",
                record.context_tokens
            ));
            continue;
        }
        for constraint in [Constraint::Plain, Constraint::JsonSchema] {
            let instruction = match constraint {
                Constraint::Plain => PLAIN_INSTRUCTION,
                Constraint::JsonSchema => SCHEMA_INSTRUCTION,
            };
            let user_message = prompt_of_depth(chat, filler_tokens, instruction).await?;
            let mut timings = Vec::with_capacity(RUNS_PER_FIGURE);
            for _ in 0..RUNS_PER_FIGURE {
                let grammar = match constraint {
                    Constraint::Plain => None,
                    Constraint::JsonSchema => Some(schema_grammar.clone()),
                };
                timings.push(timed_run(chat, user_message.clone(), grammar).await?);
            }
            record_figures(record, filler_tokens, constraint, &timings);
        }
    }
    Ok(())
}

fn record_figures(
    record: &mut SpeedRecord,
    filler_tokens: u32,
    constraint: Constraint,
    timings: &[RunTiming],
) {
    let prompt_tokens = timings.first().map_or(0, |timing| timing.prompt_tokens);
    if constraint == Constraint::Plain && filler_tokens > 0 {
        let rates: Vec<f64> = timings
            .iter()
            .map(|timing| timing.prompt_tokens_per_second)
            .collect();
        if let Some(tokens_per_second) = summary(&rates) {
            record.prompt_reading.push(PromptReadingFigure {
                filler_tokens,
                prompt_tokens,
                tokens_per_second,
            });
        }
    }
    let decode_rates: Vec<f64> = timings
        .iter()
        .filter_map(|timing| timing.decode_tokens_per_second)
        .collect();
    let fewest_decoded_tokens = timings
        .iter()
        .map(|timing| timing.decoded_tokens)
        .min()
        .unwrap_or(0);
    if decode_rates.len() < timings.len() {
        record.not_measured.push(format!(
            "decode at depth {filler_tokens}, {constraint:?}: an answer ended after {fewest_decoded_tokens} tokens, fewer than {FEWEST_TOKENS_WORTH_TIMING}"
        ));
        return;
    }
    if let Some(tokens_per_second) = summary(&decode_rates) {
        record.decode.push(DecodeFigure {
            filler_tokens,
            prompt_tokens,
            constraint,
            fewest_decoded_tokens,
            tokens_per_second,
        });
    }
}

fn summary(values: &[f64]) -> Option<Summary> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let lowest = *sorted.first()?;
    let highest = *sorted.last()?;
    let middle = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    };
    Some(Summary {
        median,
        lowest,
        highest,
        runs: sorted.len(),
    })
}

fn schema_grammar() -> Result<String, CoverageError> {
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "words": { "type": "array", "items": { "type": "string" }, "minItems": 100 }
        },
        "required": ["words"],
        "additionalProperties": false
    });
    anet_grammar::json::json_schema_to_grammar(schema, "root")
        .map(|grammar| grammar.gbnf_string)
        .map_err(|error| site_error("schema grammar", error_kind(&error)))
}

fn request(user_message: String, grammar: Option<String>) -> CompletionRequest {
    let mut sampler_config = SamplerConfig::new();
    if let Some(grammar) = grammar {
        sampler_config = sampler_config.shift(ShiftStep::Grammar {
            root: "root".to_string(),
            grammar,
        });
    }
    CompletionRequest {
        system_prompt: None,
        history: Vec::new(),
        user_message,
        media: Vec::new(),
        sampler_config: sampler_config.sample(SampleStep::Greedy),
        max_response_tokens: Some(NonZeroU32::new(DECODED_TOKENS).expect("non-zero")),
        template_variables: Some(HashMap::from([("enable_thinking".to_string(), false)])),
        fresh_context: true,
    }
}

/// A user message whose rendered prompt holds at least `filler_tokens`
/// tokens of filler before the instruction.
async fn prompt_of_depth(
    chat: &ChatHandleAsync,
    filler_tokens: u32,
    instruction: &str,
) -> Result<String, CoverageError> {
    let message_with =
        |sentences: usize| format!("{}{instruction}", FILLER_SENTENCE.repeat(sentences));
    let count = |message: String| async move {
        chat.count(request(message, None))
            .await
            .map_err(|_| site_error("count", "the worker went away"))?
            .map_err(|error| site_error("count", error_kind(&error)))
    };
    let without_filler = count(message_with(0)).await?;
    if filler_tokens == 0 {
        return Ok(message_with(0));
    }
    let tokens_per_sentence = count(message_with(1))
        .await?
        .saturating_sub(without_filler)
        .max(1);
    let wanted_tokens = without_filler + filler_tokens as usize;
    let mut sentences = (filler_tokens as usize).div_ceil(tokens_per_sentence);
    while count(message_with(sentences)).await? < wanted_tokens {
        sentences += 1;
    }
    Ok(message_with(sentences))
}

async fn timed_run(
    chat: &ChatHandleAsync,
    user_message: String,
    grammar: Option<String>,
) -> Result<RunTiming, CoverageError> {
    let started_at = Instant::now();
    let mut completion = chat.complete(request(user_message, grammar));
    let started = (&mut completion.started)
        .await
        .map_err(|_| site_error("completion", "the worker went away"))?
        .map_err(|error| site_error("completion", error_kind(&error)))?;
    let prompt_seconds = started_at.elapsed().as_secs_f64();
    if started.cached_tokens != 0 {
        return Err(site_error(
            "completion",
            format!(
                "{} prompt tokens came from the cache",
                started.cached_tokens
            ),
        ));
    }
    let mut first_token_at = None;
    let mut last_token_at = None;
    let mut decoded_tokens = 0u32;
    while completion.stream.next_token().await.is_some() {
        let now = Instant::now();
        first_token_at.get_or_insert(now);
        last_token_at = Some(now);
        decoded_tokens += 1;
    }
    if let Some(failure) = completion.stream.failure() {
        return Err(site_error("completion", failure));
    }
    let decode_tokens_per_second = match (first_token_at, last_token_at) {
        (Some(first), Some(last)) if decoded_tokens >= FEWEST_TOKENS_WORTH_TIMING => {
            let seconds = last.duration_since(first).as_secs_f64();
            (seconds > 0.0).then(|| f64::from(decoded_tokens - 1) / seconds)
        }
        _ => None,
    };
    Ok(RunTiming {
        prompt_tokens: started.prompt_tokens,
        prompt_tokens_per_second: f64::from(started.prompt_tokens) / prompt_seconds,
        decoded_tokens,
        decode_tokens_per_second,
    })
}

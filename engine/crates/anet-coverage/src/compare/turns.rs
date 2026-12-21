//! A run in which the engines take turns (specs/0064, CMP-12): every
//! round starts each engine in turn, alone, gives it a warm-up pass and a
//! recorded pass, and stops it; the order rotates by one engine a round.

use super::client::{ChatCall, call};
use super::deep_at_once::DeepSamples;
use super::process::{EngineProcess, MemorySampler};
use super::record::{Better, Cell, EngineFacts, EngineRecord, ModelFacts, RECORD_FORMAT, measured};
use super::rerank::RerankSamples;
use super::target::Target;
use super::workloads::{Samples, WorkloadSettings};
use super::{CONCURRENCY_LEVELS, CompareError, OUTPUT_TOKEN_LIMIT};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const TIME_TO_FIRST_ANSWER_LIMIT: Duration = Duration::from_secs(900);

/// What `compare run` reads: the run's shared settings and every engine.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub model: String,
    pub model_sha256: String,
    pub quantisation: String,
    pub threads: u32,
    pub context_tokens_per_request: u32,
    pub requests_served_at_once: u32,
    pub rounds: usize,
    /// The same wait before every start, so the machine rests alike
    /// before every engine.
    pub pause_seconds: u64,
    pub out: PathBuf,
    pub logs: PathBuf,
    pub engines: Vec<PlannedEngine>,
    /// What the engines are asked; chat when the plan does not say.
    #[serde(default)]
    pub workload: PlanWorkload,
}

/// The requests of a run: the chat workloads of specs/0064, or the
/// rerank workload of specs/0149 (RRK-12) on a reranker.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanWorkload {
    #[default]
    Chat,
    Rerank,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannedEngine {
    pub name: String,
    pub version: String,
    pub revision: String,
    pub runtime: String,
    pub gpu: String,
    /// A shell command that starts the engine and keeps running while it
    /// serves.
    pub start: String,
    /// `unix:<path>` or `tcp:<loopback address>:<port>`.
    pub target: Option<String>,
    /// A file into which the engine writes its socket's path once it
    /// listens.
    pub target_file: Option<PathBuf>,
    /// A file the engine creates once it is set up; the start-up time is
    /// taken from then.
    pub ready_marker: Option<PathBuf>,
    pub request_model: String,
    /// The engine's own request fields that switch thinking off, sent with
    /// every request beside the prompt's `/no_think` (specs/0077, EFM-14):
    /// a model whose template ignores the tag still answers without
    /// reasoning where the engine has a field for it.
    pub no_thinking_fields: serde_json::Map<String, serde_json::Value>,
}

/// Where the engine listens: given, or written by the engine into a file
/// once it knows.
enum TargetSource {
    Known(Target),
    WrittenTo(PathBuf),
}

impl TargetSource {
    fn of(engine: &PlannedEngine) -> Result<Self, CompareError> {
        match (&engine.target, &engine.target_file) {
            (Some(target), None) => Ok(Self::Known(Target::parse(target)?)),
            (None, Some(file)) => Ok(Self::WrittenTo(file.clone())),
            _ => Err(CompareError::Plan(format!(
                "engine {} needs one of target and target_file",
                engine.name
            ))),
        }
    }

    fn now(&self) -> Result<Option<Target>, CompareError> {
        match self {
            Self::Known(target) => Ok(Some(target.clone())),
            Self::WrittenTo(file) => match std::fs::read_to_string(file) {
                Ok(path) => Ok(Some(Target::LocalSocket(PathBuf::from(path.trim())))),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(error) => Err(CompareError::Records(error)),
            },
        }
    }

    /// The file an earlier start wrote must not be taken for this start's.
    fn forget_earlier_start(&self) -> Result<(), CompareError> {
        match self {
            Self::Known(_) => Ok(()),
            Self::WrittenTo(file) => remove_if_present(file),
        }
    }
}

fn remove_if_present(file: &Path) -> Result<(), CompareError> {
    match std::fs::remove_file(file) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(CompareError::Records(error)),
    }
}

impl Plan {
    pub fn read(path: &Path) -> Result<Self, CompareError> {
        let text = std::fs::read(path).map_err(CompareError::Records)?;
        let plan: Self = serde_json::from_slice(&text)?;
        plan.check()?;
        Ok(plan)
    }

    fn check(&self) -> Result<(), CompareError> {
        if self.engines.is_empty() {
            return Err(CompareError::Plan("the plan names no engine".to_string()));
        }
        if self.rounds == 0 {
            return Err(CompareError::Plan(
                "a run needs at least one round".to_string(),
            ));
        }
        let mut names = BTreeSet::new();
        for engine in &self.engines {
            if !names.insert(engine.name.as_str()) {
                return Err(CompareError::Plan(format!(
                    "engine {} is named twice",
                    engine.name
                )));
            }
            // Parsing refuses an address that is not this machine's
            // before anything is started (CMP-2).
            TargetSource::of(engine)?;
        }
        Ok(())
    }
}

/// The engines' turns, round by round: each round starts one engine later
/// than the round before.
pub fn turn_order(engine_count: usize, rounds: usize) -> Vec<(usize, usize)> {
    (0..rounds)
        .flat_map(|round| (0..engine_count).map(move |turn| (round, (round + turn) % engine_count)))
        .collect()
}

/// What one engine gave over every round.
#[derive(Default)]
struct EngineSamples {
    workloads: Samples,
    deep_at_once: DeepSamples,
    rerank: RerankSamples,
    seconds_to_first_answer: Vec<f64>,
    peak_memory_bytes: Vec<Option<u64>>,
}

/// Asks for one token until the engine gives it. The clock starts when
/// the engine's process starts, or when `ready_marker` appears where one
/// is named.
async fn wait_for_first_answer(
    process: &mut EngineProcess,
    source: &TargetSource,
    ready_marker: Option<&Path>,
    workload: PlanWorkload,
    request_model: &str,
    no_thinking_fields: &serde_json::Map<String, serde_json::Value>,
    log: &Path,
) -> Result<(Target, f64), CompareError> {
    let mut clock_started_at = ready_marker.is_none().then_some(process.started_at);
    let probe = ChatCall {
        model: request_model.to_string(),
        user_text: "Say hello. /no_think".to_string(),
        output_token_limit: 4,
        answer_schema: None,
        no_thinking_fields: no_thinking_fields.clone(),
    };
    let deadline = Instant::now() + TIME_TO_FIRST_ANSWER_LIMIT;
    while Instant::now() < deadline {
        if process.has_ended()? {
            return Err(CompareError::EngineEnded(log.to_path_buf()));
        }
        if clock_started_at.is_none() && ready_marker.is_some_and(Path::exists) {
            clock_started_at = Some(Instant::now());
        }
        if let (Some(started_at), Some(target)) = (clock_started_at, source.now()?) {
            // A refused connection or an answer that is not 200 means
            // the engine is still starting. The answer's text is not
            // looked at: an engine that hides an empty thinking block
            // shows no text for so short an answer.
            let status = match workload {
                PlanWorkload::Chat => call(&target, &probe).await.map(|answer| answer.status),
                PlanWorkload::Rerank => super::rerank::probe(&target, request_model).await,
            };
            if let Ok(200) = status {
                return Ok((target, started_at.elapsed().as_secs_f64()));
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    Err(CompareError::NoAnswer(
        TIME_TO_FIRST_ANSWER_LIMIT,
        log.to_path_buf(),
    ))
}

/// One engine's turn: started, warmed, measured, stopped.
async fn take_turn(
    engine: &PlannedEngine,
    workload: PlanWorkload,
    round: usize,
    logs: &Path,
    samples: &mut EngineSamples,
) -> Result<(), CompareError> {
    let source = TargetSource::of(engine)?;
    source.forget_earlier_start()?;
    if let Some(marker) = &engine.ready_marker {
        remove_if_present(marker)?;
    }
    let log = logs.join(format!("{}.round-{}.log", engine.name, round + 1));
    let mut process = EngineProcess::start(&engine.start, &log)?;
    let measured_turn = async {
        let (target, seconds_to_first_answer) = wait_for_first_answer(
            &mut process,
            &source,
            engine.ready_marker.as_deref(),
            workload,
            &engine.request_model,
            &engine.no_thinking_fields,
            &log,
        )
        .await?;
        let settings = WorkloadSettings {
            model: engine.request_model.clone(),
            output_token_limit: OUTPUT_TOKEN_LIMIT,
            concurrency_levels: CONCURRENCY_LEVELS.to_vec(),
            no_thinking_fields: engine.no_thinking_fields.clone(),
        };
        let root_process = process.process_id();
        if workload == PlanWorkload::Rerank {
            let memory_sampler = MemorySampler::start(root_process);
            samples
                .rerank
                .take_round(&target, &engine.request_model)
                .await?;
            samples
                .seconds_to_first_answer
                .push(seconds_to_first_answer);
            samples.peak_memory_bytes.push(memory_sampler.finish());
            return Ok(());
        }
        let mut memory_sampler = None;
        samples
            .workloads
            .take_round(&target, &settings, round, || {
                memory_sampler = Some(MemorySampler::start(root_process));
            })
            .await?;
        samples
            .seconds_to_first_answer
            .push(seconds_to_first_answer);
        samples
            .peak_memory_bytes
            .push(memory_sampler.and_then(MemorySampler::finish));
        // After the memory figure is taken, so that figure stays the
        // peak with the short requests, as its row says.
        samples
            .deep_at_once
            .take_round(&target, &settings, round)
            .await?;
        Ok::<(), CompareError>(())
    }
    .await;
    let stopped = process.stop();
    measured_turn?;
    stopped
}

fn record_of(
    plan: &Plan,
    engine: &PlannedEngine,
    samples: EngineSamples,
) -> Result<EngineRecord, CompareError> {
    let mut results = match plan.workload {
        PlanWorkload::Chat => {
            let mut results = samples.workloads.summarise()?;
            samples.deep_at_once.summarise_into(&mut results);
            results
        }
        PlanWorkload::Rerank => samples.rerank.summarise(),
    };
    results.cells.insert(
        "start.first_answer".to_string(),
        measured(&samples.seconds_to_first_answer, "s", Better::Lower),
    );
    let peaks: Option<Vec<f64>> = samples
        .peak_memory_bytes
        .iter()
        .map(|peak| peak.map(|bytes| bytes as f64 / (1024.0 * 1024.0)))
        .collect();
    let peak_cell = match peaks {
        Some(mebibytes) => measured(&mebibytes, "MiB", Better::Lower),
        None => Cell::Unavailable {
            reason: "the engine's processes could not be sampled".to_string(),
        },
    };
    results.cells.insert("memory.peak".to_string(), peak_cell);
    Ok(EngineRecord {
        format: RECORD_FORMAT,
        engine: EngineFacts {
            name: engine.name.clone(),
            version: engine.version.clone(),
            source_revision: engine.revision.clone(),
            start_command: engine.start.clone(),
            runtime_under_it: engine.runtime.clone(),
            gpu: engine.gpu.clone(),
        },
        model: ModelFacts {
            name: plan.model.clone(),
            file_sha256: plan.model_sha256.clone(),
            quantisation: plan.quantisation.clone(),
        },
        machine: crate::machine(),
        threads: plan.threads,
        context_tokens_per_request: plan.context_tokens_per_request,
        requests_served_at_once: plan.requests_served_at_once,
        recorded_passes: plan.rounds,
        cells: results.cells,
        notes: results.notes,
    })
}

/// Runs every round and returns one record per engine, in the plan's
/// order.
pub async fn run_plan(plan: &Plan) -> Result<Vec<EngineRecord>, CompareError> {
    std::fs::create_dir_all(&plan.logs).map_err(CompareError::EngineLog)?;
    let mut samples: Vec<EngineSamples> = plan
        .engines
        .iter()
        .map(|_| EngineSamples::default())
        .collect();
    for (round, index) in turn_order(plan.engines.len(), plan.rounds) {
        let engine = &plan.engines[index];
        tokio::time::sleep(Duration::from_secs(plan.pause_seconds)).await;
        eprintln!(
            "anet-coverage: round {} of {}: {}",
            round + 1,
            plan.rounds,
            engine.name
        );
        take_turn(
            engine,
            plan.workload,
            round,
            &plan.logs,
            &mut samples[index],
        )
        .await?;
    }
    plan.engines
        .iter()
        .zip(samples)
        .map(|(engine, engine_samples)| record_of(plan, engine, engine_samples))
        .collect()
}

#[cfg(test)]
#[path = "turns_tests.rs"]
mod tests;

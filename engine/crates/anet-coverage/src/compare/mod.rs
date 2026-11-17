//! `anet-coverage compare`: anet beside other engines, measured by one
//! load generator over the chat route they share (specs/0064).

mod anet_site;
mod chart;
mod client;
mod process;
mod record;
mod table;
mod target;
mod workloads;

use anet_trust::ServePriority;
use client::{ChatCall, call};
use process::{EngineProcess, MemorySampler};
use record::{Better, Cell, EngineFacts, EngineRecord, ModelFacts, RECORD_FORMAT};
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use target::Target;
use workloads::WorkloadSettings;

const USAGE: &str = "\
anet-coverage compare run --engine <name> --engine-version <text> --revision <text> \\
    --runtime <text> --gpu <text> --start <shell command> (--target <unix:path|tcp:127.0.0.1:port> | --target-file <file>) \\
    [--ready-marker <file>] --request-model <name> --model <label> --model-sha256 <hex> --quantisation <text> \\
    --threads <n> --context <tokens for each request> --at-once <n> --out <folder> --log <file> [--passes <n>]
anet-coverage compare serve-anet --socket-file <file> --ready-marker <file> --threads <n> --at-once <n> --context <tokens> \\
    --priority <idle|normal>
anet-coverage compare table <folder>";

const TIME_TO_FIRST_ANSWER_LIMIT: Duration = Duration::from_secs(900);
const OUTPUT_TOKEN_LIMIT: u32 = 128;
const CONCURRENCY_LEVELS: [usize; 2] = [4, 16];

#[derive(Debug, thiserror::Error)]
pub enum CompareError {
    #[error("{0}\n\n{USAGE}")]
    Usage(String),
    #[error("A target is `unix:<path>` or `tcp:<loopback address>:<port>`, not {0:?}")]
    TargetForm(String),
    #[error("{0} is not a loopback address; the comparison connects to this machine only")]
    NotLoopback(std::net::SocketAddr),
    #[error("Could not connect to the engine: {0}")]
    Connect(#[source] std::io::Error),
    #[error("The engine's HTTP answer could not be read: {0}")]
    Http(#[source] hyper::Error),
    #[error("Could not build the request: {0}")]
    Request(String),
    #[error("An event of the engine's stream is not JSON: {0}")]
    StreamEvent(String),
    #[error("A request's task ended before its answer")]
    CallAborted,
    #[error("The answer schema of the comparison is not a valid schema: {0}")]
    Schema(String),
    #[error("Could not write the engine's log or marker file: {0}")]
    EngineLog(#[source] std::io::Error),
    #[error("Could not start, watch or stop the engine: {0}")]
    EngineStart(#[source] std::io::Error),
    #[error("Could not list the machine's processes: {0}")]
    ProcessListing(#[source] std::io::Error),
    #[cfg(not(unix))]
    #[error("Starting an engine is only built for Unix")]
    UnsupportedHere,
    #[error("The engine's start command ended before it answered; see {0}")]
    EngineEnded(PathBuf),
    #[error("The engine gave no answer within {0:?}; see {1}")]
    NoAnswer(Duration, PathBuf),
    #[error("anet's site could not be set up or served: {0}")]
    AnetSite(String),
    #[error("Could not read or write the records: {0}")]
    Records(#[source] std::io::Error),
    #[error("{0} holds no record")]
    NoRecords(PathBuf),
    #[error("A record is not what this version writes: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Could not format the table: {0}")]
    Format(#[from] std::fmt::Error),
}

struct Flags(BTreeMap<String, String>);

impl Flags {
    fn parse(arguments: &[String]) -> Result<Self, CompareError> {
        let mut flags = BTreeMap::new();
        let mut rest = arguments.iter();
        while let Some(name) = rest.next() {
            let Some(name) = name.strip_prefix("--") else {
                return Err(CompareError::Usage(format!("{name:?} is not an option")));
            };
            let value = rest
                .next()
                .ok_or_else(|| CompareError::Usage(format!("--{name} needs a value")))?;
            flags.insert(name.to_string(), value.clone());
        }
        Ok(Self(flags))
    }

    fn text(&self, name: &str) -> Result<String, CompareError> {
        self.0
            .get(name)
            .cloned()
            .ok_or_else(|| CompareError::Usage(format!("--{name} is missing")))
    }

    fn optional(&self, name: &str) -> Option<String> {
        self.0.get(name).cloned()
    }

    fn number<T: std::str::FromStr>(&self, name: &str) -> Result<T, CompareError> {
        let text = self.text(name)?;
        text.parse()
            .map_err(|_| CompareError::Usage(format!("--{name} must be a number, not {text:?}")))
    }
}

pub fn run(arguments: &[String]) -> Result<(), CompareError> {
    match arguments.first().map(String::as_str) {
        Some("run") => run_engine(&Flags::parse(&arguments[1..])?),
        Some("serve-anet") => {
            let flags = Flags::parse(&arguments[1..])?;
            anet_site::serve(&anet_site::AnetSiteOptions {
                socket_file: PathBuf::from(flags.text("socket-file")?),
                ready_marker: PathBuf::from(flags.text("ready-marker")?),
                threads: flags.number::<NonZeroU32>("threads")?,
                requests_at_once: flags.number("at-once")?,
                context_tokens_per_request: flags.number("context")?,
                compute_priority: match flags.text("priority")?.as_str() {
                    "idle" => ServePriority::Idle,
                    "normal" => ServePriority::Normal,
                    other => {
                        return Err(CompareError::Usage(format!(
                            "--priority must be idle or normal, not {other:?}"
                        )));
                    }
                },
            })
        }
        Some("table") => {
            let folder = arguments
                .get(1)
                .ok_or_else(|| CompareError::Usage("table needs a folder".to_string()))?;
            let findings = table::write(Path::new(folder))?;
            eprintln!(
                "anet-coverage: {} is first or level in every row but {}",
                table::OUR_ENGINE,
                findings.len()
            );
            for finding in findings {
                eprintln!(
                    "anet-coverage: {}: {}: {} leads with {}; anet has {}",
                    finding.model,
                    finding.row,
                    finding.leader,
                    finding.leader_figure,
                    finding.our_figure
                );
            }
            Ok(())
        }
        _ => Err(CompareError::Usage(
            "compare needs one of run, serve-anet, table".to_string(),
        )),
    }
}

/// Where the engine listens: given, or written by the engine into a file
/// once it knows.
enum TargetSource {
    Known(Target),
    WrittenTo(PathBuf),
}

impl TargetSource {
    fn from_flags(flags: &Flags) -> Result<Self, CompareError> {
        match (flags.optional("target"), flags.optional("target-file")) {
            (Some(target), None) => Ok(Self::Known(Target::parse(&target)?)),
            (None, Some(file)) => Ok(Self::WrittenTo(PathBuf::from(file))),
            _ => Err(CompareError::Usage(
                "give one of --target and --target-file".to_string(),
            )),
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
}

struct FirstAnswer {
    target: Target,
    seconds_from_start: f64,
}

/// Asks for one token until the engine gives it. The clock starts when
/// the engine's process starts, or when `ready_marker` appears where one
/// is named.
async fn wait_for_first_answer(
    engine: &mut EngineProcess,
    source: &TargetSource,
    ready_marker: Option<&Path>,
    request_model: &str,
    log: &Path,
) -> Result<FirstAnswer, CompareError> {
    let mut clock_started_at = ready_marker.is_none().then_some(engine.started_at);
    let probe = ChatCall {
        model: request_model.to_string(),
        user_text: "Say hello. /no_think".to_string(),
        output_token_limit: 4,
        answer_schema: None,
    };
    let deadline = Instant::now() + TIME_TO_FIRST_ANSWER_LIMIT;
    while Instant::now() < deadline {
        if engine.has_ended()? {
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
            if let Ok(answer) = call(&target, &probe).await
                && answer.status == 200
            {
                return Ok(FirstAnswer {
                    target,
                    seconds_from_start: started_at.elapsed().as_secs_f64(),
                });
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    Err(CompareError::NoAnswer(
        TIME_TO_FIRST_ANSWER_LIMIT,
        log.to_path_buf(),
    ))
}

async fn measure(
    engine: &mut EngineProcess,
    flags: &Flags,
    log: &Path,
) -> Result<EngineRecord, CompareError> {
    let request_model = flags.text("request-model")?;
    let ready_marker = flags.optional("ready-marker").map(PathBuf::from);
    let first_answer = wait_for_first_answer(
        engine,
        &TargetSource::from_flags(flags)?,
        ready_marker.as_deref(),
        &request_model,
        log,
    )
    .await?;
    let settings = WorkloadSettings {
        model: request_model,
        recorded_passes: flags
            .optional("passes")
            .map_or(Ok(5), |_| flags.number("passes"))?,
        output_token_limit: OUTPUT_TOKEN_LIMIT,
        concurrency_levels: CONCURRENCY_LEVELS.to_vec(),
    };
    let mut memory_sampler = None;
    let root_process = engine.process_id();
    let mut results = workloads::run_all(&first_answer.target, &settings, || {
        memory_sampler = Some(MemorySampler::start(root_process));
    })
    .await?;
    let single_run = |value: f64, unit: &str| Cell::Measured {
        median: value,
        lowest: value,
        highest: value,
        unit: unit.to_string(),
        better: Better::Lower,
    };
    results.cells.insert(
        "start.first_answer".to_string(),
        single_run(first_answer.seconds_from_start, "s"),
    );
    let peak_cell = match memory_sampler.and_then(MemorySampler::finish) {
        Some(bytes) => single_run(bytes as f64 / (1024.0 * 1024.0), "MiB"),
        None => Cell::Unavailable {
            reason: "the engine's processes could not be sampled".to_string(),
        },
    };
    results.cells.insert("memory.peak".to_string(), peak_cell);
    Ok(EngineRecord {
        format: RECORD_FORMAT,
        engine: EngineFacts {
            name: flags.text("engine")?,
            version: flags.text("engine-version")?,
            source_revision: flags.text("revision")?,
            start_command: flags.text("start")?,
            runtime_under_it: flags.text("runtime")?,
            gpu: flags.text("gpu")?,
        },
        model: ModelFacts {
            name: flags.text("model")?,
            file_sha256: flags.text("model-sha256")?,
            quantisation: flags.text("quantisation")?,
        },
        machine: crate::machine(),
        threads: flags.number("threads")?,
        context_tokens_per_request: flags.number("context")?,
        requests_served_at_once: flags.number("at-once")?,
        recorded_passes: settings.recorded_passes,
        cells: results.cells,
        notes: results.notes,
    })
}

fn run_engine(flags: &Flags) -> Result<(), CompareError> {
    let out = PathBuf::from(flags.text("out")?);
    let log = PathBuf::from(flags.text("log")?);
    std::fs::create_dir_all(&out).map_err(CompareError::Records)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(CompareError::EngineStart)?;
    let mut engine = EngineProcess::start(&flags.text("start")?, &log)?;
    let measured = runtime.block_on(measure(&mut engine, flags, &log));
    let stopped = engine.stop();
    let record = measured?;
    stopped?;
    let path = out.join(format!("{}.{}.json", record.model.name, record.engine.name));
    std::fs::write(&path, serde_json::to_vec_pretty(&record)?).map_err(CompareError::Records)?;
    eprintln!("anet-coverage: wrote {}", path.display());
    Ok(())
}

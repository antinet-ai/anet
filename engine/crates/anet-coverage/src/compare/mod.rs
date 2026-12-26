//! `anet-coverage compare`: anet beside other engines, measured by one
//! load generator over the chat route they share (specs/0064), or over
//! the rerank route (specs/0149, RRK-12).

mod anet_site;
mod chart;
mod client;
mod deep_at_once;
mod process;
mod record;
mod rerank;
#[cfg(test)]
mod stub_engine;
mod table;
mod target;
mod turns;
mod workloads;

use anet_trust::ServePriority;
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::time::Duration;

const USAGE: &str = "\
anet-coverage compare run <plan.json>
anet-coverage compare serve-anet --socket-file <file> --ready-marker <file> --threads <n> --at-once <n> --context <tokens> \\
    --priority <idle|normal> [--prefix-store-megabytes <n>] [--reranker <gguf>] \\
    [--drafter <gguf>] [--draft-tokens <n>]
anet-coverage compare table <folder>";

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
    #[error("The plan cannot be run: {0}")]
    Plan(String),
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

    fn number<T: std::str::FromStr>(&self, name: &str) -> Result<T, CompareError> {
        let text = self.text(name)?;
        text.parse()
            .map_err(|_| CompareError::Usage(format!("--{name} must be a number, not {text:?}")))
    }

    fn optional_text(&self, name: &str) -> Option<String> {
        self.0.get(name).cloned()
    }

    fn optional_number<T: std::str::FromStr>(&self, name: &str) -> Result<Option<T>, CompareError> {
        if !self.0.contains_key(name) {
            return Ok(None);
        }
        self.number(name).map(Some)
    }
}

pub fn run(arguments: &[String]) -> Result<(), CompareError> {
    match arguments.first().map(String::as_str) {
        Some("run") => {
            let plan = arguments
                .get(1)
                .ok_or_else(|| CompareError::Usage("run needs a plan file".to_string()))?;
            run_plan(Path::new(plan))
        }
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
                prefix_store_megabytes: flags.optional_number("prefix-store-megabytes")?,
                reranker: flags.optional_text("reranker").map(PathBuf::from),
                drafter: flags.optional_text("drafter").map(PathBuf::from),
                draft_tokens: flags.optional_number("draft-tokens")?,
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

fn run_plan(plan_path: &Path) -> Result<(), CompareError> {
    let plan = turns::Plan::read(plan_path)?;
    std::fs::create_dir_all(&plan.out).map_err(CompareError::Records)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(CompareError::EngineStart)?;
    for record in runtime.block_on(turns::run_plan(&plan))? {
        let path = plan
            .out
            .join(format!("{}.{}.json", record.model.name, record.engine.name));
        std::fs::write(&path, serde_json::to_vec_pretty(&record)?)
            .map_err(CompareError::Records)?;
        eprintln!("anet-coverage: wrote {}", path.display());
    }
    Ok(())
}

#[cfg(test)]
#[path = "flags_tests.rs"]
mod flags_tests;

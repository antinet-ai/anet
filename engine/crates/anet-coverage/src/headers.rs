//! `anet-coverage headers`: whether the runtime sets up each model of a
//! list from the headers of its published files, read as a pull reads them
//! and with no weight, and what it says the model takes (specs/0192,
//! FAM-6). A developer's tool: it connects to the hub, which the service
//! never does.

use crate::build_facts::{engine_commit, lm_binding_version};
use crate::speed::site_error;
use crate::{CoverageError, io_error};
use anet_explain::EngineBudget;
use anet_explain::llm::FlashAttention;
use anet_explain::measure::{
    ContextPair, MeasureError, MeasuredModel, Measurer, Question, WeightsPlace,
};
use anet_explain::memory::{ContextLayout, HeaderFacts};
use anet_gguf::GgufHeader;
use anet_pull::{HttpsClient, ModelReference};
use anet_serve::measuring::{MEASURE_COMMAND, MeasuringProcess};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// The contexts whose memory is recorded, each no longer than the model
/// was trained for.
const CONTEXT_TOKENS: [u32; 2] = [8_192, 65_536];
const DEFAULT_THREADS: u32 = 4;
/// Room for the measuring process, which holds a few hundred MiB at most.
const BUDGET_BYTES: u64 = 2 << 30;
const RUN_FILE: &str = "run.json";
const TABLE_FILE: &str = "results.md";
const LOCAL_PREFIX: &str = "file:";

struct Options {
    list: PathBuf,
    anet: PathBuf,
    out: PathBuf,
    threads: u32,
}

/// One line of the list: what the record calls the model, and where its
/// files are.
#[derive(Debug, PartialEq, Eq)]
struct Listed {
    label: String,
    reference: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FileRecord {
    name: String,
    file_bytes: u64,
    /// What was read of it: everything before its weights.
    header_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ContextRecord {
    tokens: u32,
    cache_bytes: u64,
    state_bytes: u64,
    compute_bytes: u64,
}

/// What the runtime made of the headers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
enum RuntimeAnswer {
    SetUp {
        weights_bytes: u64,
        contexts: Vec<ContextRecord>,
    },
    /// The runtime's own reason.
    Refused { reason: String },
    /// The measuring process gave no answer, which refuses the model too
    /// (FAM-18).
    NoAnswer { reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HeaderRecord {
    label: String,
    reference: String,
    files: Vec<FileRecord>,
    architecture: Option<String>,
    /// Why the headers could not be read, where they could not.
    not_read: Option<String>,
    runtime: Option<RuntimeAnswer>,
    /// Why anet refuses the model before the runtime is asked, where it
    /// does.
    anet_refuses: Option<String>,
    seconds: f64,
}

/// What every record of one run shares.
#[derive(Debug, Serialize, Deserialize)]
struct RunRecord {
    recorded_at: String,
    engine_commit: String,
    /// Together with the commit it fixes the runtime's source.
    runtime: String,
    os: String,
    architecture: String,
    threads: u32,
}

fn parse(arguments: &[String]) -> Result<Options, CoverageError> {
    let usage = |what: &str| CoverageError::Usage(what.to_string());
    let (mut list, mut anet, mut out, mut threads) = (None, None, None, DEFAULT_THREADS);
    let mut rest = arguments.iter();
    while let Some(argument) = rest.next() {
        let mut value = |name: &str| {
            rest.next()
                .cloned()
                .ok_or_else(|| usage(&format!("{name} needs a value")))
        };
        match argument.as_str() {
            "--anet" => anet = Some(PathBuf::from(value("--anet")?)),
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--threads" => {
                threads = value("--threads")?
                    .parse()
                    .ok()
                    .filter(|threads| *threads > 0)
                    .ok_or_else(|| usage("--threads takes a number above 0"))?;
            }
            other if other.starts_with("--") => {
                return Err(usage(&format!("unknown option {other}")));
            }
            other if list.is_none() => list = Some(PathBuf::from(other)),
            other => return Err(usage(&format!("unexpected argument {other}"))),
        }
    }
    Ok(Options {
        list: list.ok_or_else(|| usage("headers needs a list file"))?,
        anet: anet.ok_or_else(|| usage("headers needs --anet <anet program>"))?,
        out: out.ok_or_else(|| usage("headers needs --out <results directory>"))?,
        threads,
    })
}

/// The models of a list: `label | reference` on each line, a line that is
/// empty or starts with `#` left out.
fn listed(text: &str) -> Result<Vec<Listed>, CoverageError> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let (label, reference) = line.split_once('|').ok_or_else(|| {
                CoverageError::Usage(format!(
                    "the list's line {line:?} is not `label | reference`"
                ))
            })?;
            Ok(Listed {
                label: label.trim().to_string(),
                reference: reference.trim().to_string(),
            })
        })
        .collect()
}

/// The header of each file of a model in order, each with the file's name.
type ReadHeaders = Vec<(String, GgufHeader)>;

/// The `.gguf` files of a folder in the order of their names, or the one
/// file.
fn local_headers(place: &Path) -> Result<ReadHeaders, String> {
    let mut files = if place.is_dir() {
        std::fs::read_dir(place)
            .map_err(|error| error.to_string())?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?
    } else {
        vec![place.to_path_buf()]
    };
    files.retain(|file| file.extension().is_some_and(|ending| ending == "gguf"));
    files.sort();
    if files.is_empty() {
        return Err(format!("{} holds no .gguf file", place.display()));
    }
    files
        .iter()
        .map(|file| {
            let name = file
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            anet_gguf::read(file)
                .map(|header| (name, header))
                .map_err(|error| format!("{}: {error}", file.display()))
        })
        .collect()
}

/// The headers of a published model, found and read as `anet pull` does.
async fn published_headers(client: &HttpsClient, reference: &str) -> Result<ReadHeaders, String> {
    let reference = ModelReference::parse(reference).map_err(|error| error.to_string())?;
    let model = anet_pull::resolve(&reference, client)
        .await
        .map_err(|error| error.to_string())?;
    if model.are_pieces {
        let joined = anet_pull::read_joined_header(client, &model.files)
            .await
            .map_err(|error| error.to_string())?
            .ok_or("the first piece does not hold the whole header")?;
        let name = model.files.first().map(|file| file.file.clone());
        return Ok(vec![(name.unwrap_or_default(), joined)]);
    }
    let headers = anet_pull::read_headers(client, &model.files)
        .await
        .map_err(|error| error.to_string())?;
    Ok(model
        .files
        .iter()
        .map(|file| file.file.clone())
        .zip(headers)
        .collect())
}

fn file_records(headers: &ReadHeaders) -> Vec<FileRecord> {
    headers
        .iter()
        .flat_map(|(name, header)| header.files.iter().map(move |file| (name, file)))
        .map(|(name, file)| FileRecord {
            name: name.clone(),
            file_bytes: file.file_bytes(),
            header_bytes: file.bytes().len() as u64,
        })
        .collect()
}

/// What the measurer says of the whole model's header.
fn runtime_answer(measurer: &dyn Measurer, header: &GgufHeader, threads: u32) -> RuntimeAnswer {
    let trained_tokens = HeaderFacts::of(header).map_or(u32::MAX, |facts| facts.context_length);
    let mut tokens: Vec<u32> = CONTEXT_TOKENS
        .iter()
        .map(|tokens| (*tokens).min(trained_tokens))
        .collect();
    tokens.dedup();
    let question = Question {
        model: MeasuredModel {
            files: header.files.clone(),
            place: WeightsPlace::Cpu { repack: true },
        },
        drafter: None,
        contexts: tokens
            .iter()
            .map(|tokens| ContextLayout::chat(*tokens, NonZeroU32::MIN, FlashAttention::On))
            .map(ContextPair::alone)
            .collect(),
        threads,
    };
    match measurer.measure(&question) {
        Ok(measurement) => RuntimeAnswer::SetUp {
            weights_bytes: measurement.weights.sides.total(),
            contexts: tokens
                .iter()
                .zip(&measurement.contexts)
                .map(|(tokens, pair)| ContextRecord {
                    tokens: *tokens,
                    cache_bytes: pair.target.cache.total(),
                    state_bytes: pair.target.state.total(),
                    compute_bytes: pair.target.compute.total(),
                })
                .collect(),
        },
        Err(MeasureError::Refused { reason, .. }) => RuntimeAnswer::Refused { reason },
        Err(error) => RuntimeAnswer::NoAnswer {
            reason: error.to_string(),
        },
    }
}

/// Why anet itself would not take the model, whatever the runtime says.
fn anet_refusal(header: &GgufHeader) -> Option<String> {
    let served = HeaderFacts::of(header).and_then(|facts| facts.check_served());
    if let Err(error) = served {
        return Some(error.to_string());
    }
    anet_gguf::experts::expert_layout(header)
        .err()
        .map(|error| error.to_string())
}

fn record_of(
    listed: &Listed,
    read: Result<ReadHeaders, String>,
    measurer: &dyn Measurer,
    threads: u32,
) -> HeaderRecord {
    let started = Instant::now();
    let mut record = HeaderRecord {
        label: listed.label.clone(),
        reference: listed.reference.clone(),
        files: Vec::new(),
        architecture: None,
        not_read: None,
        runtime: None,
        anet_refuses: None,
        seconds: 0.0,
    };
    let merged = read.and_then(|headers| {
        record.files = file_records(&headers);
        let parts = headers.into_iter().map(|(_, header)| header).collect();
        anet_gguf::split::merge_split_parts(parts).map_err(|error| error.to_string())
    });
    match merged {
        Err(reason) => record.not_read = Some(reason),
        Ok(header) => {
            record.architecture = header
                .string("general.architecture")
                .ok()
                .flatten()
                .map(str::to_string);
            record.runtime = Some(runtime_answer(measurer, &header, threads));
            record.anet_refuses = anet_refusal(&header);
        }
    }
    record.seconds = started.elapsed().as_secs_f64();
    record
}

fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

fn mebibytes(bytes: u64) -> String {
    format!("{} MiB", bytes.div_ceil(1 << 20))
}

/// The table of a run, one row for each model in the order of the list.
fn table(run: &RunRecord, records: &[HeaderRecord]) -> String {
    let mut text = format!(
        "# Published models set up from their headers\n\n\
         Recorded {} with the engine at `{}` ({}), on {} {}, processor only, {} threads. \
         Only the headers were read. The cache is that of one chat, with the window only \
         where a model has one.\n\n\
         | Model | Architecture | Files | Published | Read | Runtime | Weights | Cache | anet |\n\
         |---|---|---|---|---|---|---|---|---|\n",
        run.recorded_at, run.engine_commit, run.runtime, run.os, run.architecture, run.threads
    );
    for record in records {
        let published: u64 = record.files.iter().map(|file| file.file_bytes).sum();
        let read: u64 = record.files.iter().map(|file| file.header_bytes).sum();
        let (runtime, weights, cache) = match (&record.not_read, &record.runtime) {
            (Some(reason), _) => (format!("not read: {reason}"), String::new(), String::new()),
            (
                None,
                Some(RuntimeAnswer::SetUp {
                    weights_bytes,
                    contexts,
                }),
            ) => (
                "sets it up".to_string(),
                gigabytes(*weights_bytes),
                contexts
                    .iter()
                    .map(|context| {
                        format!(
                            "{} at {}",
                            mebibytes(context.cache_bytes + context.state_bytes),
                            context.tokens
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", "),
            ),
            (None, Some(RuntimeAnswer::Refused { reason })) => {
                (format!("refused: {reason}"), String::new(), String::new())
            }
            (None, Some(RuntimeAnswer::NoAnswer { reason })) => {
                (format!("no answer: {reason}"), String::new(), String::new())
            }
            (None, None) => (String::new(), String::new(), String::new()),
        };
        let anet = match &record.anet_refuses {
            Some(reason) => format!("refuses: {reason}"),
            None if record.not_read.is_some() => String::new(),
            None => "takes it".to_string(),
        };
        // A reason may hold the character that ends a cell.
        let cell = |text: &str| text.replace('|', "/");
        let _ = writeln!(
            text,
            "| {} | {} | {} | {} | {:.1} MB | {} | {} | {} | {} |",
            cell(&record.label),
            record
                .architecture
                .as_deref()
                .map_or(String::new(), |name| format!("`{}`", cell(name))),
            record.files.len(),
            gigabytes(published),
            read as f64 / 1e6,
            cell(&runtime),
            weights,
            cache,
            cell(&anet),
        );
    }
    text
}

/// A name for a record's file that holds nothing but letters, digits and
/// dashes.
fn file_stem(label: &str) -> String {
    let mut stem = String::new();
    for letter in label.chars() {
        if letter.is_ascii_alphanumeric() || letter == '.' {
            stem.push(letter.to_ascii_lowercase());
        } else if !stem.ends_with('-') {
            stem.push('-');
        }
    }
    stem.trim_matches('-').to_string()
}

pub(crate) fn run(arguments: &[String]) -> Result<bool, CoverageError> {
    let options = parse(arguments)?;
    let list = std::fs::read_to_string(&options.list).map_err(io_error("read", &options.list))?;
    let listed = listed(&list)?;
    std::fs::create_dir_all(&options.out).map_err(io_error("create", &options.out))?;
    let budget = EngineBudget::new(BUDGET_BYTES, NonZeroU32::MIN)
        .map_err(|error| site_error("the budget of the measuring process", error))?;
    // The process is started in another folder, so its program is named
    // from the root.
    let anet = options
        .anet
        .canonicalize()
        .map_err(io_error("find", &options.anet))?;
    let measurer = MeasuringProcess::new(
        anet,
        vec![MEASURE_COMMAND.into()],
        Arc::clone(&budget),
    );
    let run = RunRecord {
        recorded_at: chrono::Utc::now().to_rfc3339(),
        engine_commit: engine_commit()?,
        runtime: lm_binding_version()?,
        os: std::env::consts::OS.to_string(),
        architecture: std::env::consts::ARCH.to_string(),
        threads: options.threads,
    };
    let reading = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| site_error("the runtime that reads the hub", error))?;
    let mut client = None;
    let mut records = Vec::with_capacity(listed.len());
    for model in &listed {
        eprintln!("anet-coverage: {}", model.label);
        let read = match model.reference.strip_prefix(LOCAL_PREFIX) {
            Some(place) => local_headers(Path::new(place)),
            None => {
                if client.is_none() {
                    client = Some(
                        HttpsClient::new()
                            .map_err(|error| site_error("the connection to the hub", error))?,
                    );
                }
                let client = client.as_ref().expect("made above");
                reading.block_on(published_headers(client, &model.reference))
            }
        };
        let record = record_of(model, read, &measurer, options.threads);
        let path = options
            .out
            .join(format!("{}.json", file_stem(&model.label)));
        std::fs::write(&path, serde_json::to_vec_pretty(&record)?)
            .map_err(io_error("write", &path))?;
        records.push(record);
    }
    let run_path = options.out.join(RUN_FILE);
    std::fs::write(&run_path, serde_json::to_vec_pretty(&run)?)
        .map_err(io_error("write", &run_path))?;
    let table_path = options.out.join(TABLE_FILE);
    std::fs::write(&table_path, table(&run, &records)).map_err(io_error("write", &table_path))?;
    eprintln!("anet-coverage: {}", table_path.display());
    Ok(records.iter().all(|record| record.not_read.is_none()))
}

#[cfg(test)]
#[path = "headers_tests.rs"]
mod tests;

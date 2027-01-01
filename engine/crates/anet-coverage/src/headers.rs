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
use std::fmt::Write as _;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The contexts whose memory is recorded, each no longer than the model
/// was trained for.
const CONTEXT_TOKENS: [u32; 2] = [8_192, 65_536];
const DEFAULT_THREADS: u32 = 4;
/// Room for the measuring process, which holds a few hundred MiB at most.
const BUDGET_BYTES: u64 = 2 << 30;
const RUN_FILE: &str = "run.json";
const TABLE_FILE: &str = "results.md";
const LOCAL_PREFIX: &str = "file:";
/// The folder of a run's results that holds each model's chat template.
const TEMPLATES_FOLDER: &str = "templates";
const CHAT_TEMPLATE_KEY: &str = "tokenizer.chat_template";
/// The list of the kept headers, which a later run reads instead of the hub.
const KEPT_LIST: &str = "kept.list";

#[path = "headers_record.rs"]
mod record;

use record::{ContextRecord, FileRecord, HeaderRecord, RunRecord, RuntimeAnswer, file_stem, table};

struct Options {
    list: PathBuf,
    anet: PathBuf,
    out: PathBuf,
    threads: u32,
    /// Between two models that are read from the hub, which refuses an
    /// address that asks too often.
    pause: Duration,
    /// Where the headers that were read are kept, each in a file of its
    /// model's full size with nothing behind the header.
    keep: Option<PathBuf>,
}

/// One line of the list: what the record calls the model, and where its
/// files are.
#[derive(Debug, PartialEq, Eq)]
struct Listed {
    label: String,
    reference: String,
}

fn parse(arguments: &[String]) -> Result<Options, CoverageError> {
    let usage = |what: &str| CoverageError::Usage(what.to_string());
    let (mut list, mut anet, mut out, mut threads) = (None, None, None, DEFAULT_THREADS);
    let mut pause = Duration::ZERO;
    let mut keep = None;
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
            "--keep-headers" => keep = Some(PathBuf::from(value("--keep-headers")?)),
            "--pause" => {
                pause = value("--pause")?
                    .parse()
                    .map(Duration::from_secs)
                    .map_err(|_| usage("--pause takes a number of seconds"))?;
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
        pause,
        keep,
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

/// Keeps what was read of each file of a model in `folder`, as a file of
/// the full size whose weights are a hole, and answers with the reference
/// that reads them again.
fn keep_headers(folder: &Path, headers: &ReadHeaders) -> Result<String, CoverageError> {
    std::fs::create_dir_all(folder).map_err(io_error("create", folder))?;
    for (index, (name, header)) in headers.iter().enumerate() {
        let [file] = header.files.as_slice() else {
            return Err(site_error(
                "keep the headers",
                format!("{name} was not read from one file"),
            ));
        };
        let base = Path::new(name)
            .file_name()
            .map(|base| base.to_string_lossy().into_owned())
            .unwrap_or_default();
        // The parts are read again in the order of their names.
        let path = folder.join(format!("{index:05}-{base}"));
        std::fs::write(&path, file.bytes()).map_err(io_error("write", &path))?;
        std::fs::File::options()
            .write(true)
            .open(&path)
            .and_then(|kept| kept.set_len(file.file_bytes()))
            .map_err(io_error("size", &path))?;
    }
    Ok(format!("{LOCAL_PREFIX}{}", folder.display()))
}

/// Writes the model's chat template where its header holds one.
fn write_template(out: &Path, stem: &str, header: &GgufHeader) -> Result<(), CoverageError> {
    let Ok(Some(template)) = header.string(CHAT_TEMPLATE_KEY) else {
        return Ok(());
    };
    let folder = out.join(TEMPLATES_FOLDER);
    std::fs::create_dir_all(&folder).map_err(io_error("create", &folder))?;
    let path = folder.join(format!("{stem}.jinja"));
    std::fs::write(&path, template).map_err(io_error("write", &path))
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

/// The record of a model, and its whole header where it could be read.
fn record_of(
    listed: &Listed,
    read: Result<ReadHeaders, String>,
    measurer: &dyn Measurer,
    threads: u32,
) -> (HeaderRecord, Option<GgufHeader>) {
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
    let header = match merged {
        Err(reason) => {
            record.not_read = Some(reason);
            None
        }
        Ok(header) => {
            record.architecture = header
                .string("general.architecture")
                .ok()
                .flatten()
                .map(str::to_string);
            record.runtime = Some(runtime_answer(measurer, &header, threads));
            record.anet_refuses = anet_refusal(&header);
            Some(header)
        }
    };
    record.seconds = started.elapsed().as_secs_f64();
    (record, header)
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
    let measurer = MeasuringProcess::new(anet, vec![MEASURE_COMMAND.into()], Arc::clone(&budget));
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
    let mut kept_list = String::new();
    for model in &listed {
        eprintln!("anet-coverage: {}", model.label);
        let stem = file_stem(&model.label);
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
                let read = reading.block_on(published_headers(client, &model.reference));
                std::thread::sleep(options.pause);
                read
            }
        };
        let is_from_the_hub = !model.reference.starts_with(LOCAL_PREFIX);
        if let (Some(keep), Ok(headers), true) = (&options.keep, &read, is_from_the_hub) {
            let reference = keep_headers(&keep.join(&stem), headers)?;
            let _ = writeln!(kept_list, "{} | {reference}", model.label);
        }
        let (record, header) = record_of(model, read, &measurer, options.threads);
        if let Some(header) = &header {
            write_template(&options.out, &stem, header)?;
        }
        let path = options.out.join(format!("{stem}.json"));
        std::fs::write(&path, serde_json::to_vec_pretty(&record)?)
            .map_err(io_error("write", &path))?;
        records.push(record);
    }
    if let Some(keep) = &options.keep {
        let path = keep.join(KEPT_LIST);
        std::fs::write(&path, kept_list).map_err(io_error("write", &path))?;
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

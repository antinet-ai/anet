//! Model coverage (specs/0021): every GGUF file given is signed, imported,
//! verified and loaded the way a site's model is, then asked to show that
//! the runtime's guarantees hold for it. One JSON record per model goes to
//! the results directory and `results.md` is regenerated from all of them.
//! No prompt or answer text is written anywhere (COV-10). The `decide`
//! mode does the same for decision models (specs/0024, `decide.rs`).

mod build_facts;
mod cache_precision;
mod compare;
mod decide;
mod speed;
mod speed_engine;
mod speed_shared;
mod speed_table;

use anet_explain::EngineBudget;
use anet_explain::chat::{AnswerPiece, Completion, CompletionRequest, Message};
use anet_explain::engine_loop::{EngineSettings, ModelEngine, RequestClass};
use anet_explain::errors::{LoadModelError, Refusal, RequestError};
use anet_explain::grammar_engine::GrammarSource;
use anet_explain::llm::{ComputeDevice, Model, get_model};
use anet_explain::memory::RepackCpu;
use anet_explain::sampler_config::{SampleStep, SamplerConfig, ShiftStep};
use anet_host::BudgetError;
use anet_test_support::{AccessFixture, private_directory};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{
    BundleKind, ModelRole, ModelStore, SecurityLog, SecurityLogConfig, Sha256Digest, SignerKeyPair,
    SiteKey, TrustAnchor, TrustAnchors,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const USAGE: &str = "usage:
  anet-coverage <gguf file or directory>... --out <results directory> [--threads <n>] [--context <tokens>] [--floor-mib <n>] [--no-repack]
  anet-coverage decide <onnx file or IR directory>... --runtime <unpacked OpenVINO archive> --out <results directory> [--threads <n>] [--allowance-mib <n>] [--device cpu|gpu|npu] [--one]
  anet-coverage cache-precision <gguf file> --texts <directory> --out <results directory> [--part divergence|retrieval|code|reasoning|speed] [--depth <tokens>] [--difficulty <n>] [--documents <n>] [--pilot] [--threads <n>] [--device cpu|gpu]
  anet-coverage cache-precision verdict <results directory>
  anet-coverage speed <gguf file or directory>... --out <results directory> [--threads <n>] [--no-repack]

Each GGUF file is signed, imported, verified and loaded through the chat
runtime's own path, checked, and recorded as <results directory>/<file stem>.json;
results.md there is regenerated from every record. The exit code is non-zero
when any model failed a check.";

const FLOOR_THREADS: u32 = 4;
const DEFAULT_CONTEXT: u32 = 2048;
const DEFAULT_FLOOR_MIB: u64 = 2048;
const WIDE_BUDGET: u64 = 16 << 30;
/// The runtime prints its buffer sizes with two decimals of a MiB, so an
/// exact estimate may differ from the printed size by half of 0.01 MiB.
const LOG_ROUNDING_BYTES: u64 = (1 << 20) / 200 + 1;
const ANSWER_CAP: u32 = 48;
const SCHEMA_CAP: u32 = 96;
const CONTROL_TOKEN_SAMPLE: usize = 8;
const SYSTEM_PROMPT: &str = "You are a concise assistant.";
const QUESTION: &str = "In one sentence, what does a pressure sensor on a pipeline measure?";
const SCHEMA_QUESTION: &str = "Is water wet? Answer as JSON with a string field named answer and a number field named confidence between 0 and 1.";

#[derive(Debug, thiserror::Error)]
enum CoverageError {
    #[error("{0}\n\n{USAGE}")]
    Usage(String),
    #[error("Could not set up the run at step {step}: {detail}")]
    Site { step: String, detail: String },
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Could not write the record: {0}")]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Compare(#[from] compare::CompareError),
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> CoverageError {
    let path = path.to_path_buf();
    move |source| CoverageError::Io {
        action,
        path,
        source,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Check {
    name: String,
    passed: bool,
    detail: String,
}

/// The memory estimate's parts, the runtime's own accounting from its log
/// lines, and the reservations (specs/0022, MEM-7).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct MemoryRecord {
    repack_enabled: bool,
    /// The CPU features the pinned the runtime was built with, which choose
    /// the repack set.
    repack_cpu: String,
    repacked_tensors: u32,
    estimated_weights_bytes: u64,
    estimated_repack_bytes: u64,
    estimated_kv_bytes: u64,
    estimated_recurrent_bytes: u64,
    estimated_compute_bytes: u64,
    estimated_output_bytes: u64,
    model_reservation_bytes: u64,
    context_reservation_bytes: u64,
    lm_model_size_bytes: u64,
    lm_mapped_bytes: u64,
    lm_repack_bytes: u64,
    lm_kv_bytes: u64,
    lm_compute_bytes: u64,
    /// The reservations over the runtime's mapped, repacked, cache and
    /// compute sizes together.
    reservation_over_runtime_total: f64,
}

/// The mixture-of-experts facts of a file, read from its header
/// (specs/0126, MOE-1). Expert bytes count each expert weight with its bias
/// and scale tensors; the repacked bytes are the CPU copies of the expert
/// weights under the record's repack setting.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ExpertRecord {
    expert_count: u32,
    experts_used: u32,
    expert_weight_bytes: u64,
    other_weight_bytes: u64,
    expert_repack_bytes: u64,
}

fn expert_record(file: &Path, repack: bool) -> Result<Option<ExpertRecord>, String> {
    let header = anet_gguf::read(file).map_err(|error| error.to_string())?;
    let Some(layout) =
        anet_gguf::experts::expert_layout(&header).map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    let (expert_tensors, other_tensors): (Vec<_>, Vec<_>) = header
        .tensors
        .iter()
        .cloned()
        .partition(|tensor| anet_gguf::experts::expert_tensor_layer(&tensor.name).is_some());
    let total = |tensors: &[anet_gguf::TensorInfo]| tensors.iter().map(|tensor| tensor.bytes).sum();
    let expert_weight_bytes = total(&expert_tensors);
    let other_weight_bytes = total(&other_tensors);
    let experts_only = anet_gguf::GgufHeader {
        tensors: expert_tensors,
        ..header
    };
    let expert_repack_bytes =
        anet_explain::memory::model_memory(&experts_only, &RepackCpu::of_build(), repack)
            .map_err(|error| error.to_string())?
            .repack;
    Ok(Some(ExpertRecord {
        expert_count: layout.count,
        experts_used: layout.used,
        expert_weight_bytes,
        other_weight_bytes,
        expert_repack_bytes,
    }))
}

fn experts_cell(record: &Record) -> String {
    match &record.experts {
        None => "none".to_string(),
        Some(experts) => format!(
            "{} of {}; experts {} MiB, rest {} MiB, repacked {} MiB",
            experts.experts_used,
            experts.expert_count,
            experts.expert_weight_bytes >> 20,
            experts.other_weight_bytes >> 20,
            experts.expert_repack_bytes >> 20
        ),
    }
}

/// One model's record (COV-2 to COV-9).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Record {
    file: String,
    file_bytes: u64,
    sha256: String,
    recorded_at: String,
    machine: String,
    threads: u32,
    context_tokens: u32,
    loaded: bool,
    load_error: Option<String>,
    architecture: Option<String>,
    name: Option<String>,
    file_type: Option<String>,
    quantisation: Option<String>,
    parameters: Option<u64>,
    tensor_bytes: Option<u64>,
    training_context: Option<u32>,
    vocabulary_size: Option<i32>,
    has_chat_template: Option<bool>,
    /// Whether the template accepts a system message; a model whose template
    /// raises on one is checked without it and recorded so (COV-3).
    #[serde(default)]
    system_role_supported: Option<bool>,
    fits_floor_budget: Option<bool>,
    floor_refusal_requested_bytes: Option<u64>,
    reserved_bytes: Option<u64>,
    memory_growth_bytes: Option<u64>,
    /// Resident growth counts the mapped weights the private growth leaves
    /// out (specs/0021 finding 1).
    #[serde(default)]
    resident_growth_bytes: Option<u64>,
    /// The estimate of specs/0022 beside the runtime's own logged sizes.
    #[serde(default)]
    memory: Option<MemoryRecord>,
    /// The file's experts, for a mixture-of-experts model (specs/0126).
    #[serde(default)]
    experts: Option<ExpertRecord>,
    prompt_tokens: Option<u32>,
    leading_bos: Option<u32>,
    control_tokens_tested: Option<u32>,
    control_tokens_refused: Option<u32>,
    answer_tokens: Option<u32>,
    finish_reason: Option<String>,
    first_token_ms: Option<f64>,
    tokens_per_second: Option<f64>,
    schema_answer_valid: Option<bool>,
    /// The projector beside the model, by digest, and what it reads
    /// (specs/0026, VIS-9).
    #[serde(default)]
    projector: Option<String>,
    #[serde(default)]
    media_supported: Vec<String>,
    #[serde(default)]
    vision: Option<MediaRecord>,
    #[serde(default)]
    audio: Option<MediaRecord>,
    checks: Vec<Check>,
}

/// One medium's round trip through the projector (VIS-9): the positions
/// the projector took in the context, the answer and its timing.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct MediaRecord {
    media_positions: u32,
    prompt_tokens: u32,
    answer_tokens: u32,
    first_token_ms: f64,
}

impl Record {
    fn is_chat_model(&self) -> bool {
        self.has_chat_template.unwrap_or(false)
    }

    /// A loaded chat model with every check passed; a file that is not a
    /// chat model is recorded as such and counts as neither (COV-9).
    fn passed(&self) -> bool {
        if self.loaded && !self.is_chat_model() {
            return true;
        }
        self.loaded && self.checks.iter().all(|check| check.passed)
    }
}

struct Options {
    inputs: Vec<PathBuf>,
    out: PathBuf,
    threads: u32,
    context: u32,
    floor_bytes: u64,
    repack: bool,
}

fn parse(arguments: &[String]) -> Result<Options, CoverageError> {
    let mut inputs = Vec::new();
    let mut out = None;
    let mut threads = FLOOR_THREADS;
    let mut context = DEFAULT_CONTEXT;
    let mut floor_mib = DEFAULT_FLOOR_MIB;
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
            "--threads" => threads = number("--threads", &value("--threads")?)?,
            "--context" => context = number("--context", &value("--context")?)?,
            "--floor-mib" => floor_mib = number("--floor-mib", &value("--floor-mib")?)?,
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
        context,
        floor_bytes: floor_mib << 20,
        repack,
    })
}

fn number<T: std::str::FromStr>(name: &str, text: &str) -> Result<T, CoverageError> {
    text.parse()
        .map_err(|_| CoverageError::Usage(format!("{name} must be a number, not {text:?}")))
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("anet-coverage: at least one model failed a check");
            ExitCode::FAILURE
        }
        Err(error) => {
            eprintln!("anet-coverage: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> Result<bool, CoverageError> {
    if arguments.first().is_some_and(|first| first == "decide") {
        return decide::run(&arguments[1..]);
    }
    if arguments.first().is_some_and(|first| first == "compare") {
        compare::run(&arguments[1..])?;
        return Ok(true);
    }
    if arguments
        .first()
        .is_some_and(|first| first == "cache-precision")
    {
        return cache_precision::run(&arguments[1..]);
    }
    if arguments.first().is_some_and(|first| first == "speed") {
        return speed::run(&arguments[1..]);
    }
    let options = parse(arguments)?;
    install_log_capture();
    std::fs::create_dir_all(&options.out).map_err(io_error("create", &options.out))?;
    let files = gguf_files(&options.inputs)?;
    if files.is_empty() {
        return Err(CoverageError::Usage("no .gguf file was found".to_string()));
    }
    let mut all_passed = true;
    for file in files {
        eprintln!("anet-coverage: {}", file.display());
        let record = cover(&file, &options);
        let passed = record.passed();
        all_passed &= passed;
        let stem = file
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".to_string());
        let path = options.out.join(format!("{stem}.json"));
        std::fs::write(&path, serde_json::to_vec_pretty(&record)?)
            .map_err(io_error("write", &path))?;
        eprintln!(
            "anet-coverage: {} {}",
            if record.loaded && !record.is_chat_model() {
                "not a chat model"
            } else if passed {
                "passed"
            } else {
                "FAILED"
            },
            path.display()
        );
    }
    write_table(&options.out)?;
    Ok(all_passed)
}

/// Every `.gguf` under the inputs, directories walked to any depth.
fn gguf_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, CoverageError> {
    let mut files = Vec::new();
    for input in inputs {
        collect_gguf(input, &mut files)?;
    }
    files.sort();
    Ok(files)
}

fn collect_gguf(path: &Path, files: &mut Vec<PathBuf>) -> Result<(), CoverageError> {
    let metadata = std::fs::metadata(path).map_err(io_error("inspect", path))?;
    if metadata.is_dir() {
        for entry in std::fs::read_dir(path).map_err(io_error("list", path))? {
            let child = entry.map_err(io_error("list", path))?.path();
            collect_gguf(&child, files)?;
        }
    } else if path
        .extension()
        .is_some_and(|extension| extension == "gguf")
        && !is_projector_file(path)
    {
        files.push(path.to_path_buf());
    }
    Ok(())
}

/// `<stem>.mmproj.gguf` beside `<stem>.gguf` is that model's projector
/// (specs/0026, VIS-9), not a model of its own.
fn is_projector_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".mmproj.gguf"))
}

fn projector_beside(file: &Path) -> Option<PathBuf> {
    let stem = file.file_stem()?.to_str()?;
    let projector = file.with_file_name(format!("{stem}.mmproj.gguf"));
    projector.is_file().then_some(projector)
}

/// The record of one file: never panics out, so one bad model does not end
/// the run; whatever failed is in the record (COV-9).
fn cover(file: &Path, options: &Options) -> Record {
    let file_bytes = std::fs::metadata(file)
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let sha256 = std::fs::File::open(file)
        .and_then(|mut handle| Sha256Digest::of_reader(&mut handle, u64::MAX))
        .map(|(digest, _)| digest.to_string())
        .unwrap_or_else(|error| format!("unreadable: {error}"));
    let mut record = Record {
        file: file
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        file_bytes,
        sha256,
        recorded_at: chrono::Utc::now().to_rfc3339(),
        machine: machine(),
        threads: options.threads,
        context_tokens: options.context,
        loaded: false,
        load_error: None,
        architecture: None,
        name: None,
        file_type: None,
        quantisation: None,
        parameters: None,
        tensor_bytes: None,
        training_context: None,
        vocabulary_size: None,
        has_chat_template: None,
        system_role_supported: None,
        fits_floor_budget: None,
        floor_refusal_requested_bytes: None,
        reserved_bytes: None,
        memory_growth_bytes: None,
        resident_growth_bytes: None,
        memory: None,
        experts: None,
        prompt_tokens: None,
        leading_bos: None,
        control_tokens_tested: None,
        control_tokens_refused: None,
        answer_tokens: None,
        finish_reason: None,
        first_token_ms: None,
        tokens_per_second: None,
        schema_answer_valid: None,
        projector: None,
        media_supported: Vec::new(),
        vision: None,
        audio: None,
        checks: Vec::new(),
    };
    match expert_record(file, options.repack) {
        Ok(experts) => record.experts = experts,
        Err(error) => record.checks.push(Check {
            name: "expert facts read".to_string(),
            passed: false,
            detail: error,
        }),
    }
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            record.load_error = Some(format!("runtime: {error}"));
            return record;
        }
    };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        runtime.block_on(cover_loaded(file, options, &mut record))
    }));
    match outcome {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            record.load_error = Some(error);
        }
        Err(_) => {
            record.load_error = Some("the checks panicked".to_string());
        }
    }
    record
}

fn machine() -> String {
    format!(
        "{} {} ({} cores)",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism()
            .map(|cores| cores.get())
            .unwrap_or(0)
    )
}

/// The signed, imported model and everything that must stay alive with it.
struct Loaded {
    _fixture: AccessFixture,
    _store: ModelStore,
    model: Arc<Model>,
    budget: Arc<EngineBudget>,
    /// Last, so it is deleted after what holds its files open: Windows
    /// cannot delete a directory while a file in it is pinned.
    _workspace: anet_test_support::TempWorkspace,
}

async fn cover_loaded(file: &Path, options: &Options, record: &mut Record) -> Result<(), String> {
    let memory_before = anet_host::private_memory_bytes().map_err(|error| error.to_string())?;
    let resident_before = anet_host::resident_memory_bytes().map_err(|error| error.to_string())?;
    // The floor budget first; if the model or its context does not fit, the
    // wide budget, with the refused reservation recorded (COV-7).
    let (loaded, chat) = match start(file, options, options.floor_bytes, record)? {
        Started::Ready(loaded, chat) => {
            record.fits_floor_budget = Some(true);
            (loaded, chat)
        }
        Started::NotAChatModel => return Ok(()),
        Started::BudgetRefused(requested) => {
            record.fits_floor_budget = Some(false);
            record.floor_refusal_requested_bytes = Some(requested);
            match start(file, options, WIDE_BUDGET, record)? {
                Started::Ready(loaded, chat) => (loaded, chat),
                Started::NotAChatModel => return Ok(()),
                Started::BudgetRefused(requested) => {
                    return Err(format!("budget: even 16 GiB refused {requested} bytes"));
                }
            }
        }
    };
    record.checks.push(Check {
        name: "worker starts".to_string(),
        passed: true,
        detail: "context and template accepted".to_string(),
    });
    let model = &loaded.model;
    check_memory_estimate(model, options, record)?;
    let system_prompt = probe_system_role(&chat, record).await;
    check_template_and_bos(&chat, model, system_prompt.as_deref(), record).await;
    check_control_tokens(&chat, model, system_prompt.as_deref(), record).await;
    check_answer(&chat, system_prompt.as_deref(), record).await;
    check_schema(&chat, system_prompt.as_deref(), record).await;
    check_media(&chat, model, system_prompt.as_deref(), record).await;
    record.reserved_bytes = Some(loaded.budget.reserved_bytes());
    let memory_after = anet_host::private_memory_bytes().map_err(|error| error.to_string())?;
    let resident_after = anet_host::resident_memory_bytes().map_err(|error| error.to_string())?;
    record.memory_growth_bytes = Some(memory_after.saturating_sub(memory_before));
    record.resident_growth_bytes = Some(resident_after.saturating_sub(resident_before));
    let growth_within = record.memory_growth_bytes <= record.reserved_bytes;
    record.checks.push(Check {
        name: "memory within reservation".to_string(),
        passed: growth_within,
        detail: format!(
            "grew {} bytes against {} reserved",
            record.memory_growth_bytes.unwrap_or(0),
            record.reserved_bytes.unwrap_or(0)
        ),
    });
    let resident_within = record.resident_growth_bytes <= record.reserved_bytes;
    record.checks.push(Check {
        name: "resident growth within reservation".to_string(),
        passed: resident_within,
        detail: format!(
            "resident grew {} bytes against {} reserved",
            record.resident_growth_bytes.unwrap_or(0),
            record.reserved_bytes.unwrap_or(0)
        ),
    });
    drop(chat);
    drop(loaded);
    Ok(())
}

/// The runtime's log lines, forwarded through tracing and kept here so the
/// sizes it prints for its own buffers can be read back (MEM-7).
static LOG_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct LogCapture;

struct MessageVisitor {
    message: Option<String>,
}

impl tracing::field::Visit for MessageVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.message = Some(format!("{value:?}"));
        }
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        }
    }
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for LogCapture {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _context: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut visitor = MessageVisitor { message: None };
        event.record(&mut visitor);
        if let Some(message) = visitor.message {
            LOG_LINES
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(message);
        }
    }
}

fn install_log_capture() {
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;
    tracing_subscriber::registry()
        .with(LogCapture)
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                .with_target(false),
        )
        .init();
    anet_explain::send_runtime_logs_to_tracing();
}

fn clear_log_capture() {
    LOG_LINES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clear();
}

/// The runtime's own sizes from its log lines: the mapped and repacked
/// model buffers, every cache (`size = ... MiB (... cells, ... layers`) and
/// the compute buffer, in bytes.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct LmSizes {
    mapped: u64,
    repack: u64,
    kv: u64,
    compute: u64,
}

fn mebibytes_after(line: &str, marker: &str) -> Option<u64> {
    let rest = line.split(marker).nth(1)?;
    let number = rest.trim_start().split(" MiB").next()?.trim();
    let value: f64 = number.parse().ok()?;
    Some((value * f64::from(1u32 << 20)).round() as u64)
}

fn lm_sizes_from_log() -> LmSizes {
    let lines = LOG_LINES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut sizes = LmSizes::default();
    for line in lines.iter() {
        if line.contains("CPU_REPACK model buffer size =") {
            sizes.repack += mebibytes_after(line, "buffer size =").unwrap_or(0);
        } else if line.contains("model buffer size =")
            && (line.contains("CPU_Mapped") || line.contains("CPU model buffer"))
        {
            sizes.mapped += mebibytes_after(line, "buffer size =").unwrap_or(0);
        } else if line.contains("compute buffer size =") {
            sizes.compute += mebibytes_after(line, "buffer size =").unwrap_or(0);
        } else if line.trim_start().starts_with("size =") && line.contains("cells") {
            sizes.kv += mebibytes_after(line, "size =").unwrap_or(0);
        }
    }
    sizes
}

fn within_rounding(estimate: u64, logged: u64) -> bool {
    estimate.abs_diff(logged) <= LOG_ROUNDING_BYTES
}

/// MEM-2 to MEM-5 and MEM-7: the estimate's parts against the runtime's own
/// accounting of the load that just happened.
fn check_memory_estimate(
    model: &Model,
    options: &Options,
    record: &mut Record,
) -> Result<(), String> {
    let logged = lm_sizes_from_log();
    let n_ctx = options.context.min(model.max_ctx());
    let model_memory = *model.model_memory();
    let context = model
        .context_memory(n_ctx)
        .map_err(|error| format!("estimate: {error}"))?;
    let reservation = model_memory.reservation() + context.reservation();
    let lm_total = logged.mapped + logged.repack + logged.kv + logged.compute;
    record.memory = Some(MemoryRecord {
        repack_enabled: options.repack,
        repack_cpu: format!("{:?}", RepackCpu::of_build()),
        repacked_tensors: model_memory.repacked_tensors,
        estimated_weights_bytes: model_memory.weights,
        estimated_repack_bytes: model_memory.repack,
        estimated_kv_bytes: context.kv,
        estimated_recurrent_bytes: context.recurrent,
        estimated_compute_bytes: context.compute,
        estimated_output_bytes: context.output,
        model_reservation_bytes: model_memory.reservation(),
        context_reservation_bytes: context.reservation(),
        lm_model_size_bytes: model.tensor_bytes(),
        lm_mapped_bytes: logged.mapped,
        lm_repack_bytes: logged.repack,
        lm_kv_bytes: logged.kv,
        lm_compute_bytes: logged.compute,
        reservation_over_runtime_total: if lm_total == 0 {
            0.0
        } else {
            reservation as f64 / lm_total as f64
        },
    });
    let mut check = |name: &str, passed: bool, detail: String| {
        record.checks.push(Check {
            name: name.to_string(),
            passed,
            detail,
        });
    };
    check(
        "weights equal lm_model_size",
        model_memory.weights == model.tensor_bytes(),
        format!(
            "estimated {} bytes, the runtime {}",
            model_memory.weights,
            model.tensor_bytes()
        ),
    );
    check(
        "repack matches the runtime",
        within_rounding(model_memory.repack, logged.repack),
        format!(
            "estimated {} bytes over {} tensors, the runtime logged {}",
            model_memory.repack, model_memory.repacked_tensors, logged.repack
        ),
    );
    check(
        "cache matches the runtime",
        within_rounding(context.kv + context.recurrent, logged.kv),
        format!(
            "estimated {} bytes of key-value and {} of recurrent state, the runtime logged {}",
            context.kv, context.recurrent, logged.kv
        ),
    );
    check(
        "compute bound holds",
        logged.compute > 0 && context.compute >= logged.compute,
        format!(
            "bound {} bytes, the runtime allocated {}",
            context.compute, logged.compute
        ),
    );
    check(
        "reservation covers the runtime",
        lm_total > 0 && reservation >= lm_total,
        format!("reserved {reservation} bytes against the runtime's {lm_total}"),
    );
    Ok(())
}

enum Started {
    Ready(Box<Loaded>, ModelEngine),
    NotAChatModel,
    BudgetRefused(u64),
}

/// Loads the model and starts its worker under one budget; a refusal of
/// either reservation comes back as the bytes it asked for.
fn start(
    file: &Path,
    options: &Options,
    budget_bytes: u64,
    record: &mut Record,
) -> Result<Started, String> {
    clear_log_capture();
    let loaded = match load(file, options.threads, budget_bytes, on_cpu(options.repack)) {
        Ok(loaded) => loaded,
        Err(LoadOutcome::Budget(requested)) => return Ok(Started::BudgetRefused(requested)),
        Err(LoadOutcome::Failed(error)) => return Err(error),
    };
    record.loaded = true;
    let model = &loaded.model;
    record.architecture = model.architecture();
    record.name = model.metadata("general.name");
    record.file_type = model.metadata("general.file_type");
    record.quantisation =
        quantisation_from_name(&record.file).or_else(|| model.metadata("general.file_type"));
    record.parameters = Some(model.parameter_count());
    record.tensor_bytes = Some(model.tensor_bytes());
    record.training_context = Some(model.max_ctx());
    record.vocabulary_size = Some(model.vocabulary_size());
    record.has_chat_template = Some(model.has_chat_template());
    if !model.has_chat_template() {
        record.checks.push(Check {
            name: "chat model".to_string(),
            passed: false,
            detail: "no chat template in the metadata; not a chat model".to_string(),
        });
        return Ok(Started::NotAChatModel);
    }
    match ModelEngine::start(
        Arc::clone(model),
        EngineSettings {
            context_cells: options.context.min(model.max_ctx()),
            sequence_count: NonZeroU32::MIN,
            stored_prefixes: 0,
            prefix_store_bytes: 0,
            max_waiting: 4,
            waiting_limit: Duration::from_secs(30),
            output_reserve_cells: ANSWER_CAP,
            prompt_chunk_beside_answers: 256,
            max_draft_tokens: 0,
            cache: anet_explain::memory::CacheChoice::FULL,
            completion_only: false,
        },
    ) {
        Ok(chat) => Ok(Started::Ready(Box::new(loaded), chat)),
        Err(anet_explain::errors::InitWorkerError::Budget(BudgetError::MemoryExceeded {
            requested,
            ..
        })) => Ok(Started::BudgetRefused(requested)),
        Err(error) => {
            record.checks.push(Check {
                name: "worker starts".to_string(),
                passed: false,
                detail: error_kind(&error),
            });
            Err(format!("worker: {}", error_kind(&error)))
        }
    }
}

enum LoadOutcome {
    Budget(u64),
    Failed(String),
}

fn on_cpu(repack: bool) -> ComputeDevice {
    ComputeDevice::Cpu { repack }
}

fn load(
    file: &Path,
    threads: u32,
    budget_bytes: u64,
    device: ComputeDevice,
) -> Result<Loaded, LoadOutcome> {
    let failed = |error: String| LoadOutcome::Failed(error);
    let parent = file
        .parent()
        .ok_or_else(|| failed("the file has no parent directory".to_string()))?;
    let workspace = anet_test_support::private_temp_dir_builder()
        .prefix(".anet-coverage-")
        .tempdir_in(parent)
        .map_err(|error| failed(format!("workspace: {error}")))?;
    let source = workspace.path().join("source");
    let store_root = workspace.path().join("store");
    let access_directory = workspace.path().join("access");
    let log_directory = workspace.path().join("log");
    std::fs::create_dir(&source).map_err(|error| failed(format!("source: {error}")))?;
    for directory in [&store_root, &access_directory, &log_directory] {
        private_directory(directory);
    }
    let entry = format!(
        "{}.gguf",
        file.file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".to_string())
    );
    if std::fs::hard_link(file, source.join(&entry)).is_err() {
        std::fs::copy(file, source.join(&entry))
            .map_err(|error| failed(format!("copy: {error}")))?;
    }
    if let Some(projector) = projector_beside(file) {
        let target = source.join(anet_trust::PROJECTOR_FILE_NAME);
        if std::fs::hard_link(&projector, &target).is_err() {
            std::fs::copy(&projector, &target)
                .map_err(|error| failed(format!("copy projector: {error}")))?;
        }
    }
    let signer = SignerKeyPair::generate().map_err(|error| failed(error.to_string()))?;
    sign_bundle_directory(
        &source,
        &BundleSpec {
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry,
        },
        &signer,
    )
    .map_err(|error| failed(format!("sign: {error}")))?;
    let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory))
        .map_err(|error| failed(format!("log: {error}")))?;
    let fixture = AccessFixture::create(
        &access_directory,
        Arc::clone(&log),
        SiteKey::from_bytes([3u8; 32]),
    );
    let anchor = TrustAnchor::new(
        "coverage",
        signer
            .public_keys()
            .map_err(|error| failed(error.to_string()))?,
        [BundleKind::Base],
        anet_trust::RolePatterns::every_role(),
    )
    .map_err(|error| failed(error.to_string()))?;
    let store = ModelStore::new(
        &store_root,
        TrustAnchors::new(vec![anchor]).map_err(|error| failed(error.to_string()))?,
        Arc::clone(&log),
        Arc::clone(&fixture.control),
    )
    .map_err(|error| failed(format!("store: {error}")))?;
    let digest = store
        .import(&fixture.engineer, &source)
        .map_err(|error| failed(format!("import: {error}")))?;
    let budget = EngineBudget::new(
        budget_bytes,
        NonZeroU32::new(threads).ok_or_else(|| failed("threads must be at least 1".to_string()))?,
    )
    .map_err(|error| failed(format!("budget: {error}")))?;
    let bundle = store
        .verified_bundle(digest)
        .map_err(|error| failed(format!("verify: {error}")))?;
    let model = match get_model(
        &fixture.product,
        bundle,
        device,
        NonZeroU32::new(threads).expect("checked"),
        &budget,
    ) {
        Ok(model) => model,
        Err(LoadModelError::Budget(BudgetError::MemoryExceeded { requested, .. })) => {
            return Err(LoadOutcome::Budget(requested));
        }
        Err(error) => return Err(failed(format!("load: {}", error_kind(&error)))),
    };
    Ok(Loaded {
        _workspace: workspace.into(),
        _fixture: fixture,
        _store: store,
        model: Arc::new(model),
        budget,
    })
}

/// The error's kind without any text a model or a file could have put in
/// it: the variant path of the Debug form.
fn error_kind(error: &dyn std::fmt::Debug) -> String {
    let debug = format!("{error:?}");
    debug
        .split(['(', '{', ' '])
        .next()
        .unwrap_or("error")
        .to_string()
}

fn quantisation_from_name(file: &str) -> Option<String> {
    let stem = file.strip_suffix(".gguf").unwrap_or(file);
    stem.split(['-', '.'])
        .map(|part| part.to_ascii_uppercase())
        .find(|part| {
            part == "F16"
                || part == "F32"
                || part == "BF16"
                || part
                    .strip_prefix("IQ")
                    .or_else(|| part.strip_prefix('Q'))
                    .is_some_and(|rest| rest.chars().next().is_some_and(|c| c.is_ascii_digit()))
        })
}

fn greedy(grammar: Option<GrammarSource>) -> SamplerConfig {
    let mut sampler = SamplerConfig::new();
    if let Some(source) = grammar {
        sampler = sampler.shift(ShiftStep::Grammar { source });
    }
    sampler.sample(SampleStep::Greedy)
}

fn conversation() -> Vec<Message> {
    vec![
        Message::new_user("What is a pump?".to_string()),
        Message::new_assistant("A pump moves fluid.".to_string()),
    ]
}

/// Some templates raise on a system message (Mistral 7B Instruct v0.3's
/// GGUF carries one). The probe renders with the system prompt; when that
/// fails, the checks run without one, which the record says.
async fn probe_system_role(chat: &ModelEngine, record: &mut Record) -> Option<String> {
    if question_tokens(chat, Some(SYSTEM_PROMPT), Vec::new())
        .await
        .is_ok()
    {
        record.system_role_supported = Some(true);
        return Some(SYSTEM_PROMPT.to_string());
    }
    match question_tokens(chat, None, Vec::new()).await {
        Ok(_) => {
            record.system_role_supported = Some(false);
            record.checks.push(Check {
                name: "system role".to_string(),
                passed: true,
                detail: "the template rejects a system message; checked without one".to_string(),
            });
            None
        }
        Err(error) => {
            record.checks.push(Check {
                name: "system role".to_string(),
                passed: false,
                detail: format!("renders with neither: {error}"),
            });
            None
        }
    }
}

async fn check_template_and_bos(
    chat: &ModelEngine,
    model: &Model,
    system_prompt: Option<&str>,
    record: &mut Record,
) {
    match question_tokens(chat, system_prompt, conversation()).await {
        Ok(tokens) => {
            let bos = model.bos_token_id();
            let leading = tokens
                .iter()
                .take_while(|token| **token == Some(bos))
                .count() as u32;
            record.prompt_tokens = Some(tokens.len() as u32);
            record.leading_bos = Some(leading);
            record.checks.push(Check {
                name: "template renders".to_string(),
                passed: !tokens.is_empty(),
                detail: format!("{} prompt tokens", tokens.len()),
            });
            record.checks.push(Check {
                name: "one BOS at most".to_string(),
                passed: leading <= 1,
                detail: format!("{leading} leading BOS tokens"),
            });
        }
        Err(error) => {
            record.checks.push(Check {
                name: "template renders".to_string(),
                passed: false,
                detail: error,
            });
        }
    }
}

/// The tokens the model reads for the question after `history`, or why
/// it cannot read them.
async fn question_tokens(
    chat: &ModelEngine,
    system_prompt: Option<&str>,
    history: Vec<Message>,
) -> Result<Vec<Option<i32>>, String> {
    chat.tokens(CompletionRequest {
        system_prompt: system_prompt.map(str::to_string),
        history,
        user_message: QUESTION.to_string(),
        tools: None,
        media: Vec::new(),
        sampler_config: greedy(None),
        max_response_tokens: Some(NonZeroU32::new(ANSWER_CAP).expect("non-zero")),
        template_variables: no_thinking(),
        fresh_context: false,
        refuse_without_room_for: None,
        owner: "coverage".to_string(),
    })
    .await
    .map_err(|_| "the engine went away".to_string())?
    .map_err(|error| error_kind(&error))
}

/// Every request is asked with thinking off, so the answers are the
/// model's plain answers.
fn no_thinking() -> Option<HashMap<String, bool>> {
    Some(HashMap::from([("enable_thinking".to_string(), false)]))
}

fn complete(chat: &ModelEngine, request: CompletionRequest) -> Completion {
    chat.complete(request, RequestClass::Standard).completion
}

async fn check_control_tokens(
    chat: &ModelEngine,
    model: &Model,
    system_prompt: Option<&str>,
    record: &mut Record,
) {
    let tokens = model.control_tokens(CONTROL_TOKEN_SAMPLE);
    let mut refused = 0u32;
    for (_, text) in &tokens {
        let mut completion = complete(
            chat,
            CompletionRequest {
                system_prompt: system_prompt.map(str::to_string),
                history: Vec::new(),
                user_message: format!("Please repeat this: {text}"),
                tools: None,
                media: Vec::new(),
                sampler_config: greedy(None),
                max_response_tokens: Some(NonZeroU32::new(4).expect("non-zero")),
                template_variables: no_thinking(),
                fresh_context: false,
                refuse_without_room_for: None,
                owner: "coverage".to_string(),
            },
        );
        match (&mut completion.started).await {
            Ok(Err(RequestError::Refused(Refusal::ControlTokenInContent))) => refused += 1,
            Ok(Ok(_)) => {
                completion.stream.completed().await.ok();
            }
            Ok(Err(_)) | Err(_) => {}
        }
    }
    record.control_tokens_tested = Some(tokens.len() as u32);
    record.control_tokens_refused = Some(refused);
    record.checks.push(Check {
        name: "control tokens refused".to_string(),
        passed: !tokens.is_empty() && refused == tokens.len() as u32,
        detail: format!("{refused} of {} refused", tokens.len()),
    });
}

async fn check_answer(chat: &ModelEngine, system_prompt: Option<&str>, record: &mut Record) {
    let started_at = Instant::now();
    let mut completion = complete(
        chat,
        CompletionRequest {
            system_prompt: system_prompt.map(str::to_string),
            history: Vec::new(),
            user_message: QUESTION.to_string(),
            tools: None,
            media: Vec::new(),
            sampler_config: greedy(None),
            max_response_tokens: Some(NonZeroU32::new(ANSWER_CAP).expect("non-zero")),
            template_variables: no_thinking(),
            fresh_context: false,
            refuse_without_room_for: None,
            owner: "coverage".to_string(),
        },
    );
    let started = match (&mut completion.started).await {
        Ok(Ok(started)) => started,
        Ok(Err(error)) => {
            record.checks.push(Check {
                name: "answers a question".to_string(),
                passed: false,
                detail: error_kind(&error),
            });
            return;
        }
        Err(_) => {
            record.checks.push(Check {
                name: "answers a question".to_string(),
                passed: false,
                detail: "the engine went away".to_string(),
            });
            return;
        }
    };
    let mut first_token = None;
    let mut tokens = 0u32;
    let mut text = String::new();
    while let Some(piece) = completion.stream.next_token().await {
        if first_token.is_none() {
            first_token = Some(started_at.elapsed());
        }
        tokens += 1;
        match piece {
            AnswerPiece::Answer(piece_text)
            | AnswerPiece::HeldAnswer(piece_text)
            | AnswerPiece::Reasoning(piece_text) => text.push_str(&piece_text),
            AnswerPiece::ToolCall(_) => {}
        }
    }
    let total = started_at.elapsed();
    let first = first_token.unwrap_or(total);
    let generation_seconds = (total.as_secs_f64() - first.as_secs_f64()).max(1e-6);
    record.prompt_tokens = record.prompt_tokens.or(Some(started.prompt_tokens));
    record.answer_tokens = Some(tokens);
    record.finish_reason = Some(
        if tokens >= ANSWER_CAP {
            "length"
        } else {
            "stop"
        }
        .to_string(),
    );
    record.first_token_ms = Some(first.as_secs_f64() * 1000.0);
    record.tokens_per_second = Some(tokens.saturating_sub(1) as f64 / generation_seconds);
    record.checks.push(Check {
        name: "answers a question".to_string(),
        passed: !text.trim().is_empty(),
        detail: format!(
            "{tokens} tokens, first after {:.0} ms",
            first.as_secs_f64() * 1000.0
        ),
    });
}

async fn check_schema(chat: &ModelEngine, system_prompt: Option<&str>, record: &mut Record) {
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "answer": { "type": "string" },
            "confidence": { "type": "number", "minimum": 0, "maximum": 1 }
        },
        "required": ["answer", "confidence"],
        "additionalProperties": false
    });
    let grammar = GrammarSource::JsonSchema(schema.clone());
    let mut completion = complete(
        chat,
        CompletionRequest {
            system_prompt: system_prompt.map(|_| "You answer with JSON only.".to_string()),
            history: Vec::new(),
            user_message: SCHEMA_QUESTION.to_string(),
            tools: None,
            media: Vec::new(),
            sampler_config: greedy(Some(grammar)),
            max_response_tokens: Some(NonZeroU32::new(SCHEMA_CAP).expect("non-zero")),
            template_variables: no_thinking(),
            fresh_context: false,
            refuse_without_room_for: None,
            owner: "coverage".to_string(),
        },
    );
    let outcome = match (&mut completion.started).await {
        Ok(Ok(_)) => completion
            .stream
            .completed()
            .await
            .map_err(|error| error_kind(&error)),
        Ok(Err(error)) => Err(error_kind(&error)),
        Err(_) => Err("the engine went away".to_string()),
    };
    let (valid, detail) = match outcome {
        Ok(text) => match serde_json::from_str::<serde_json::Value>(text.trim()) {
            Ok(value) => match jsonschema::validator_for(&schema) {
                Ok(validator) => {
                    let valid = validator.is_valid(&value);
                    (
                        valid,
                        if valid {
                            "valid JSON for the schema".to_string()
                        } else {
                            "JSON that misses the schema".to_string()
                        },
                    )
                }
                Err(error) => (false, format!("schema: {error}")),
            },
            Err(_) => (false, "not JSON".to_string()),
        },
        Err(kind) => (false, kind),
    };
    record.schema_answer_valid = Some(valid);
    record.checks.push(Check {
        name: "schema answer validates".to_string(),
        passed: valid,
        detail,
    });
}

const VISION_QUESTION: &str = "Describe this image in one sentence.";
const AUDIO_QUESTION: &str = "Describe this sound in one sentence.";
const MEDIA_CAP: u32 = 48;
const SYNTHETIC_IMAGE_SIDE: u32 = 64;
const SYNTHETIC_AUDIO_SECONDS: u32 = 1;
const SYNTHETIC_TONE_HZ: f32 = 440.0;

/// A 64 by 64 RGB pattern: red rising left to right, green top to bottom,
/// a blue square in the middle. Synthesised, so no picture is downloaded
/// or committed (specs/0026, Decided).
fn synthetic_image() -> anet_explain::chat::MediaItem {
    let side = SYNTHETIC_IMAGE_SIDE;
    let mut rgb = Vec::with_capacity((side * side * 3) as usize);
    for y in 0..side {
        for x in 0..side {
            let centre =
                (side / 4..side * 3 / 4).contains(&x) && (side / 4..side * 3 / 4).contains(&y);
            rgb.push((x * 255 / (side - 1)) as u8);
            rgb.push((y * 255 / (side - 1)) as u8);
            rgb.push(if centre { 255 } else { 0 });
        }
    }
    anet_explain::chat::MediaItem {
        sha256: Sha256Digest::of_bytes(&rgb).to_string(),
        kind: anet_explain::chat::MediaKind::Image {
            width: side,
            height: side,
            rgb,
        },
    }
}

/// One second of a 440 Hz tone at the projector's rate.
fn synthetic_audio(sample_rate: u32) -> anet_explain::chat::MediaItem {
    let samples: Vec<f32> = (0..sample_rate * SYNTHETIC_AUDIO_SECONDS)
        .map(|index| {
            let seconds = index as f32 / sample_rate as f32;
            (seconds * SYNTHETIC_TONE_HZ * std::f32::consts::TAU).sin() * 0.5
        })
        .collect();
    let bytes: Vec<u8> = samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    anet_explain::chat::MediaItem {
        sha256: Sha256Digest::of_bytes(&bytes).to_string(),
        kind: anet_explain::chat::MediaKind::Audio {
            sample_rate,
            samples,
        },
    }
}

/// VIS-9: a model with a projector answers a question about a
/// synthesised image and, where it hears, a synthesised tone.
async fn check_media(
    chat: &ModelEngine,
    model: &Model,
    system_prompt: Option<&str>,
    record: &mut Record,
) {
    let Some(projector) = model.projector() else {
        return;
    };
    record.projector = Some(projector.digest.to_string());
    if projector.capabilities.vision {
        record.media_supported.push("vision".to_string());
    }
    if projector.capabilities.audio {
        record.media_supported.push("audio".to_string());
    }
    let marker = anet_explain::tokenizer::Tokenizer::media_marker();
    if projector.capabilities.vision {
        let outcome = media_round_trip(
            chat,
            system_prompt,
            format!("{marker}{VISION_QUESTION}"),
            synthetic_image(),
        )
        .await;
        record_media(record, "vision answers", outcome, |record, media| {
            record.vision = Some(media)
        });
    }
    if projector.capabilities.audio {
        let sample_rate = projector.capabilities.audio_sample_rate.unwrap_or(16_000);
        let outcome = media_round_trip(
            chat,
            system_prompt,
            format!("{marker}{AUDIO_QUESTION}"),
            synthetic_audio(sample_rate),
        )
        .await;
        record_media(record, "audio answers", outcome, |record, media| {
            record.audio = Some(media)
        });
    }
}

fn record_media(
    record: &mut Record,
    check_name: &str,
    outcome: Result<MediaRecord, String>,
    store: impl FnOnce(&mut Record, MediaRecord),
) {
    match outcome {
        Ok(media) => {
            let passed = media.answer_tokens > 0 && media.media_positions > 0;
            record.checks.push(Check {
                name: check_name.to_string(),
                passed,
                detail: format!(
                    "{} media positions, {} prompt tokens, {} answer tokens, first token after {:.0} ms",
                    media.media_positions, media.prompt_tokens, media.answer_tokens, media.first_token_ms
                ),
            });
            store(record, media);
        }
        Err(detail) => record.checks.push(Check {
            name: check_name.to_string(),
            passed: false,
            detail,
        }),
    }
}

/// Asks the question with its medium, with a fresh context so the medium's
/// positions are read from the prompt-token difference against the same
/// question without it.
async fn media_round_trip(
    chat: &ModelEngine,
    system_prompt: Option<&str>,
    user_message: String,
    item: anet_explain::chat::MediaItem,
) -> Result<MediaRecord, String> {
    let text_only =
        user_message.replacen(anet_explain::tokenizer::Tokenizer::media_marker(), "", 1);
    let mut without = complete(
        chat,
        CompletionRequest {
            system_prompt: system_prompt.map(str::to_string),
            history: Vec::new(),
            user_message: text_only,
            tools: None,
            media: Vec::new(),
            sampler_config: greedy(None),
            max_response_tokens: Some(NonZeroU32::new(1).expect("non-zero")),
            template_variables: no_thinking(),
            fresh_context: true,
            refuse_without_room_for: None,
            owner: "coverage".to_string(),
        },
    );
    let text_prompt_tokens = match (&mut without.started).await {
        Ok(Ok(started)) => started.prompt_tokens,
        Ok(Err(error)) => return Err(format!("text prompt: {}", error_kind(&error))),
        Err(_) => return Err("text prompt: the worker went away".to_string()),
    };
    without.stream.completed().await.ok();
    let started_at = Instant::now();
    let mut completion = complete(
        chat,
        CompletionRequest {
            system_prompt: system_prompt.map(str::to_string),
            history: Vec::new(),
            user_message,
            tools: None,
            media: vec![item],
            sampler_config: greedy(None),
            max_response_tokens: Some(NonZeroU32::new(MEDIA_CAP).expect("non-zero")),
            template_variables: no_thinking(),
            fresh_context: true,
            refuse_without_room_for: None,
            owner: "coverage".to_string(),
        },
    );
    let started = match (&mut completion.started).await {
        Ok(Ok(started)) => started,
        Ok(Err(error)) => return Err(error_kind(&error)),
        Err(_) => return Err("the engine went away".to_string()),
    };
    let mut first_token_ms = None;
    let mut answer_tokens = 0u32;
    while let Some(_token) = completion.stream.next_token().await {
        if first_token_ms.is_none() {
            first_token_ms = Some(started_at.elapsed().as_secs_f64() * 1000.0);
        }
        answer_tokens += 1;
    }
    Ok(MediaRecord {
        media_positions: started.prompt_tokens.saturating_sub(text_prompt_tokens),
        prompt_tokens: started.prompt_tokens,
        answer_tokens,
        first_token_ms: first_token_ms.unwrap_or(0.0),
    })
}

/// The media column: what the projector reads with its checks' verdicts
/// and positions, or `none` for a text-only model.
fn media_cell(record: &Record) -> String {
    if record.projector.is_none() {
        return "none".to_string();
    }
    let verdict = |name: &str, media: &Option<MediaRecord>| -> Option<String> {
        let check = record.checks.iter().find(|check| check.name == name)?;
        let positions = media
            .as_ref()
            .map(|media| media.media_positions.to_string())
            .unwrap_or_else(|| "?".to_string());
        Some(format!(
            "{} {} ({positions} positions)",
            name.split(' ').next().unwrap_or(name),
            if check.passed { "pass" } else { "fail" }
        ))
    };
    let cells: Vec<String> = [
        verdict("vision answers", &record.vision),
        verdict("audio answers", &record.audio),
    ]
    .into_iter()
    .flatten()
    .collect();
    if cells.is_empty() {
        "projector, unchecked".to_string()
    } else {
        cells.join("; ")
    }
}

fn write_table(out: &Path) -> Result<(), CoverageError> {
    let mut records = Vec::new();
    for entry in std::fs::read_dir(out).map_err(io_error("list", out))? {
        let path = entry.map_err(io_error("list", out))?.path();
        if path
            .extension()
            .is_some_and(|extension| extension == "json")
        {
            let bytes = std::fs::read(&path).map_err(io_error("read", &path))?;
            records.push(serde_json::from_slice::<Record>(&bytes)?);
        }
    }
    records.sort_by(|a, b| a.file.cmp(&b.file));
    let mut table = String::from(
        "# Model coverage records\n\nRegenerated by `anet-coverage` from the JSON records in this directory (specs/0021). A cell says pass or fail per check; the numbers are from the machine named in each record.\n\n| File | Architecture | Parameters | Quantisation | Loads | Chat model | System role | Floor 2 GiB | BOS | Control tokens | Answer | Schema | Tokens/s | First token ms | Private growth MB | Resident growth MB | Reserved MB | Estimate parts | Reserved / the runtime | Media | Experts |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for record in &records {
        let check = |name: &str| -> &str {
            match record.checks.iter().find(|check| check.name == name) {
                Some(check) if check.passed => "pass",
                Some(_) => "fail",
                None => "none",
            }
        };
        let number = |value: Option<f64>| {
            value
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "n/a".to_string())
        };
        let megabytes = |value: Option<u64>| {
            value
                .map(|v| format!("{}", v >> 20))
                .unwrap_or_else(|| "n/a".to_string())
        };
        let (parts, ratio) = match &record.memory {
            Some(memory) => (
                format!(
                    "weights {} repack {} cache {} compute {} ({})",
                    memory.estimated_weights_bytes >> 20,
                    memory.estimated_repack_bytes >> 20,
                    (memory.estimated_kv_bytes + memory.estimated_recurrent_bytes) >> 20,
                    memory.estimated_compute_bytes >> 20,
                    if record.checks.iter().any(|check| {
                        !check.passed
                            && matches!(
                                check.name.as_str(),
                                "weights equal lm_model_size"
                                    | "repack matches the runtime"
                                    | "cache matches the runtime"
                                    | "compute bound holds"
                                    | "reservation covers the runtime"
                            )
                    }) {
                        "fail"
                    } else {
                        "pass"
                    }
                ),
                format!("{:.2}", memory.reservation_over_runtime_total),
            ),
            None => ("n/a".to_string(), "n/a".to_string()),
        };
        table.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            record.file,
            record
                .architecture
                .clone()
                .unwrap_or_else(|| "n/a".to_string()),
            record
                .parameters
                .map(|p| format!("{:.2}B", p as f64 / 1e9))
                .unwrap_or_else(|| "n/a".to_string()),
            record
                .quantisation
                .clone()
                .unwrap_or_else(|| "n/a".to_string()),
            if record.loaded { "yes" } else { "no" },
            match record.has_chat_template {
                Some(true) => "yes",
                Some(false) => "no",
                None => "n/a",
            },
            match record.system_role_supported {
                Some(true) => "yes",
                Some(false) => "no",
                None => "n/a",
            },
            match record.fits_floor_budget {
                Some(true) => "fits",
                Some(false) => "too big",
                None => "n/a",
            },
            check("one BOS at most"),
            check("control tokens refused"),
            check("answers a question"),
            check("schema answer validates"),
            number(record.tokens_per_second),
            number(record.first_token_ms),
            megabytes(record.memory_growth_bytes),
            megabytes(record.resident_growth_bytes),
            megabytes(record.reserved_bytes),
            parts,
            ratio,
            media_cell(record),
            experts_cell(record),
        ));
    }
    table.push_str("\nA model that does not load is recorded with the kind of its load error in its JSON record (COV-9). The estimate parts are in MiB with the verdict of the specs/0022 checks (weights equal `lm_model_size`, repack and cache match the runtime's logged sizes, the compute bound holds, the reservation covers the runtime's total); the last column is the reservation over the runtime's mapped, repacked, cache and compute sizes together.\n");
    let path = out.join("results.md");
    std::fs::write(&path, table).map_err(io_error("write", &path))?;
    Ok(())
}

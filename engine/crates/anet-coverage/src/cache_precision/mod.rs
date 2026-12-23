//! `anet-coverage cache-precision` (specs/0173, KVC-13 to KVC-17): what a
//! chat model's answers lose when its cache is kept in fewer bits. Every
//! part of the measurement adds to one JSON record of the model, and the
//! limits it is held to are those of the spec. No text or answer is
//! written anywhere.

mod code;
mod divergence;
mod items;
mod limits;
mod reasoning;
mod retrieval;
mod seeded;
mod speeds;
mod tasks;
mod texts;
mod verdict;

use crate::build_facts::{engine_commit, lm_binding_version};
use crate::speed::site_error;
use crate::{CoverageError, LoadOutcome, Loaded, WIDE_BUDGET, io_error, load, machine, number};
use anet_explain::llm::{ComputeDevice, Model};
use anet_explain::memory::ServingContext;
use anet_explain::memory::precision::{CachePrecision, ModelKind};
use anet_explain::shared_steps::{KvCacheType, SharedStepContext};
use divergence::DivergenceFigure;
use items::Task;
use limits::LimitCheck;
use serde::{Deserialize, Serialize};
use speeds::SpeedFigure;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use tasks::{PilotResult, TaskResult, TaskSettings};
use texts::Texts;

const DEFAULT_DEPTH: u32 = 32_768;
/// The tokenizer is all that is used of the context that reads texts.
const READER_CELLS: u32 = 512;
const RECORD_SUFFIX: &str = ".cache-precision.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Divergence,
    Task(Task),
    Speed,
}

struct Options {
    model: PathBuf,
    texts: PathBuf,
    out: PathBuf,
    part: Part,
    depth: u32,
    threads: u32,
    on_gpu: bool,
    task_settings: TaskSettings,
}

/// What one part was measured with.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Setting {
    engine_commit: String,
    runtime: String,
    machine: String,
    device: String,
    threads: u32,
    date: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Measured<T> {
    with: Setting,
    figures: T,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Record {
    model_file: String,
    model_sha256: String,
    architecture: String,
    kind: ModelKind,
    texts_sha256: String,
    divergence: Option<Measured<Vec<DivergenceFigure>>>,
    #[serde(default)]
    speed: Option<Measured<Vec<SpeedFigure>>>,
    #[serde(default)]
    pilots: Vec<Measured<PilotResult>>,
    #[serde(default)]
    tasks: Vec<Measured<TaskResult>>,
    /// Those of the divergence; the tasks are held to theirs over all
    /// models together, by `verdict`.
    limits: Vec<LimitCheck>,
}

fn parse(arguments: &[String]) -> Result<Options, CoverageError> {
    let mut model = None;
    let mut texts = None;
    let mut out = None;
    let mut part = Part::Divergence;
    let mut depth = DEFAULT_DEPTH;
    let mut threads = crate::FLOOR_THREADS;
    let mut on_gpu = false;
    let mut task_settings = TaskSettings {
        difficulty: 1,
        is_pilot: false,
        documents: None,
    };
    let mut iter = arguments.iter();
    while let Some(argument) = iter.next() {
        let mut value = |name: &str| -> Result<String, CoverageError> {
            iter.next()
                .cloned()
                .ok_or_else(|| CoverageError::Usage(format!("{name} needs a value")))
        };
        match argument.as_str() {
            "--texts" => texts = Some(PathBuf::from(value("--texts")?)),
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--depth" => depth = number("--depth", &value("--depth")?)?,
            "--threads" => threads = number("--threads", &value("--threads")?)?,
            "--part" => {
                part = match value("--part")?.as_str() {
                    "divergence" => Part::Divergence,
                    "speed" => Part::Speed,
                    other => Task::ALL
                        .into_iter()
                        .find(|task| task.name() == other)
                        .map(Part::Task)
                        .ok_or_else(|| CoverageError::Usage(format!("{other:?} is not a part")))?,
                }
            }
            "--difficulty" => {
                task_settings.difficulty = number("--difficulty", &value("--difficulty")?)?;
            }
            "--documents" => {
                task_settings.documents = Some(number("--documents", &value("--documents")?)?);
            }
            "--pilot" => task_settings.is_pilot = true,
            "--device" => {
                on_gpu = match value("--device")?.as_str() {
                    "cpu" => false,
                    "gpu" => true,
                    other => {
                        return Err(CoverageError::Usage(format!("{other:?} is not a device")));
                    }
                }
            }
            other if other.starts_with("--") => {
                return Err(CoverageError::Usage(format!("unknown option {other}")));
            }
            path if model.is_none() => model = Some(PathBuf::from(path)),
            path => {
                return Err(CoverageError::Usage(format!(
                    "{path} is one model too many"
                )));
            }
        }
    }
    let needed = |name: &str| CoverageError::Usage(format!("{name} is required"));
    Ok(Options {
        model: model.ok_or_else(|| needed("a GGUF file"))?,
        texts: texts.ok_or_else(|| needed("--texts"))?,
        out: out.ok_or_else(|| needed("--out"))?,
        part,
        depth,
        threads,
        on_gpu,
        task_settings,
    })
}

/// Whether every limit measured so far holds, or with `verdict` as the
/// first argument, whether all records together pass.
pub(crate) fn run(arguments: &[String]) -> Result<bool, CoverageError> {
    if let [first, directory] = arguments
        && first == "verdict"
    {
        return verdict::run(Path::new(directory));
    }
    let options = parse(arguments)?;
    let texts = Texts::read(&options.texts)?;
    texts.ensure_expected()?;
    let loaded = load_model(&options)?;
    std::fs::create_dir_all(&options.out).map_err(io_error("create", &options.out))?;
    let path = record_path(&options)?;
    let mut record = record_of(&loaded, &options, &texts, &path)?;
    let with = Setting {
        engine_commit: engine_commit()?,
        runtime: lm_binding_version()?,
        machine: machine(),
        device: loaded.model.loaded_facts().device,
        threads: options.threads,
        date: chrono::Utc::now().format("%Y-%m-%d").to_string(),
    };
    match options.part {
        Part::Divergence => {
            let figures = divergence::measure(&loaded.model, &texts, options.depth)?;
            record.limits = limits::of_divergence(&figures)?;
            record.divergence = Some(Measured { with, figures });
            record.write(&path)?;
            for limit in &record.limits {
                eprintln!("anet-coverage: {limit}");
            }
        }
        Part::Speed => {
            let figures = speeds::measure(&loaded.model)?;
            let chart = path.with_extension("speed.svg");
            std::fs::write(
                &chart,
                speeds::chart(&record.model_file, &with.machine, &figures),
            )
            .map_err(io_error("write", &chart))?;
            record.speed = Some(Measured { with, figures });
            record.write(&path)?;
        }
        Part::Task(task) => {
            measure_task(&loaded, &texts, &mut record, task, &options, with, &path)?
        }
    }
    eprintln!("anet-coverage: {}", path.display());
    Ok(record.limits.iter().all(|limit| limit.default_holds))
}

impl Record {
    fn write(&self, path: &Path) -> Result<(), CoverageError> {
        std::fs::write(path, serde_json::to_vec_pretty(self)?).map_err(io_error("write", path))
    }
}

/// Runs a task, or continues it where the record holds a part of it with
/// the same settings. The state of a pilot is kept beside the record,
/// which holds only what a pilot may say.
fn measure_task(
    loaded: &Loaded,
    texts: &Texts,
    record: &mut Record,
    task: Task,
    options: &Options,
    with: Setting,
    path: &Path,
) -> Result<(), CoverageError> {
    let settings = options.task_settings;
    if settings.is_pilot {
        let mut result = TaskResult::new(task, settings);
        tasks::measure(&loaded.model, texts, &mut result, |_| Ok(()))?;
        let figures = result.pilot();
        eprintln!(
            "anet-coverage: {} of {} pilot answers changed between right and wrong",
            figures.changed_between_right_and_wrong, figures.items
        );
        record.pilots.push(Measured { with, figures });
        return record.write(path);
    }
    let earlier = record
        .tasks
        .iter()
        .position(|earlier| earlier.figures.task == task && earlier.figures.settings == settings);
    let (index, mut result) = match earlier {
        Some(index) => (index, record.tasks[index].figures.clone()),
        None => {
            let result = TaskResult::new(task, settings);
            let figures = result.clone();
            record.tasks.push(Measured { with, figures });
            (record.tasks.len() - 1, result)
        }
    };
    tasks::measure(&loaded.model, texts, &mut result, |result| {
        record.tasks[index].figures = result.clone();
        record.write(path)
    })
}

fn text_reader(model: &Model) -> Result<SharedStepContext<'_>, CoverageError> {
    SharedStepContext::for_comparison(model, READER_CELLS, KvCacheType::F16, READER_CELLS)
        .map_err(|error| site_error("open a context", error))
}

fn load_model(options: &Options) -> Result<Loaded, CoverageError> {
    let device = if options.on_gpu {
        ComputeDevice::Gpu {
            serving: ServingContext {
                tokens: options.depth,
                context_use: anet_explain::memory::ContextUse::Chat {
                    sequences: NonZeroU32::MIN,
                    precision: CachePrecision::Full,
                },
            },
        }
    } else {
        ComputeDevice::Cpu { repack: true }
    };
    load(&options.model, options.threads, WIDE_BUDGET, device).map_err(|outcome| match outcome {
        LoadOutcome::Budget(needed) => site_error(
            "load",
            format!("the model needs {} MiB", needed.div_ceil(1 << 20)),
        ),
        LoadOutcome::Failed(error) => site_error("load", error),
    })
}

fn record_path(options: &Options) -> Result<PathBuf, CoverageError> {
    let stem = options
        .model
        .file_stem()
        .ok_or_else(|| CoverageError::Usage("the model file has no name".to_string()))?;
    let device = if options.on_gpu { ".gpu" } else { "" };
    Ok(options
        .out
        .join(format!("{}{device}{RECORD_SUFFIX}", stem.to_string_lossy())))
}

/// The record of earlier parts, which has to be of the same model and
/// texts, or an empty one.
fn record_of(
    loaded: &Loaded,
    options: &Options,
    texts: &Texts,
    path: &Path,
) -> Result<Record, CoverageError> {
    let header = anet_gguf::read(&options.model).map_err(|error| site_error("header", error))?;
    let has_experts = anet_gguf::experts::expert_layout(&header)
        .map_err(|error| site_error("header", error))?
        .is_some();
    let mut file = std::fs::File::open(&options.model).map_err(io_error("open", &options.model))?;
    let (sha256, _) = anet_trust::Sha256Digest::of_reader(&mut file, u64::MAX)
        .map_err(io_error("read", &options.model))?;
    let new = Record {
        model_file: options
            .model
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        model_sha256: sha256.to_string(),
        architecture: loaded.model.shape().architecture.clone(),
        kind: ModelKind::of(loaded.model.shape(), has_experts),
        texts_sha256: texts.sha256.clone(),
        divergence: None,
        speed: None,
        pilots: Vec::new(),
        tasks: Vec::new(),
        limits: Vec::new(),
    };
    if !path.is_file() {
        return Ok(new);
    }
    let earlier: Record =
        serde_json::from_slice(&std::fs::read(path).map_err(io_error("read", path))?)?;
    if earlier.model_sha256 != new.model_sha256 || earlier.texts_sha256 != new.texts_sha256 {
        return Err(CoverageError::Usage(format!(
            "{} is the record of another model or of other texts",
            path.display()
        )));
    }
    Ok(earlier)
}

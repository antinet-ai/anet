//! `anet-coverage cache-precision` (specs/0173, KVC-13 to KVC-17): what a
//! chat model's answers lose when its cache is kept in fewer bits. Every
//! part of the measurement adds to one JSON record of the model, and the
//! limits it is held to are those of the spec. A record holds no text and
//! no answer; a trial prints its answers for the person who runs it.

mod answers;
mod code;
mod divergence;
mod documents;
mod items;
mod limits;
mod plan;
mod prompt_time;
mod reasoning;
mod record;
#[cfg(test)]
mod resume_tests;
mod retrieval;
mod seeded;
mod settings;
mod speeds;
mod tasks;
mod texts;
mod verdict;

use crate::speed::site_error;
use crate::{CoverageError, LoadOutcome, Loaded, WIDE_BUDGET, io_error, load_from, number};
use anet_explain::llm::{ComputeDevice, Model};
use anet_explain::memory::ServingContext;
use anet_explain::memory::precision::CachePrecision;
use anet_explain::shared_steps::{KvCacheType, SharedStepContext};
use anet_explain::template_clock::RenderingTime;
use documents::Run;
use items::Task;
use plan::{Plan, Step};
use prompt_time::PromptTime;
use record::{Measured, Record, Setting, record_of, record_path};
use settings::TaskSettings;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use tasks::{MOST_CONTEXT_CELLS, TaskResult};
use texts::Texts;

const DEFAULT_DEPTH: u32 = 32_768;
/// The tokenizer is all that is used of the context that reads texts.
const READER_CELLS: u32 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Divergence,
    /// Whether every question the measurement may ask can be asked.
    Check,
    /// The trials that settle how the tasks are asked.
    Settings,
    Task(Task),
    Speed,
}

struct Options {
    model: PathBuf,
    texts: PathBuf,
    out: PathBuf,
    /// Where the signed store of the model is kept between runs.
    stores: Option<PathBuf>,
    part: Part,
    depth: u32,
    threads: u32,
    on_gpu: bool,
    /// KVC-17, on one model.
    with_four_bits: bool,
    /// Whether a test goes on to the items that all records together ask
    /// for beyond the first ones.
    with_added_items: bool,
}

fn parse(arguments: &[String]) -> Result<Options, CoverageError> {
    let mut model = None;
    let mut texts = None;
    let mut out = None;
    let mut stores = None;
    let mut part = Part::Divergence;
    let mut depth = DEFAULT_DEPTH;
    let mut threads = crate::FLOOR_THREADS;
    let mut on_gpu = false;
    let mut with_four_bits = false;
    let mut with_added_items = false;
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
            "--stores" => stores = Some(PathBuf::from(value("--stores")?)),
            "--depth" => depth = number("--depth", &value("--depth")?)?,
            "--threads" => threads = number("--threads", &value("--threads")?)?,
            "--part" => {
                part = match value("--part")?.as_str() {
                    "divergence" => Part::Divergence,
                    "check" => Part::Check,
                    "settings" => Part::Settings,
                    "speed" => Part::Speed,
                    other => Task::ALL
                        .into_iter()
                        .find(|task| task.name() == other)
                        .map(Part::Task)
                        .ok_or_else(|| CoverageError::Usage(format!("{other:?} is not a part")))?,
                }
            }
            "--four-bits" => with_four_bits = true,
            "--added-items" => with_added_items = true,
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
        stores,
        part,
        depth,
        threads,
        on_gpu,
        with_four_bits,
        with_added_items,
    })
}

/// Whether every limit of a divergence holds that was just measured, or
/// with `verdict` as the first argument, whether all records together pass.
pub(crate) fn run(arguments: &[String]) -> Result<bool, CoverageError> {
    if let [first, directory] = arguments
        && first == "verdict"
    {
        return verdict::run(Path::new(directory));
    }
    let options = parse(arguments)?;
    let texts = Texts::read(&options.texts)?;
    texts.ensure_expected()?;
    let prompt_time = PromptTime::of_the_measurement()?;
    let time = prompt_time.rendering_time();
    let loaded = load_model(&options)?;
    std::fs::create_dir_all(&options.out).map_err(io_error("create", &options.out))?;
    let path = record_path(&options)?;
    let mut record = record_of(&loaded, &options, &texts, &path)?;
    let with = Setting::of(&loaded, options.threads, prompt_time)?;
    eprintln!("anet-coverage: measured with {with:?}");
    match options.part {
        Part::Divergence => {
            let figures =
                divergence::measure(&loaded.model, &texts, options.depth, options.with_four_bits)?;
            record.limits = limits::of_divergence(&figures)?;
            record.divergence = Some(Measured { with, figures });
            record.write(&path)?;
            for limit in &record.limits {
                eprintln!("anet-coverage: {limit}");
            }
        }
        Part::Speed => {
            let figures = speeds::measure(&loaded.model, time)?;
            let chart = path.with_extension("speed.svg");
            std::fs::write(
                &chart,
                speeds::chart(&record.model_file, &with.machine, &figures),
            )
            .map_err(io_error("write", &chart))?;
            record.speed = Some(Measured { with, figures });
            record.write(&path)?;
        }
        Part::Check => {
            check_questions(&loaded, &texts, &record, time)?;
            return Ok(true);
        }
        Part::Settings => settle(&loaded, &texts, &mut record, &with, &path)?,
        Part::Task(task) => {
            measure_task(&loaded, &texts, &mut record, task, &options, with, &path)?
        }
    }
    eprintln!("anet-coverage: {}", path.display());
    Ok(options.part != Part::Divergence || record.limits.iter().all(|limit| limit.default_holds))
}

/// As many added documents as a rate of changed answers of about one in
/// ten would ask for.
const ADDED_DOCUMENTS_CHECKED: usize = 20;

/// Asks nothing and tells whether a later part would be refused.
fn check_questions(
    loaded: &Loaded,
    texts: &Texts,
    record: &Record,
    time: RenderingTime,
) -> Result<(), CoverageError> {
    for task in plan::tasks_of(record.kind) {
        for difficulty in settings::difficulties(*task).0 {
            for thinking in record.ways_of_thinking(*task) {
                let settings = TaskSettings {
                    difficulty: *difficulty,
                    longest_answer: settings::longest_allowed(*task),
                    thinking: *thinking,
                };
                let test = Run::Test {
                    documents: documents::first_documents(*task) + ADDED_DOCUMENTS_CHECKED,
                };
                for run in [Run::Trial, test] {
                    tasks::check(&loaded.model, texts, *task, settings, run, time)?;
                }
            }
        }
    }
    Ok(())
}

/// The spec names the files the default is decided on.
fn ensure_named_by_the_spec(record: &Record) -> Result<(), CoverageError> {
    if verdict::is_needed(&record.model_sha256) {
        return Ok(());
    }
    Err(CoverageError::Usage(format!(
        "{} with SHA-256 {} is not one of the four model files the measurement is defined on",
        record.model_file, record.model_sha256
    )))
}

/// Answers whose prompts tell different days would differ by more than the
/// precision, so trials, plan and tests all have one time.
fn ensure_the_time_of(
    what: &str,
    asked_at: Option<&PromptTime>,
    with: &Setting,
) -> Result<(), CoverageError> {
    if asked_at == with.prompt_time.as_ref() {
        return Ok(());
    }
    Err(CoverageError::Usage(format!(
        "the prompts of {what} were written at another time ({asked_at:?}) than this program writes them at ({:?})",
        with.prompt_time
    )))
}

fn ensure_committed(with: &Setting) -> Result<(), CoverageError> {
    if with.is_of_a_commit() {
        return Ok(());
    }
    Err(CoverageError::Usage(
        "a trial or a test has to be run by a program built from a commit, and this one was built with uncommitted changes".to_string(),
    ))
}

/// Whether trials asked with this setting may be added to the record, and
/// the time their prompts are written at.
fn ensure_trials_go_on(record: &Record, with: &Setting) -> Result<RenderingTime, CoverageError> {
    ensure_committed(with)?;
    ensure_named_by_the_spec(record)?;
    for trial in &record.trials {
        ensure_the_time_of("an earlier trial", trial.with.prompt_time.as_ref(), with)?;
    }
    with.rendering_time()
}

/// The plan of the record's trials, where tests may be asked under it with
/// this setting, and the time their prompts are written at.
fn plan_to_ask(
    record: &Record,
    with: &Setting,
    path: &Path,
) -> Result<(Plan, RenderingTime), CoverageError> {
    ensure_committed(with)?;
    ensure_named_by_the_spec(record)?;
    let plan = plan::settled_plan(record, path)?;
    ensure_the_time_of("the plan", plan.prompt_time.as_ref(), with)?;
    Ok((plan, with.rendering_time()?))
}

/// Runs the trials the record asks for one after the other, and writes the
/// plan they lead to.
fn settle(
    loaded: &Loaded,
    texts: &Texts,
    record: &mut Record,
    with: &Setting,
    path: &Path,
) -> Result<(), CoverageError> {
    let time = ensure_trials_go_on(record, with)?;
    loop {
        let (task, settings) = match plan::step(record)? {
            Step::Trial(task, settings) => (task, settings),
            Step::Done(plan) => {
                let file = plan::plan_path(path);
                plan.write(&file)?;
                eprintln!("anet-coverage: {}", file.display());
                return record.write(path);
            }
        };
        eprintln!(
            "anet-coverage: a trial of {} with {settings:?}",
            task.name()
        );
        let begun = record.trials.iter().position(|trial| {
            trial.figures.task == task
                && trial.figures.settings == settings
                && trial.with.is_comparable_with(with)
        });
        let index = begun.unwrap_or_else(|| {
            if record
                .trials
                .iter()
                .any(|trial| trial.figures.task == task && trial.figures.settings == settings)
            {
                eprintln!(
                    "anet-coverage: the earlier trial was asked with another setting, so this one begins again"
                );
            }
            record.trials.push(Measured {
                with: with.clone(),
                figures: TaskResult::new(task, settings),
            });
            record.trials.len() - 1
        });
        let mut result = record.trials[index].figures.clone();
        tasks::measure(
            &loaded.model,
            texts,
            Run::Trial,
            time,
            &mut result,
            |result| {
                record.trials[index].figures = result.clone();
                record.write(path)
            },
        )?;
    }
}

/// The test of `task` with these settings as far as the record holds it, or
/// a new one.
fn begun_test(
    record: &mut Record,
    task: Task,
    settings: TaskSettings,
    plan_sha256: &str,
    with: &Setting,
) -> Result<usize, CoverageError> {
    if record.tasks.iter().any(|test| {
        test.figures.has_eight_bit_answers()
            && test.figures.plan_sha256.as_deref() != Some(plan_sha256)
    }) {
        return Err(CoverageError::Usage(
            "the record holds eight-bit answers that were asked under another plan".to_string(),
        ));
    }
    let earlier = record
        .tasks
        .iter()
        .position(|earlier| earlier.figures.task == task && earlier.figures.settings == settings);
    if let Some(index) = earlier {
        let begun = &record.tasks[index];
        if !begun.with.is_comparable_with(with) {
            return Err(CoverageError::Usage(format!(
                "{} was begun with {:?} and cannot be continued with {with:?}; it needs the same program and the same setting, and where only the layers with experts in host memory differ, as much free memory on the card as then",
                task.name(),
                begun.with
            )));
        }
        return Ok(index);
    }
    record.tasks.push(Measured {
        with: with.clone(),
        figures: TaskResult {
            plan_sha256: Some(plan_sha256.to_string()),
            ..TaskResult::new(task, settings)
        },
    });
    Ok(record.tasks.len() - 1)
}

/// Runs a task as the plan says, or continues it, and goes on to the next
/// planned difficulty where full precision answers too few or too many
/// right.
fn measure_task(
    loaded: &Loaded,
    texts: &Texts,
    record: &mut Record,
    task: Task,
    options: &Options,
    with: Setting,
    path: &Path,
) -> Result<(), CoverageError> {
    let (plan, time) = plan_to_ask(record, &with, path)?;
    let plan_sha256 = plan.sha256()?;
    let documents = if options.with_added_items {
        verdict::documents_with_added(&options.out, task)?
    } else {
        documents::first_documents(task)
    };
    loop {
        let Some(settings) = plan::settings_now(record, &plan, task)? else {
            eprintln!(
                "anet-coverage: {} does not count for {}: no planned difficulty is left",
                record.model_file,
                task.name()
            );
            return Ok(());
        };
        let index = begun_test(record, task, settings, &plan_sha256, &with)?;
        let mut result = record.tasks[index].figures.clone();
        tasks::measure(
            &loaded.model,
            texts,
            Run::Test { documents },
            time,
            &mut result,
            |result| {
                record.tasks[index].figures = result.clone();
                record.write(path)
            },
        )?;
        if result.is_valid != Some(false) {
            return Ok(());
        }
    }
}

fn text_reader(model: &Model) -> Result<SharedStepContext<'_>, CoverageError> {
    SharedStepContext::for_comparison(model, READER_CELLS, KvCacheType::F16, READER_CELLS)
        .map_err(|error| site_error("open a context", error))
}

fn load_model(options: &Options) -> Result<Loaded, CoverageError> {
    let device = if options.on_gpu {
        ComputeDevice::Gpu {
            serving: ServingContext {
                tokens: match options.part {
                    Part::Divergence | Part::Speed => options.depth,
                    Part::Check | Part::Settings | Part::Task(_) => MOST_CONTEXT_CELLS,
                },
                context_use: anet_explain::memory::ContextUse::Chat {
                    sequences: NonZeroU32::MIN,
                    precision: CachePrecision::Full,
                    draft_tokens: 0,
                },
            },
        }
    } else {
        ComputeDevice::Cpu { repack: true }
    };
    load_from(
        &options.model,
        options.stores.as_deref(),
        options.threads,
        WIDE_BUDGET,
        device,
    )
    .map_err(|outcome| match outcome {
        LoadOutcome::Budget(needed) => site_error(
            "load",
            format!("the model needs {} MiB", needed.div_ceil(1 << 20)),
        ),
        LoadOutcome::Failed(error) => site_error("load", error),
    })
}

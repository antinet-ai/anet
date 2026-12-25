//! The record of one model's measurement (specs/0173, KVC-13), written
//! after every document, so an interrupted run loses little.

use super::Options;
use super::divergence::DivergenceFigure;
use super::items::Task;
use super::limits::LimitCheck;
use super::prompt_time::PromptTime;
use super::settings::{Thinking, ways_of_thinking};
use super::speeds::SpeedFigure;
use super::tasks::TaskResult;
use super::texts::Texts;
use crate::build_facts::{UNCOMMITTED, engine_commit, lm_binding_version};
use crate::speed::site_error;
use crate::{CoverageError, Loaded, io_error, machine};
use anet_explain::memory::precision::ModelKind;
use anet_explain::template_clock::RenderingTime;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

pub(super) const RECORD_SUFFIX: &str = ".cache-precision.json";

/// What one part was measured with.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Setting {
    pub(super) engine_commit: String,
    pub(super) runtime: String,
    pub(super) machine: String,
    pub(super) device: String,
    /// On a card, how many layers keep their experts in host memory, which
    /// follows from the memory that is free when the model is loaded.
    #[serde(default)]
    pub(super) host_expert_layers: Option<u32>,
    pub(super) threads: u32,
    pub(super) date: String,
    /// None in records of before the fixed time. That program ran no trial
    /// and no test of a model whose template reads the time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) prompt_time: Option<PromptTime>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Measured<T> {
    pub(super) with: Setting,
    pub(super) figures: T,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Record {
    pub(super) model_file: String,
    pub(super) model_sha256: String,
    pub(super) architecture: String,
    pub(super) kind: ModelKind,
    /// Records of before 2026-12-24 do not have it.
    #[serde(default)]
    pub(super) parameters: Option<u64>,
    pub(super) texts_sha256: String,
    pub(super) divergence: Option<Measured<Vec<DivergenceFigure>>>,
    #[serde(default)]
    pub(super) speed: Option<Measured<Vec<SpeedFigure>>>,
    /// How the model may answer about a document, in the order it is tried.
    #[serde(default)]
    pub(super) ways_of_thinking: Vec<Thinking>,
    /// At full precision alone; the settings of the tasks follow from them.
    #[serde(default)]
    pub(super) trials: Vec<Measured<TaskResult>>,
    #[serde(default)]
    pub(super) tasks: Vec<Measured<TaskResult>>,
    /// Those of the divergence; the tasks are held to theirs over all
    /// models together, by `verdict`.
    pub(super) limits: Vec<LimitCheck>,
}

/// Two machines can have the same system and number of cores.
fn processor_name() -> Result<String, CoverageError> {
    let found = if cfg!(target_os = "macos") {
        std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .and_then(|output| String::from_utf8(output.stdout).ok())
    } else if cfg!(target_os = "linux") {
        std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|facts| {
                let line = facts.lines().find(|line| line.starts_with("model name"))?;
                Some(line.split_once(':')?.1.to_string())
            })
            .or_else(|| std::fs::read_to_string("/proc/device-tree/model").ok())
    } else {
        std::env::var("PROCESSOR_IDENTIFIER").ok()
    };
    found
        .map(|name| name.trim_matches(['\0', ' ', '\n']).to_string())
        .filter(|name| !name.is_empty())
        .ok_or_else(|| site_error("machine", "the processor's name was not found"))
}

impl Setting {
    pub(super) fn of(
        loaded: &Loaded,
        threads: u32,
        prompt_time: PromptTime,
    ) -> Result<Self, CoverageError> {
        let facts = loaded.model.loaded_facts();
        Ok(Self {
            engine_commit: engine_commit()?,
            runtime: lm_binding_version()?,
            machine: format!("{}, {}", machine(), processor_name()?),
            device: facts.device,
            host_expert_layers: facts
                .gpu_placement
                .map(|placement| placement.host_expert_layers),
            threads,
            date: chrono::Utc::now().format("%Y-%m-%d").to_string(),
            prompt_time: Some(prompt_time),
        })
    }

    pub(super) fn rendering_time(&self) -> Result<RenderingTime, CoverageError> {
        self.prompt_time
            .as_ref()
            .map(PromptTime::rendering_time)
            .ok_or_else(|| {
                CoverageError::Usage("the setting has no time for the prompts".to_string())
            })
    }

    pub(super) fn is_of_a_commit(&self) -> bool {
        !self.engine_commit.ends_with(UNCOMMITTED)
    }

    /// Whether answers measured with the one can be compared with answers
    /// measured with the other: a test that runs for nights has two dates.
    pub(super) fn is_comparable_with(&self, other: &Self) -> bool {
        *self
            == Self {
                date: self.date.clone(),
                ..other.clone()
            }
    }
}

impl Record {
    pub(super) fn from_bytes(bytes: &[u8], path: &Path) -> Result<Self, CoverageError> {
        serde_json::from_slice(bytes).map_err(|error| {
            CoverageError::Usage(format!(
                "{} is not a record this program can read: {error}",
                path.display()
            ))
        })
    }

    /// Through a file beside it, so a crash leaves the earlier record.
    pub(super) fn write(&self, path: &Path) -> Result<(), CoverageError> {
        let unfinished = path.with_extension("unfinished");
        let written = serde_json::to_vec_pretty(self)?;
        std::fs::File::create(&unfinished)
            .and_then(|mut file| {
                file.write_all(&written)?;
                file.sync_all()
            })
            .map_err(io_error("write", &unfinished))?;
        std::fs::rename(&unfinished, path).map_err(io_error("write", path))
    }
}

pub(super) fn record_path(options: &Options) -> Result<PathBuf, CoverageError> {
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
pub(super) fn record_of(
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
    let model_file = options
        .model
        .file_name()
        .ok_or_else(|| CoverageError::Usage("the model file has no name".to_string()))?
        .to_string_lossy()
        .into_owned();
    let parameters = header
        .tensors
        .iter()
        .map(|tensor| tensor.dims.iter().product::<u64>())
        .sum();
    let chat_template = header
        .string("tokenizer.chat_template")
        .map_err(|error| site_error("header", error))?
        .ok_or_else(|| site_error("header", "the model has no chat template"))?;
    let new = Record {
        model_file,
        model_sha256: sha256.to_string(),
        architecture: loaded.model.shape().architecture.clone(),
        kind: ModelKind::of(loaded.model.shape(), has_experts),
        parameters: Some(parameters),
        texts_sha256: texts.sha256.clone(),
        divergence: None,
        speed: None,
        ways_of_thinking: ways_of_thinking(Task::Retrieval, loaded.model.shape(), chat_template)
            .into(),
        trials: Vec::new(),
        tasks: Vec::new(),
        limits: Vec::new(),
    };
    if !path.is_file() {
        return Ok(new);
    }
    let bytes = std::fs::read(path).map_err(io_error("read", path))?;
    let earlier = Record::from_bytes(&bytes, path)?;
    if earlier.model_sha256 != new.model_sha256 || earlier.texts_sha256 != new.texts_sha256 {
        return Err(CoverageError::Usage(format!(
            "{} is the record of another model or of other texts",
            path.display()
        )));
    }
    Ok(Record {
        parameters: new.parameters,
        ways_of_thinking: new.ways_of_thinking,
        ..earlier
    })
}

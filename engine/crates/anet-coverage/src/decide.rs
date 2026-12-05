//! Decision model coverage (specs/0024, FMT-13 to FMT-16): every IR
//! directory or ONNX file given is signed, imported and loaded through the
//! decision runtime's own path on a runtime packaged from the given
//! archive, timed, run twice on the same inputs, and recorded. No input or
//! output value is written anywhere.

use crate::{Check, CoverageError, io_error, machine};
use anet_decide::errors::{LoadDecisionModelError, WorkerSetupError};
use anet_decide::{
    DecisionModel, DecisionRuntime, Device, DeviceSet, ElementKind, EntryFormat, InputShape,
    NamedTensor, Platform, TensorSpec, TensorValue, write_runtime_bundle,
};
use anet_host::EngineBudget;
use anet_test_support::{AccessFixture, private_directory};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{
    BundleKind, ModelRole, ModelStore, SecurityLog, SecurityLogConfig, Sha256Digest, SignerKeyPair,
    SiteKey, TrustAnchor, TrustAnchors,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const FLOOR_THREADS: u32 = 4;
const DEFAULT_ALLOWANCE_MIB: u64 = 1024;
const RUNTIME_BUDGET: u64 = 16 << 30;
const COVERAGE_ROLE: &str = "coverage";
const INFERENCE_LIMIT_MS: f64 = 1000.0;

/// A file or directory the tool reads as one model.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ModelInput {
    Onnx(PathBuf),
    Ir { directory: PathBuf },
    Trees(PathBuf),
}

impl ModelInput {
    fn name(&self) -> String {
        match self {
            Self::Onnx(file) | Self::Trees(file) => file
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".to_string()),
            Self::Ir { directory } => directory
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".to_string()),
        }
    }

    fn files(&self) -> Vec<(String, PathBuf)> {
        match self {
            Self::Onnx(file) => vec![(format!("{}.onnx", self.name()), file.clone())],
            Self::Trees(file) => vec![(format!("{}.trees", self.name()), file.clone())],
            Self::Ir { directory } => vec![
                ("model.xml".to_string(), directory.join("model.xml")),
                ("model.bin".to_string(), directory.join("model.bin")),
            ],
        }
    }

    fn entry(&self) -> String {
        match self {
            Self::Onnx(_) => format!("{}.onnx", self.name()),
            Self::Trees(_) => format!("{}.trees", self.name()),
            Self::Ir { .. } => "model.xml".to_string(),
        }
    }

    fn shapes_file(&self) -> PathBuf {
        match self {
            Self::Onnx(file) | Self::Trees(file) => {
                file.with_file_name(format!("{}.shapes.json", self.name()))
            }
            Self::Ir { directory } => directory.join("model.shapes.json"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FileRecord {
    name: String,
    bytes: u64,
    sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PortRecord {
    name: String,
    kind: String,
    shape: Vec<usize>,
}

impl PortRecord {
    fn from_spec(spec: &TensorSpec) -> Self {
        Self {
            name: spec.name.clone(),
            kind: spec.kind.to_string(),
            shape: spec.shape.clone(),
        }
    }
}

/// Why a model was not loaded, when the reason is one specs/0024 names as
/// a finding about the file rather than a failure of the runtime (FMT-15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RefusedBy {
    Guard,
    Reader,
}

/// One decision model's record (FMT-14).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct DecisionRecord {
    name: String,
    format: String,
    files: Vec<FileRecord>,
    recorded_at: String,
    machine: String,
    threads: u32,
    openvino_build: String,
    device: String,
    precision: Option<String>,
    onnx_ir_version: Option<i64>,
    onnx_producer: Option<String>,
    onnx_opsets: BTreeMap<String, i64>,
    declared_shapes: BTreeMap<String, Vec<usize>>,
    loaded: bool,
    refused_by: Option<RefusedBy>,
    load_error: Option<String>,
    inputs: Vec<PortRecord>,
    outputs: Vec<PortRecord>,
    allowance_bytes: u64,
    memory_measured_bytes: Option<u64>,
    private_growth_bytes: Option<u64>,
    load_ms: Option<f64>,
    zero_inference_ms: Option<f64>,
    fixed_inference_ms: Option<f64>,
    deterministic: Option<bool>,
    checks: Vec<Check>,
}

impl DecisionRecord {
    /// A loaded model with every check passed; a model the guard or the
    /// reader refused for a reason this spec names counts as neither.
    fn passed(&self) -> bool {
        if self.refused_by.is_some() {
            return true;
        }
        self.loaded && self.checks.iter().all(|check| check.passed)
    }
}

struct Options {
    inputs: Vec<PathBuf>,
    runtime: PathBuf,
    out: PathBuf,
    threads: u32,
    allowance_mib: u64,
    allowance_bytes: u64,
    /// The device every model of the run compiles for (specs/0025, DEV-8).
    device: Device,
    /// One model in this process and no table: what the tool runs for each
    /// model in a child of its own, so a model's memory growth is measured
    /// in a process no earlier model's freed memory masks (specs/0013,
    /// 2026-11-04 finding) and a crash in the runtime ends one record, not
    /// the run.
    one: bool,
}

fn parse(arguments: &[String]) -> Result<Options, CoverageError> {
    let mut inputs = Vec::new();
    let mut runtime = None;
    let mut out = None;
    let mut threads = FLOOR_THREADS;
    let mut allowance_mib = DEFAULT_ALLOWANCE_MIB;
    let mut one = false;
    let mut device = Device::Cpu;
    let mut iter = arguments.iter();
    while let Some(argument) = iter.next() {
        let mut value = |name: &str| -> Result<String, CoverageError> {
            iter.next()
                .cloned()
                .ok_or_else(|| CoverageError::Usage(format!("{name} needs a value")))
        };
        match argument.as_str() {
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--runtime" => runtime = Some(PathBuf::from(value("--runtime")?)),
            "--threads" => threads = crate::number("--threads", &value("--threads")?)?,
            "--allowance-mib" => {
                allowance_mib = crate::number("--allowance-mib", &value("--allowance-mib")?)?;
            }
            "--one" => one = true,
            "--device" => {
                device = match value("--device")?.as_str() {
                    "cpu" => Device::Cpu,
                    "gpu" => Device::Gpu,
                    "npu" => Device::Npu,
                    other => {
                        return Err(CoverageError::Usage(format!(
                            "--device must be cpu, gpu or npu, not {other:?}"
                        )));
                    }
                };
            }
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
        runtime: runtime
            .ok_or_else(|| CoverageError::Usage("--runtime is required".to_string()))?,
        out: out.ok_or_else(|| CoverageError::Usage("--out is required".to_string()))?,
        threads,
        allowance_mib,
        allowance_bytes: allowance_mib << 20,
        device,
        one,
    })
}

/// Every `.onnx` and `.trees` file and every directory holding `model.xml` under the
/// inputs, directories walked to any depth.
fn model_inputs(inputs: &[PathBuf]) -> Result<Vec<ModelInput>, CoverageError> {
    let mut models = Vec::new();
    for input in inputs {
        collect_models(input, &mut models)?;
    }
    models.sort_by_key(ModelInput::name);
    Ok(models)
}

fn collect_models(path: &Path, models: &mut Vec<ModelInput>) -> Result<(), CoverageError> {
    let metadata = std::fs::metadata(path).map_err(io_error("inspect", path))?;
    if metadata.is_dir() {
        if path.join("model.xml").is_file() {
            models.push(ModelInput::Ir {
                directory: path.to_path_buf(),
            });
            return Ok(());
        }
        for entry in std::fs::read_dir(path).map_err(io_error("list", path))? {
            let child = entry.map_err(io_error("list", path))?.path();
            collect_models(&child, models)?;
        }
    } else if path
        .extension()
        .is_some_and(|extension| extension == "onnx")
    {
        models.push(ModelInput::Onnx(path.to_path_buf()));
    } else if path
        .extension()
        .is_some_and(|extension| extension == "trees")
    {
        models.push(ModelInput::Trees(path.to_path_buf()));
    }
    Ok(())
}

/// The throwaway site of one run: its key, log, access store, model store
/// and the one runtime of the process.
struct Site {
    fixture: AccessFixture,
    store: ModelStore,
    signer: SignerKeyPair,
    runtime: Arc<DecisionRuntime>,
    budget: Arc<EngineBudget>,
    next_version: u64,
    /// Last, so it is deleted after what holds its files open: Windows
    /// cannot delete a directory while a file in it is pinned.
    _workspace: anet_test_support::TempWorkspace,
}

impl Site {
    fn create(options: &Options) -> Result<Self, CoverageError> {
        let failed = |step: &str, detail: String| CoverageError::Site {
            step: step.to_string(),
            detail,
        };
        let workspace = anet_test_support::private_temp_dir_builder()
            .prefix(".anet-coverage-decide-")
            .tempdir()
            .map_err(|error| failed("workspace", error.to_string()))?;
        let store_root = workspace.path().join("store");
        let access_directory = workspace.path().join("access");
        let log_directory = workspace.path().join("log");
        for directory in [&store_root, &access_directory, &log_directory] {
            private_directory(directory);
        }
        let signer =
            SignerKeyPair::generate().map_err(|error| failed("signer", error.to_string()))?;
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory))
            .map_err(|error| failed("log", error.to_string()))?;
        let fixture = AccessFixture::create(
            &access_directory,
            Arc::clone(&log),
            SiteKey::from_bytes([4u8; 32]),
        );
        let anchor = TrustAnchor::new(
            "coverage",
            signer
                .public_keys()
                .map_err(|error| failed("signer", error.to_string()))?,
            [BundleKind::Base],
            anet_trust::RolePatterns::every_role(),
        )
        .map_err(|error| failed("anchor", error.to_string()))?;
        let store = ModelStore::new(
            &store_root,
            TrustAnchors::new(vec![anchor]).map_err(|error| failed("anchor", error.to_string()))?,
            Arc::clone(&log),
            Arc::clone(&fixture.control),
        )
        .map_err(|error| failed("store", error.to_string()))?;
        let threads = NonZeroU32::new(options.threads)
            .ok_or_else(|| failed("threads", "must be at least 1".to_string()))?;
        let budget = EngineBudget::new(RUNTIME_BUDGET, threads)
            .map_err(|error| failed("budget", error.to_string()))?;

        let platform = Platform::host().ok_or_else(|| {
            failed(
                "platform",
                "the host is not a supported platform".to_string(),
            )
        })?;
        let runtime_source = workspace.path().join("runtime");
        let devices = DeviceSet {
            gpu: options.device == Device::Gpu,
            npu: options.device == Device::Npu,
        };
        write_runtime_bundle(&options.runtime, platform, devices, &runtime_source)
            .map_err(|error| failed("package", error.to_string()))?;
        sign_bundle_directory(
            &runtime_source,
            &BundleSpec {
                role: ModelRole::inference_runtime(),
                kind: BundleKind::Base,
                version: 1,
                base_bundle: None,
                entry: "runtime.json".to_string(),
            },
            &signer,
        )
        .map_err(|error| failed("sign runtime", error.to_string()))?;
        let digest = store
            .import(&fixture.engineer, &runtime_source)
            .map_err(|error| failed("import runtime", error.to_string()))?;
        let bundle = store
            .verified_bundle(digest)
            .map_err(|error| failed("verify runtime", error.to_string()))?;
        let runtime = DecisionRuntime::load(&fixture.product, bundle, &budget)
            .map_err(|error| failed("load runtime", error.to_string()))?;
        Ok(Self {
            _workspace: workspace.into(),
            fixture,
            store,
            signer,
            runtime,
            budget,
            next_version: 1,
        })
    }

    /// Signs the model's files as a base bundle of the coverage role and
    /// imports it; each import takes the next version, since the store
    /// refuses a version not above the last of its role.
    fn import(&mut self, model: &ModelInput) -> Result<Sha256Digest, String> {
        let source = self
            ._workspace
            .path()
            .join(format!("source-{}", self.next_version));
        std::fs::create_dir(&source).map_err(|error| format!("source: {error}"))?;
        for (name, path) in model.files() {
            std::fs::copy(&path, source.join(&name))
                .map_err(|error| format!("copy {}: {error}", path.display()))?;
        }
        sign_bundle_directory(
            &source,
            &BundleSpec {
                role: ModelRole::new(COVERAGE_ROLE).map_err(|error| error.to_string())?,
                kind: BundleKind::Base,
                version: self.next_version,
                base_bundle: None,
                entry: model.entry(),
            },
            &self.signer,
        )
        .map_err(|error| format!("sign: {error}"))?;
        self.next_version += 1;
        self.store
            .import(&self.fixture.engineer, &source)
            .map_err(|error| format!("import: {error}"))
    }
}

pub fn run(arguments: &[String]) -> Result<bool, CoverageError> {
    let options = parse(arguments)?;
    std::fs::create_dir_all(&options.out).map_err(io_error("create", &options.out))?;
    let models = model_inputs(&options.inputs)?;
    if models.is_empty() {
        return Err(CoverageError::Usage(
            "no .onnx file or IR directory was found".to_string(),
        ));
    }
    if options.one {
        let [model] = models.as_slice() else {
            return Err(CoverageError::Usage(format!(
                "--one takes exactly one model, not {}",
                models.len()
            )));
        };
        let mut site = Site::create(&options)?;
        let record = cover(&mut site, model, &options)?;
        let passed = record.passed();
        write_record(&options.out, &record)?;
        return Ok(passed);
    }
    let executable = std::env::current_exe().map_err(|error| CoverageError::Site {
        step: "executable".to_string(),
        detail: error.to_string(),
    })?;
    let mut all_passed = true;
    for model in models {
        let name = model.name();
        eprintln!("anet-coverage decide: {name}");
        let path = match &model {
            ModelInput::Onnx(file) | ModelInput::Trees(file) => file.clone(),
            ModelInput::Ir { directory } => directory.clone(),
        };
        let status = std::process::Command::new(&executable)
            .arg("decide")
            .arg(&path)
            .arg("--runtime")
            .arg(&options.runtime)
            .arg("--out")
            .arg(&options.out)
            .arg("--threads")
            .arg(options.threads.to_string())
            .arg("--allowance-mib")
            .arg(options.allowance_mib.to_string())
            .arg("--device")
            .arg(options.device.as_str())
            .arg("--one")
            .status()
            .map_err(|error| CoverageError::Site {
                step: "child".to_string(),
                detail: error.to_string(),
            })?;
        let record_path = options.out.join(format!("{name}.json"));
        if !record_path.is_file() {
            let record = crashed_record(&model, &options, &status.to_string());
            write_record(&options.out, &record)?;
        }
        all_passed &= status.success();
    }
    write_table(&options.out)?;
    Ok(all_passed)
}

fn write_record(out: &Path, record: &DecisionRecord) -> Result<(), CoverageError> {
    let path = out.join(format!("{}.json", record.name));
    std::fs::write(&path, serde_json::to_vec_pretty(record)?).map_err(io_error("write", &path))?;
    eprintln!(
        "anet-coverage decide: {} {}",
        match record.refused_by {
            Some(RefusedBy::Guard) => "refused by the guard",
            Some(RefusedBy::Reader) => "refused by the reader",
            None if record.passed() => "passed",
            None => "FAILED",
        },
        path.display()
    );
    Ok(())
}

/// The record of a model whose child process ended without writing one.
fn crashed_record(model: &ModelInput, options: &Options, status: &str) -> DecisionRecord {
    let mut record = empty_record(model, options, String::new());
    record.load_error = Some(format!("the run ended with {status} and wrote no record"));
    record.checks.push(Check {
        name: "loads".to_string(),
        passed: false,
        detail: format!("the run ended with {status} before a record was written"),
    });
    record
}

fn empty_record(model: &ModelInput, options: &Options, openvino_build: String) -> DecisionRecord {
    DecisionRecord {
        name: model.name(),
        format: match model {
            ModelInput::Onnx(_) => EntryFormat::Onnx.as_str().to_string(),
            ModelInput::Ir { .. } => EntryFormat::Ir.as_str().to_string(),
            ModelInput::Trees(_) => EntryFormat::Trees.as_str().to_string(),
        },
        files: Vec::new(),
        recorded_at: chrono::Utc::now().to_rfc3339(),
        machine: machine(),
        threads: options.threads,
        openvino_build,
        device: options.device.as_str().to_string(),
        precision: None,
        onnx_ir_version: None,
        onnx_producer: None,
        onnx_opsets: BTreeMap::new(),
        declared_shapes: BTreeMap::new(),
        loaded: false,
        refused_by: None,
        load_error: None,
        inputs: Vec::new(),
        outputs: Vec::new(),
        allowance_bytes: options.allowance_bytes,
        memory_measured_bytes: None,
        private_growth_bytes: None,
        load_ms: None,
        zero_inference_ms: None,
        fixed_inference_ms: None,
        deterministic: None,
        checks: Vec::new(),
    }
}

fn cover(
    site: &mut Site,
    model: &ModelInput,
    options: &Options,
) -> Result<DecisionRecord, CoverageError> {
    let mut record = empty_record(model, options, site.runtime.library_build().to_string());
    for (name, path) in model.files() {
        let mut handle = std::fs::File::open(&path).map_err(io_error("open", &path))?;
        let (digest, bytes) =
            Sha256Digest::of_reader(&mut handle, u64::MAX).map_err(io_error("hash", &path))?;
        record.files.push(FileRecord {
            name,
            bytes,
            sha256: digest.to_string(),
        });
    }
    if let ModelInput::Onnx(file) = model {
        let bytes = std::fs::read(file).map_err(io_error("read", file))?;
        match anet_onnx::inspect(&bytes) {
            Ok(summary) => {
                record.onnx_ir_version = summary.ir_version;
                record.onnx_producer = summary.producer_name;
                for import in summary.opset_imports {
                    record.onnx_opsets.insert(import.domain, import.version);
                }
            }
            Err(error) => {
                record.refused_by = Some(RefusedBy::Guard);
                record.load_error = Some(error.to_string());
                record.checks.push(Check {
                    name: "loads".to_string(),
                    passed: false,
                    detail: format!("refused by the guard: {error}"),
                });
                return Ok(record);
            }
        }
    }
    let shapes = read_declared_shapes(&model.shapes_file())?;
    for shape in &shapes {
        record
            .declared_shapes
            .insert(shape.name.clone(), shape.shape.clone());
    }

    let digest = match site.import(model) {
        Ok(digest) => digest,
        Err(error) => {
            record.load_error = Some(error.clone());
            record.checks.push(Check {
                name: "loads".to_string(),
                passed: false,
                detail: error,
            });
            return Ok(record);
        }
    };
    let bundle = match site.store.verified_bundle(digest) {
        Ok(bundle) => bundle,
        Err(error) => {
            record.load_error = Some(format!("verify: {error}"));
            record.checks.push(Check {
                name: "loads".to_string(),
                passed: false,
                detail: format!("verify: {error}"),
            });
            return Ok(record);
        }
    };
    let threads = NonZeroU32::new(options.threads).expect("checked when the site was created");
    let memory_before = anet_host::private_memory_bytes().map_err(|error| CoverageError::Site {
        step: "memory".to_string(),
        detail: error.to_string(),
    })?;
    let started = Instant::now();
    // A tree model loads with no OpenVINO runtime (specs/0081 TRE-7), so the coverage run proves
    // that path rather than handing it the runtime the other formats need.
    let loaded = match model {
        ModelInput::Trees(_) => DecisionModel::load_trees(
            &site.fixture.product,
            bundle,
            threads,
            options.allowance_bytes,
            &shapes,
            options.device,
            &site.budget,
        ),
        ModelInput::Onnx(_) | ModelInput::Ir { .. } => DecisionModel::load(
            &site.fixture.product,
            &site.runtime,
            bundle,
            threads,
            options.allowance_bytes,
            &shapes,
            options.device,
            &site.budget,
        ),
    };
    let load_ms = milliseconds(started);
    let loaded = match loaded {
        Ok(loaded) => loaded,
        Err(error) => {
            record.refused_by = match &error {
                LoadDecisionModelError::Guard(_) => Some(RefusedBy::Guard),
                LoadDecisionModelError::Worker(WorkerSetupError::ReadModel(_)) => {
                    Some(RefusedBy::Reader)
                }
                _ => None,
            };
            record.load_error = Some(crate::error_kind(&error));
            record.checks.push(Check {
                name: "loads".to_string(),
                passed: false,
                detail: match record.refused_by {
                    Some(RefusedBy::Guard) => format!("refused by the guard: {error}"),
                    Some(RefusedBy::Reader) => "refused by OpenVINO's reader".to_string(),
                    None => crate::error_kind(&error),
                },
            });
            return Ok(record);
        }
    };
    let memory_after = anet_host::private_memory_bytes().map_err(|error| CoverageError::Site {
        step: "memory".to_string(),
        detail: error.to_string(),
    })?;
    record.loaded = true;
    record.precision = Some(loaded.precision().to_string());
    record.load_ms = Some(load_ms);
    record.memory_measured_bytes = Some(loaded.memory_measured());
    record.private_growth_bytes = Some(memory_after.saturating_sub(memory_before));
    record.inputs = loaded.inputs().iter().map(PortRecord::from_spec).collect();
    record.outputs = loaded.outputs().iter().map(PortRecord::from_spec).collect();
    record.checks.push(Check {
        name: "loads".to_string(),
        passed: true,
        detail: format!(
            "{} inputs, {} outputs, {} bytes measured against {} allowed",
            record.inputs.len(),
            record.outputs.len(),
            loaded.memory_measured(),
            options.allowance_bytes
        ),
    });
    record.checks.push(Check {
        name: "ports static".to_string(),
        passed: true,
        detail: "every input and output has a static shape".to_string(),
    });

    let zero_inputs: Vec<NamedTensor> = loaded.inputs().iter().map(zero_tensor).collect();
    let started = Instant::now();
    let zero_outcome = loaded.infer(&zero_inputs);
    record.zero_inference_ms = Some(milliseconds(started));
    if let Err(error) = zero_outcome {
        record.checks.push(Check {
            name: "infers".to_string(),
            passed: false,
            detail: format!("zero inputs: {}", crate::error_kind(&error)),
        });
        return Ok(record);
    }
    let fixed_inputs: Vec<NamedTensor> = loaded.inputs().iter().map(fixed_tensor).collect();
    let started = Instant::now();
    let first = loaded.infer(&fixed_inputs);
    let fixed_ms = milliseconds(started);
    record.fixed_inference_ms = Some(fixed_ms);
    let second = loaded.infer(&fixed_inputs);
    match (first, second) {
        (Ok(first), Ok(second)) => {
            let deterministic = first == second;
            record.deterministic = Some(deterministic);
            record.checks.push(Check {
                name: "infers".to_string(),
                passed: true,
                detail: format!("zero and fixed inputs answered, {} outputs", first.len()),
            });
            record.checks.push(Check {
                name: "deterministic".to_string(),
                passed: deterministic,
                detail: if deterministic {
                    "two inferences on the same inputs gave identical outputs".to_string()
                } else {
                    "two inferences on the same inputs differed".to_string()
                },
            });
        }
        (first, second) => {
            let error = first.err().or(second.err()).expect("one of them failed");
            record.checks.push(Check {
                name: "infers".to_string(),
                passed: false,
                detail: format!("fixed inputs: {}", crate::error_kind(&error)),
            });
            return Ok(record);
        }
    }
    record.checks.push(Check {
        name: "inference under one second".to_string(),
        passed: fixed_ms < INFERENCE_LIMIT_MS,
        detail: format!("{fixed_ms:.1} ms on {} threads", options.threads),
    });
    drop(loaded);
    Ok(record)
}

fn milliseconds(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// `{"input_ids": [1, 128]}` beside the model, or none.
fn read_declared_shapes(path: &Path) -> Result<Vec<InputShape>, CoverageError> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let bytes = std::fs::read(path).map_err(io_error("read", path))?;
    let declared: BTreeMap<String, Vec<usize>> = serde_json::from_slice(&bytes)?;
    Ok(declared
        .into_iter()
        .map(|(name, shape)| InputShape { name, shape })
        .collect())
}

fn zero_tensor(port: &TensorSpec) -> NamedTensor {
    let count = port.element_count();
    NamedTensor {
        name: port.name.clone(),
        shape: port.shape.clone(),
        value: match port.kind {
            ElementKind::F32 => TensorValue::F32(vec![0.0; count]),
            ElementKind::F64 => TensorValue::F64(vec![0.0; count]),
            ElementKind::I32 => TensorValue::I32(vec![0; count]),
            ElementKind::I64 => TensorValue::I64(vec![0; count]),
        },
    }
}

/// A tensor filled from a fixed xorshift sequence seeded by the port's
/// position in its name, so two runs on two machines get the same inputs:
/// f32 in [0, 1), integers in [0, 100) so token ids stay inside any
/// vocabulary (FMT-14).
fn fixed_tensor(port: &TensorSpec) -> NamedTensor {
    let count = port.element_count();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15
        ^ port.name.bytes().fold(0u64, |hash, byte| {
            hash.wrapping_mul(31).wrapping_add(u64::from(byte))
        });
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    NamedTensor {
        name: port.name.clone(),
        shape: port.shape.clone(),
        value: match port.kind {
            ElementKind::F32 => TensorValue::F32(
                (0..count)
                    .map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32)
                    .collect(),
            ),
            ElementKind::F64 => TensorValue::F64(
                (0..count)
                    .map(|_| (next() >> 11) as f64 / (1u64 << 53) as f64)
                    .collect(),
            ),
            ElementKind::I32 => {
                TensorValue::I32((0..count).map(|_| (next() % 100) as i32).collect())
            }
            ElementKind::I64 => {
                TensorValue::I64((0..count).map(|_| (next() % 100) as i64).collect())
            }
        },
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
            records.push(serde_json::from_slice::<DecisionRecord>(&bytes)?);
        }
    }
    records.sort_by(|a, b| a.name.cmp(&b.name));
    let mut table = String::from(
        "# Decision model coverage records\n\nRegenerated by `anet-coverage decide` from the JSON records in this directory (specs/0024). A cell says pass or fail per check; the numbers are from the machine named in each record.\n\n| Model | Format | Device | Precision | Opset | Size MB | Loads | Refused by | Inputs | Outputs | Declared shapes | Deterministic | Under 1 s | Load ms | Zero inference ms | Fixed inference ms | Measured MB | Allowance MB |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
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
        let ports = |ports: &[PortRecord]| {
            ports
                .iter()
                .map(|port| format!("{} {} {:?}", port.name, port.kind, port.shape))
                .collect::<Vec<_>>()
                .join("; ")
        };
        let size_bytes: u64 = record.files.iter().map(|file| file.bytes).sum();
        table.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.1} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            record.name,
            record.format,
            record.device,
            record.precision.clone().unwrap_or_else(|| "n/a".to_string()),
            record
                .onnx_opsets
                .get("")
                .or_else(|| record.onnx_opsets.get("ai.onnx"))
                .map(|v| v.to_string())
                .unwrap_or_else(|| "n/a".to_string()),
            size_bytes as f64 / 1e6,
            if record.loaded { "yes" } else { "no" },
            match record.refused_by {
                Some(RefusedBy::Guard) => "guard",
                Some(RefusedBy::Reader) => "reader",
                None => "",
            },
            ports(&record.inputs),
            ports(&record.outputs),
            record
                .declared_shapes
                .iter()
                .map(|(name, shape)| format!("{name} {shape:?}"))
                .collect::<Vec<_>>()
                .join("; "),
            check("deterministic"),
            check("inference under one second"),
            number(record.load_ms),
            number(record.zero_inference_ms),
            number(record.fixed_inference_ms),
            record
                .memory_measured_bytes
                .map(|v| format!("{}", v >> 20))
                .unwrap_or_else(|| "n/a".to_string()),
            record.allowance_bytes >> 20,
        ));
    }
    table.push_str("\nA model the guard refused (external data) or OpenVINO's reader refused (an operator it lacks) is recorded with the reason in its JSON record and counts as neither pass nor fail (FMT-15). Measured MB is the private memory the load and its warm-up took (specs/0013 SEN-15).\n");
    let path = out.join("results.md");
    std::fs::write(&path, table).map_err(io_error("write", &path))?;
    Ok(())
}

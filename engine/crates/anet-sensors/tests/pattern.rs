//! Tests for specs/0013 on the exported sensor-pattern model. They need
//! `ANET_TEST_OPENVINO_DIR` (as the decision runtime's tests) and
//! `ANET_TEST_SENSOR_MODEL_DIR`, the export tool's output directory.

use anet_decide::{
    DecisionModel, DecisionRuntime, ElementKind, NamedTensor, Platform, TensorSpec, TensorValue,
    write_runtime_bundle,
};
use anet_host::EngineBudget;
use anet_pipeline::{
    ExplainError, Explainer, ExplainerIdentity, ExplanationRequest, Pipeline, Route, Task,
    input_digest,
};
use anet_records::{DecisionId, DecisionRecords, ReadRecord, SiteKey};
use anet_sensors::{
    CONTEXT_LENGTH, FORECAST_ERROR_OUTPUT, FREQUENCY_ERROR_OUTPUT, INPUT_NAME, NoiseFloor,
    PatternTask, PatternTaskConfig, SCORED_LENGTH, ScoringModes, SensorWindow, TASK_NAME,
    TIME_ERROR_OUTPUT, UrgencyBands, WINDOW_LENGTH,
};
use anet_test_support::{AccessFixture, delete_at_exit, private_directory};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{
    BundleKind, ModelRole, ModelStore, SecurityLog, SecurityLogConfig, Session, Sha256Digest,
    SignerKeyPair, TrustAnchor, TrustAnchors,
};
use chrono::{DateTime, TimeZone, Utc};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

const OPENVINO_DIR_VARIABLE: &str = "ANET_TEST_OPENVINO_DIR";
const SENSOR_MODEL_DIR_VARIABLE: &str = "ANET_TEST_SENSOR_MODEL_DIR";
const BUNDLE_FILES: [&str; 3] = ["model.xml", "model.bin", "provenance.json"];
/// The memory allowance of the exported model (specs/0013 SEN-13): 80 MB
/// were measured on Linux arm64 and 91 MB on macOS, with margin.
const MODEL_ALLOWANCE: u64 = 256 << 20;
const REFERENCE_SAMPLES: usize = 2048;

fn directory_from(variable: &str, what: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(variable).unwrap_or_else(|| panic!("Set {variable} to {what}")))
}

fn openvino_dir() -> PathBuf {
    directory_from(
        OPENVINO_DIR_VARIABLE,
        "the root of an unpacked OpenVINO 2026.4.1 archive",
    )
}

fn sensor_model_dir() -> PathBuf {
    directory_from(
        SENSOR_MODEL_DIR_VARIABLE,
        "the export tool's output directory",
    )
}

/// A store with the signed runtime and sensor bundles, the loaded runtime,
/// the budget and a records stream: a process loads one runtime, so the
/// model is loaded from here as often as a test needs.
struct Site {
    store: ModelStore,
    runtime: Arc<DecisionRuntime>,
    model_digest: Sha256Digest,
    records: Arc<DecisionRecords>,
    budget: Arc<EngineBudget>,
    access: AccessFixture,
}

impl Site {
    fn load_model(&self) -> Arc<DecisionModel> {
        Arc::new(self.load_model_with_allowance(MODEL_ALLOWANCE).unwrap())
    }

    fn load_model_with_allowance(
        &self,
        allowance: u64,
    ) -> Result<DecisionModel, anet_decide::errors::LoadDecisionModelError> {
        DecisionModel::load(
            &self.access.product,
            &self.runtime,
            self.store.verified_bundle(self.model_digest).unwrap(),
            NonZeroU32::MIN,
            allowance,
            &PatternTask::declared_input_shapes(),
            anet_decide::Device::Cpu,
            &self.budget,
        )
    }

    /// The entry once and the weights twice: the least any allowance may be.
    fn floor(&self) -> u64 {
        let export = sensor_model_dir();
        let size = |name: &str| std::fs::metadata(export.join(name)).unwrap().len();
        size("model.xml") + 2 * size("model.bin")
    }
}

/// The site and the model every test shares.
struct Loaded {
    site: Site,
    model: Arc<DecisionModel>,
}

fn site() -> Site {
    let openvino = openvino_dir();
    let export = sensor_model_dir();
    let workspace = delete_at_exit(anet_test_support::private_temp_dir());
    let store_root = workspace.join("store");
    let log_directory = workspace.join("security-log");
    let records_directory = workspace.join("decision-log");
    let access_log_directory = workspace.join("access-log");
    let access_directory = workspace.join("access");
    for directory in [
        &store_root,
        &log_directory,
        &records_directory,
        &access_log_directory,
        &access_directory,
    ] {
        private_directory(directory);
    }
    let (security_log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
    let (access_log, _) =
        SecurityLog::create(SecurityLogConfig::new(&access_log_directory)).unwrap();
    let access = AccessFixture::create(
        &access_directory,
        access_log,
        SiteKey::from_bytes([9u8; 32]),
    );
    let signer = SignerKeyPair::generate().unwrap();
    let anchor = TrustAnchor::new(
        "vendor",
        signer.public_keys().unwrap(),
        [BundleKind::Base],
        anet_trust::RolePatterns::every_role(),
    )
    .unwrap();
    let store = ModelStore::new(
        &store_root,
        TrustAnchors::new(vec![anchor]).unwrap(),
        security_log,
        Arc::clone(&access.control),
    )
    .unwrap();

    let runtime_source = workspace.join("runtime-source");
    write_runtime_bundle(
        &openvino,
        Platform::host().unwrap(),
        anet_decide::DeviceSet::CPU_ONLY,
        &runtime_source,
    )
    .unwrap();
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
    .unwrap();
    let runtime_digest = store.import(&access.engineer, &runtime_source).unwrap();
    let budget = EngineBudget::new(16 << 30, NonZeroU32::MIN).unwrap();
    let runtime = DecisionRuntime::load(
        &access.product,
        store.verified_bundle(runtime_digest).unwrap(),
        &budget,
    )
    .unwrap();

    let model_source = workspace.join("sensor-source");
    std::fs::create_dir(&model_source).unwrap();
    for name in BUNDLE_FILES {
        std::fs::copy(export.join(name), model_source.join(name)).unwrap();
    }
    sign_bundle_directory(
        &model_source,
        &BundleSpec {
            role: ModelRole::new(TASK_NAME).unwrap(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: "model.xml".to_string(),
        },
        &signer,
    )
    .unwrap();
    let model_digest = store.import(&access.engineer, &model_source).unwrap();
    let (records, _initial_key) = DecisionRecords::create(
        &records_directory,
        SiteKey::from_bytes([5u8; 32]),
        30,
        Arc::clone(&access.control),
    )
    .unwrap();
    Site {
        store,
        runtime,
        model_digest,
        records: Arc::new(records),
        budget,
        access,
    }
}

static LOADED: LazyLock<Loaded> = LazyLock::new(|| {
    let site = site();
    let model = site.load_model();
    Loaded { site, model }
});

/// The shared site and model. Reads the settings first, so a run without
/// them names them in every test instead of reporting the poisoned `LOADED`
/// the first test left behind (specs/0017 REV-5).
fn shared_site_and_model() -> &'static Loaded {
    openvino_dir();
    sensor_model_dir();
    &LOADED
}

/// A small deterministic generator for the synthetic signals: xorshift64*
/// for uniform bits and Box-Muller for normal noise.
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (bits >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let first = self.uniform().max(f64::MIN_POSITIVE);
        let second = self.uniform();
        (-2.0 * first.ln()).sqrt() * (std::f64::consts::TAU * second).cos()
    }
}

/// A sine of the given amplitude and period over the noise, offset by
/// `offset`, from sample `start` on.
fn signal(
    noise: &mut Noise,
    count: usize,
    start: usize,
    offset: f64,
    amplitude: f64,
    noise_sigma: f64,
) -> Vec<f32> {
    (start..start + count)
        .map(|index| {
            let phase = std::f64::consts::TAU * index as f64 / 64.0;
            (offset + amplitude * phase.sin() + noise_sigma * noise.normal()) as f32
        })
        .collect()
}

fn at(minute: u32) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 11, 4, 10, minute, 0).unwrap()
}

/// The reference series, a normal window that continues it, and a window
/// whose last 40 samples carry a burst of ±6.
fn reference_and_windows() -> (Vec<f32>, SensorWindow, SensorWindow) {
    let mut noise = Noise(0x9E37_79B9_7F4A_7C15);
    let reference = signal(&mut noise, REFERENCE_SAMPLES, 0, 10.0, 3.0, 0.2);
    let normal_samples = signal(&mut noise, WINDOW_LENGTH, REFERENCE_SAMPLES, 10.0, 3.0, 0.2);
    let mut burst_samples = signal(
        &mut noise,
        WINDOW_LENGTH,
        REFERENCE_SAMPLES + WINDOW_LENGTH,
        10.0,
        3.0,
        0.2,
    );
    for sample in &mut burst_samples[WINDOW_LENGTH - 40..] {
        *sample += if noise.uniform() < 0.5 { -6.0 } else { 6.0 };
    }
    (
        reference,
        SensorWindow::new("TIC-101", at(1), normal_samples).unwrap(),
        SensorWindow::new("TIC-101", at(2), burst_samples).unwrap(),
    )
}

/// Scale 1 keeps a normal window's forecast and time ratios near a half on
/// this signal (specs/0013 status log); the frequency mode's baseline error
/// is above the floor on it and is left disabled.
fn task(reference: &[f32]) -> PatternTask {
    PatternTask::new(PatternTaskConfig {
        floors: [(
            "TIC-101".to_string(),
            NoiseFloor::from_reference(reference, 1.0).unwrap(),
        )]
        .into(),
        bands: UrgencyBands::new(2.0, 5.0).unwrap(),
        modes: ScoringModes::new(true, true, false).unwrap(),
    })
}

struct Stand;

const STAND_GENERATION: anet_pipeline::GenerationFacts = anet_pipeline::GenerationFacts {
    seed: 7,
    cached_prefix_used: false,
    speculation_used: false,
    cache_precision: None,
};

impl Explainer for Stand {
    fn identity(&self) -> ExplainerIdentity {
        ExplainerIdentity {
            digest: Sha256Digest::of_bytes(b"stand-in explainer"),
            version: 1,
        }
    }

    fn generation(&self) -> anet_pipeline::GenerationFacts {
        STAND_GENERATION
    }

    fn explain(
        &self,
        _session: &Session,
        request: &ExplanationRequest,
    ) -> Result<anet_pipeline::WrittenExplanation, ExplainError> {
        Ok(anet_pipeline::WrittenExplanation {
            text: format!(
                "{} ({:.2})",
                request.summary, request.verdict.confidence
            ),
            cache_precision: None,
        })
    }
}

fn pipeline(task: PatternTask, threshold: f64) -> Pipeline<PatternTask> {
    let loaded = shared_site_and_model();
    Pipeline::new(
        task,
        Arc::clone(&loaded.model),
        Arc::new(Stand),
        Arc::clone(&loaded.site.records),
        threshold,
    )
    .unwrap()
}

fn decision_record(id: DecisionId) -> anet_records::DecisionRecord {
    let records = &shared_site_and_model().site.records;
    let head = records.log().head().unwrap();
    records
        .read(&shared_site_and_model().site.access.engineer, 1, head.seq)
        .unwrap()
        .into_iter()
        .find_map(|record| match record {
            ReadRecord::Decision { record, .. } if record.id == id => Some(*record),
            _ => None,
        })
        .expect("the decision was recorded")
}

fn window_tensor(window: &SensorWindow) -> Vec<NamedTensor> {
    vec![NamedTensor {
        name: INPUT_NAME.to_string(),
        shape: vec![1, WINDOW_LENGTH, 1],
        value: TensorValue::F32(window.samples().to_vec()),
    }]
}

fn error_value(outputs: &[NamedTensor], name: &str) -> f64 {
    let output = outputs
        .iter()
        .find(|output| output.name == name)
        .unwrap_or_else(|| panic!("no output named {name}"));
    let TensorValue::F32(values) = &output.value else {
        panic!("{name} is not f32");
    };
    f64::from(values[0])
}

/// SEN-1
#[test]
fn ports_are_the_exported_ones() {
    let model = &shared_site_and_model().model;
    assert_eq!(model.role().as_str(), TASK_NAME);
    assert_eq!(
        model.inputs(),
        &[TensorSpec {
            name: INPUT_NAME.to_string(),
            kind: ElementKind::F32,
            shape: vec![1, WINDOW_LENGTH, 1],
        }]
    );
    let expected_outputs: Vec<TensorSpec> = [
        FORECAST_ERROR_OUTPUT,
        TIME_ERROR_OUTPUT,
        FREQUENCY_ERROR_OUTPUT,
    ]
    .into_iter()
    .map(|name| TensorSpec {
        name: name.to_string(),
        kind: ElementKind::F32,
        shape: vec![1],
    })
    .collect();
    assert_eq!(model.outputs(), expected_outputs.as_slice());
    assert_eq!(CONTEXT_LENGTH + 1, WINDOW_LENGTH);
    assert_eq!(SCORED_LENGTH, 64);

    // The allowance (SEN-13) is held under the budget while the model lives,
    // and the measured growth stayed within it (SEN-15).
    assert_eq!(model.memory_allowance(), MODEL_ALLOWANCE);
    assert!(
        shared_site_and_model().site.budget.reserved_bytes() >= MODEL_ALLOWANCE,
        "{} bytes reserved, below the allowance",
        shared_site_and_model().site.budget.reserved_bytes()
    );
    assert!(
        model.memory_measured() > shared_site_and_model().site.floor()
            && model.memory_measured() <= MODEL_ALLOWANCE,
        "measured {} bytes against a floor of {} and an allowance of {MODEL_ALLOWANCE}",
        model.memory_measured(),
        shared_site_and_model().site.floor()
    );
    println!("memory measured: {} bytes", model.memory_measured());
}

/// SEN-7 on the real model, with the record read back.
#[test]
fn normal_and_abnormal_windows_are_decided_and_recorded() {
    let loaded = shared_site_and_model();
    let (reference, normal, burst) = reference_and_windows();
    let task = task(&reference);
    let confident = pipeline(task.clone(), 0.2);

    let calm = confident
        .decide(&shared_site_and_model().site.access.product, &normal, at(1))
        .unwrap();
    assert_eq!(calm.verdict.answer.label, "not-real", "{:?}", calm.verdict);
    assert_eq!(calm.verdict.answer.attributes["urgency"], "none");
    assert_eq!(calm.verdict.answer.assignee, None);
    assert!(
        calm.verdict.confidence > 0.2 && calm.verdict.confidence <= 1.0,
        "{:?}",
        calm.verdict
    );
    assert!(matches!(calm.route, Route::Advice), "{:?}", calm.route);
    let record = decision_record(calm.id);
    assert_eq!(record.decision.input.task, TASK_NAME);
    assert_eq!(
        record.decision.input.reference,
        "TIC-101@2026-11-04T10:01:00+00:00"
    );
    assert_eq!(
        record.decision.input.digest,
        input_digest(&window_tensor(&normal))
    );
    assert_eq!(record.decision.model_digest, loaded.model.digest());
    assert_eq!(record.decision.model_version, 1);
    assert_eq!(record.decision.answer, calm.verdict.answer);
    assert!(!record.decision.sent_to_person);

    let alarmed = confident
        .decide(&shared_site_and_model().site.access.product, &burst, at(2))
        .unwrap();
    assert_eq!(
        alarmed.verdict.answer.label, "real",
        "{:?}",
        alarmed.verdict
    );
    assert_eq!(alarmed.verdict.answer.attributes["urgency"], "high");
    assert!(alarmed.verdict.confidence > 0.8, "{:?}", alarmed.verdict);
    let score = task
        .score(
            "TIC-101",
            &loaded.model.infer(&window_tensor(&burst)).unwrap(),
        )
        .unwrap();
    assert!(score.combined_ratio >= 5.0, "{score:?}");
    assert_eq!(score.frequency_ratio, None);

    // Below the threshold the case goes to a person with the summary.
    let unsure = pipeline(task.clone(), 1.0)
        .decide(&shared_site_and_model().site.access.product, &normal, at(3))
        .unwrap();
    let Route::ToPerson(pending) = unsure.route else {
        panic!("a confidence below 1 must go to a person");
    };
    let explanation = pending
        .wait(&shared_site_and_model().site.access.operator)
        .unwrap();
    assert!(
        explanation.starts_with("Sensor TIC-101, 513 samples ending at 2026-11-04T10:01:00+00:00:"),
        "{explanation}"
    );
}

/// SEN-4: a window with an offset of 30 and a scale of 12 overflowed at
/// f16; at the pinned f32 precision every error is finite and the time
/// error is below the window's variance.
#[test]
fn large_windows_stay_finite_at_f32() {
    let mut noise = Noise(7);
    let samples = signal(&mut noise, WINDOW_LENGTH, 0, 30.0, 12.0, 1.0);
    let window = SensorWindow::new("PT-9", at(4), samples).unwrap();
    let outputs = shared_site_and_model()
        .model
        .infer(&window_tensor(&window))
        .unwrap();
    let count = window.samples().len() as f64;
    let mean = window.samples().iter().map(|v| f64::from(*v)).sum::<f64>() / count;
    let variance = window
        .samples()
        .iter()
        .map(|v| (f64::from(*v) - mean) * (f64::from(*v) - mean))
        .sum::<f64>()
        / count;
    for name in [
        FORECAST_ERROR_OUTPUT,
        TIME_ERROR_OUTPUT,
        FREQUENCY_ERROR_OUTPUT,
    ] {
        let value = error_value(&outputs, name);
        assert!(value.is_finite(), "{name} is {value}");
    }
    let time_error = error_value(&outputs, TIME_ERROR_OUTPUT);
    assert!(
        time_error < variance,
        "time error {time_error} against a variance of {variance}"
    );
}

/// SEN-9
#[test]
fn the_same_window_gives_the_same_outputs_within_a_second() {
    let model = &shared_site_and_model().model;
    let (_, normal, _) = reference_and_windows();
    let tensors = window_tensor(&normal);
    let mut timings = Vec::new();
    let mut outputs = Vec::new();
    for _ in 0..2 {
        let started = Instant::now();
        outputs.push(model.infer(&tensors).unwrap());
        timings.push(started.elapsed());
    }
    assert_eq!(outputs[0], outputs[1]);
    println!("inference timings: {timings:?}");
    for elapsed in timings {
        assert!(
            elapsed < Duration::from_secs(1),
            "one inference took {elapsed:?}"
        );
    }
}

/// SEN-12: the task reads nothing; its public surface is data in, verdict
/// out. The check is in the window's and the task's types: a window is
/// built from samples the application already holds.
#[test]
fn windows_are_built_from_samples_only() {
    let samples: Vec<f32> = (0..WINDOW_LENGTH).map(|index| index as f32).collect();
    let window = SensorWindow::new("FT-1", at(5), samples.clone()).unwrap();
    assert_eq!(window.samples(), samples.as_slice());
    let (reference, _, _) = reference_and_windows();
    assert_eq!(task(&reference).name(), TASK_NAME);
}

/// SEN-15 on the exported model, in a child process so no other test's
/// allocations move the measurement: an allowance at the floor is refused
/// naming the measured growth, and nothing stays reserved. The child is
/// `helper_loads_at_the_floor_allowance`.
#[test]
fn an_allowance_at_the_floor_is_refused() {
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "helper_loads_at_the_floor_allowance",
            "--nocapture",
        ])
        .env("ANET_TEST_MEASURE_SENSOR_ALLOWANCE", "1")
        .output()
        .expect("Failed to run the helper child");
    let output = String::from_utf8_lossy(&child.stdout).into_owned();
    assert!(
        child.status.success(),
        "the helper child failed: {output}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
    assert!(
        output.contains("floor_refused=yes"),
        "the child did not report the refusal: {output}"
    );
}

/// Not a test of its own; see `an_allowance_at_the_floor_is_refused`.
#[test]
fn helper_loads_at_the_floor_allowance() {
    if std::env::var("ANET_TEST_MEASURE_SENSOR_ALLOWANCE").is_err() {
        return;
    }
    let site = site();
    let floor = site.floor();
    let reserved_before = site.budget.reserved_bytes();
    let result = site.load_model_with_allowance(floor);
    match &result {
        Err(anet_decide::errors::LoadDecisionModelError::Worker(
            anet_decide::errors::WorkerSetupError::MemoryAboveAllowance {
                measured,
                allowance,
            },
        )) if *allowance == floor && measured > allowance => {
            println!("floor_refused=yes measured={measured} allowance={allowance}");
        }
        other => panic!("the floor allowance was not refused for the measured growth: {other:?}"),
    }
    assert_eq!(site.budget.reserved_bytes(), reserved_before);
    let model = site.load_model();
    println!("loaded measured={}", model.memory_measured());
}

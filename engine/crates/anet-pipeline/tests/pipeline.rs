//! Tests for specs/0011 and the pipeline side of specs/0012 on the test
//! model of specs/0005. They need
//! `ANET_TEST_OPENVINO_DIR`, like the decision runtime's tests.

use anet_decide::{
    DecisionModel, DecisionRuntime, NamedTensor, Platform, TensorValue, write_runtime_bundle,
};
use anet_host::EngineBudget;
use anet_pipeline::{
    Decision, ExplainError, Explainer, ExplainerIdentity, ExplanationRequest, Pipeline,
    PipelineError, Route, Task, TaskError, TaskInput, Verdict, input_digest,
};
use anet_records::{
    Answer, DecisionId, DecisionRecords, ExplanationOutcome, ExplanationRecord, OperatorAction,
    ReadRecord, SiteKey,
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
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

const OPENVINO_DIR_VARIABLE: &str = "ANET_TEST_OPENVINO_DIR";
const QUALITY_ROLE: &str = "quality-check";

fn openvino_dir() -> PathBuf {
    PathBuf::from(std::env::var_os(OPENVINO_DIR_VARIABLE).unwrap_or_else(|| {
        panic!("Set {OPENVINO_DIR_VARIABLE} to the root of an unpacked OpenVINO 2026.4.1 archive")
    }))
}

/// The specs/0005 test model: `scores = (left + right) * weights`, weights
/// 1, 2, 3, 4.
const TEST_MODEL_XML: &str = r#"<?xml version="1.0"?>
<net name="anet_test_decision" version="11">
	<layers>
		<layer id="0" name="left" type="Parameter" version="opset1">
			<data shape="1,4" element_type="f32"/>
			<output><port id="0" precision="FP32" names="left"><dim>1</dim><dim>4</dim></port></output>
		</layer>
		<layer id="1" name="right" type="Parameter" version="opset1">
			<data shape="1,4" element_type="f32"/>
			<output><port id="0" precision="FP32" names="right"><dim>1</dim><dim>4</dim></port></output>
		</layer>
		<layer id="2" name="sum" type="Add" version="opset1">
			<data auto_broadcast="numpy"/>
			<input><port id="0"><dim>1</dim><dim>4</dim></port><port id="1"><dim>1</dim><dim>4</dim></port></input>
			<output><port id="2" precision="FP32"><dim>1</dim><dim>4</dim></port></output>
		</layer>
		<layer id="3" name="weights" type="Const" version="opset1">
			<data element_type="f32" shape="1,4" offset="0" size="16"/>
			<output><port id="0" precision="FP32"><dim>1</dim><dim>4</dim></port></output>
		</layer>
		<layer id="4" name="scores" type="Multiply" version="opset1">
			<data auto_broadcast="numpy"/>
			<input><port id="0"><dim>1</dim><dim>4</dim></port><port id="1"><dim>1</dim><dim>4</dim></port></input>
			<output><port id="2" precision="FP32" names="scores"><dim>1</dim><dim>4</dim></port></output>
		</layer>
		<layer id="5" name="scores/sink_port_0" type="Result" version="opset1">
			<input><port id="0"><dim>1</dim><dim>4</dim></port></input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="2" to-port="0"/>
		<edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>
		<edge from-layer="2" from-port="2" to-layer="4" to-port="0"/>
		<edge from-layer="3" from-port="0" to-layer="4" to-port="1"/>
		<edge from-layer="4" from-port="2" to-layer="5" to-port="0"/>
	</edges>
</net>
"#;

fn weights_bytes() -> Vec<u8> {
    [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A store, a security log, the signed runtime and model bundles, the
/// loaded runtime and model, and a records stream: everything the loop needs.
struct Loop {
    model: Arc<DecisionModel>,
    other_model: Arc<DecisionModel>,
    records: Arc<DecisionRecords>,
    access: AccessFixture,
}

static LOOP: LazyLock<Loop> = LazyLock::new(|| {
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
        &openvino_dir(),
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

    let load_model = |name: &str, role: &str| {
        let source = workspace.join(name);
        std::fs::create_dir(&source).unwrap();
        std::fs::write(source.join("model.xml"), TEST_MODEL_XML).unwrap();
        std::fs::write(source.join("model.bin"), weights_bytes()).unwrap();
        sign_bundle_directory(
            &source,
            &BundleSpec {
                role: ModelRole::new(role).unwrap(),
                kind: BundleKind::Base,
                version: 1,
                base_bundle: None,
                entry: "model.xml".to_string(),
            },
            &signer,
        )
        .unwrap();
        let digest = store.import(&access.engineer, &source).unwrap();
        Arc::new(
            DecisionModel::load(
                &access.product,
                &runtime,
                store.verified_bundle(digest).unwrap(),
                NonZeroU32::MIN,
                64 << 20,
                &[],
                anet_decide::Device::Cpu,
                &budget,
            )
            .unwrap(),
        )
    };
    let model = load_model("quality-model", QUALITY_ROLE);
    let other_model = load_model("other-model", "vision-defects");
    let (records, _initial_key) = DecisionRecords::create(
        &records_directory,
        SiteKey::from_bytes([5u8; 32]),
        30,
        Arc::clone(&access.control),
    )
    .unwrap();
    Loop {
        model,
        other_model,
        records: Arc::new(records),
        access,
    }
});

/// The shared loop. Reads the setting first, so a run without it names the
/// setting in every test instead of reporting the poisoned `LOOP` the first
/// test left behind (specs/0017 REV-5).
fn shared_loop() -> &'static Loop {
    openvino_dir();
    &LOOP
}

/// A case for the stand-in task: the two input rows.
struct Case {
    name: String,
    left: [f32; 4],
    right: [f32; 4],
}

/// The stand-in task on the test model: the answer is "real" when the first
/// score is positive, and the confidence is the last score divided by 200,
/// so the inputs choose the confidence.
struct ScoredSum {
    /// Test switches: report a confidence of 2, or ask for an output the
    /// model does not have.
    bad_confidence: bool,
    missing_output: bool,
}

impl ScoredSum {
    fn new() -> Self {
        Self {
            bad_confidence: false,
            missing_output: false,
        }
    }
}

impl Task for ScoredSum {
    type Case = Case;

    fn name(&self) -> &str {
        QUALITY_ROLE
    }

    fn build_input(&self, case: &Case) -> Result<TaskInput, TaskError> {
        Ok(TaskInput {
            reference: format!("line-3/{}", case.name),
            tensors: vec![
                NamedTensor {
                    name: "left".to_string(),
                    shape: vec![1, 4],
                    value: TensorValue::F32(case.left.to_vec()),
                },
                NamedTensor {
                    name: "right".to_string(),
                    shape: vec![1, 4],
                    value: TensorValue::F32(case.right.to_vec()),
                },
            ],
        })
    }

    fn interpret(&self, _case: &Case, outputs: &[NamedTensor]) -> Result<Verdict, TaskError> {
        let wanted = if self.missing_output {
            "missing"
        } else {
            "scores"
        };
        let scores = outputs
            .iter()
            .find(|output| output.name == wanted)
            .ok_or_else(|| TaskError::Outputs(format!("no output named {wanted}")))?;
        let TensorValue::F32(values) = &scores.value else {
            return Err(TaskError::Outputs("scores are not f32".to_string()));
        };
        let confidence = if self.bad_confidence {
            2.0
        } else {
            (values[3] / 200.0).clamp(0.0, 1.0)
        };
        Ok(Verdict {
            answer: Answer::labelled(if values[0] > 0.0 { "fault" } else { "no-fault" }),
            confidence: f64::from(confidence),
        })
    }

    fn summarise(&self, case: &Case) -> String {
        format!("case {} on line 3", case.name)
    }
}

/// The stand-in explainer: a fixed identity, a text built from the
/// request, and a gate the test opens one explanation at a time.
struct Stand {
    fail: bool,
    gate: Option<Mutex<Receiver<()>>>,
}

impl Stand {
    fn new(fail: bool) -> Self {
        Self { fail, gate: None }
    }

    /// Every explanation waits for one unit on the returned sender.
    fn gated() -> (Self, Sender<()>) {
        let (open, wait) = channel();
        (
            Self {
                fail: false,
                gate: Some(Mutex::new(wait)),
            },
            open,
        )
    }
}

const STAND_VERSION: u64 = 3;

fn stand_digest() -> Sha256Digest {
    Sha256Digest::of_bytes(b"stand-in explainer")
}

const STAND_GENERATION: anet_pipeline::GenerationFacts = anet_pipeline::GenerationFacts {
    seed: 7,
    cached_prefix_used: false,
    speculation_used: false,
    cache_precision: None,
};

impl Explainer for Stand {
    fn identity(&self) -> ExplainerIdentity {
        ExplainerIdentity {
            digest: stand_digest(),
            version: STAND_VERSION,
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
        if let Some(gate) = &self.gate {
            gate.lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(30))
                .expect("the test opens the gate");
        }
        if self.fail {
            return Err(ExplainError(
                "the explanation model is not loaded".to_string(),
            ));
        }
        let text = format!(
            "{}: {} with confidence {:.2} against {:.2}",
            request.summary,
            if request.verdict.answer.label == "fault" {
                "a real fault"
            } else {
                "no fault"
            },
            request.verdict.confidence,
            request.threshold
        );
        Ok(anet_pipeline::WrittenExplanation {
            text,
            cache_precision: Some(anet_trust::CachePrecision::EightBit),
        })
    }
}

fn pipeline(
    task: ScoredSum,
    explainer_fails: bool,
    threshold: f64,
) -> Result<Pipeline<ScoredSum>, PipelineError> {
    pipeline_with(task, Stand::new(explainer_fails), threshold)
}

fn pipeline_with(
    task: ScoredSum,
    explainer: Stand,
    threshold: f64,
) -> Result<Pipeline<ScoredSum>, PipelineError> {
    let the_loop = shared_loop();
    Pipeline::new(
        task,
        Arc::clone(&the_loop.model),
        Arc::new(explainer),
        Arc::clone(&the_loop.records),
        threshold,
    )
}

fn pending(decision: Decision) -> anet_pipeline::PendingExplanation {
    match decision.route {
        Route::ToPerson(pending) => pending,
        Route::Advice => panic!("decision {} was advice", decision.id),
    }
}

fn at(minute: u32) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 11, 3, 14, minute, 0).unwrap()
}

/// `right[3]` sets the last score to `right[3] * 4`, so a confidence of
/// `c` needs `right[3] = c * 50`.
fn case(name: &str, confidence: f32) -> Case {
    Case {
        name: name.to_string(),
        left: [1.0, 0.0, 0.0, 0.0],
        right: [0.0, 0.0, 0.0, confidence * 50.0],
    }
}

fn all_records(records: &DecisionRecords) -> Vec<ReadRecord> {
    let head = records.log().head().unwrap();
    records
        .read(&shared_loop().access.engineer, 1, head.seq)
        .unwrap()
}

fn decision_record(id: DecisionId) -> anet_records::DecisionRecord {
    all_records(&shared_loop().records)
        .into_iter()
        .find_map(|record| match record {
            ReadRecord::Decision { record, .. } if record.id == id => Some(*record),
            _ => None,
        })
        .expect("the decision was recorded")
}

fn explanation_record(records: &DecisionRecords, id: DecisionId) -> Option<ExplanationRecord> {
    all_records(records)
        .into_iter()
        .find_map(|record| match record {
            ReadRecord::Explanation { record, .. } if record.decision == id => Some(record),
            _ => None,
        })
}

/// PIP-1
#[test]
fn pairing_and_threshold_are_checked_when_the_pipeline_is_built() {
    let the_loop = shared_loop();
    let wrong_model = Pipeline::new(
        ScoredSum::new(),
        Arc::clone(&the_loop.other_model),
        Arc::new(Stand::new(false)),
        Arc::clone(&the_loop.records),
        0.5,
    );
    assert!(
        matches!(&wrong_model, Err(PipelineError::RoleMismatch { task, model }) if task == QUALITY_ROLE && model == "vision-defects"),
        "{wrong_model:?}"
    );
    for threshold in [1.5, -0.1, f64::NAN] {
        assert!(matches!(
            pipeline(ScoredSum::new(), false, threshold),
            Err(PipelineError::ThresholdOutOfRange(_))
        ));
    }
    pipeline(ScoredSum::new(), false, 0.0).unwrap();
    pipeline(ScoredSum::new(), false, 1.0).unwrap();
}

/// specs/0118, PCC-10: the request ID a bound program sent is kept in the
/// decision's record.
#[test]
fn a_callers_request_id_is_recorded_with_the_decision() {
    let pipeline = pipeline(ScoredSum::new(), false, 0.8).unwrap();
    let decision = pipeline
        .decide_for_request(
            &shared_loop().access.product,
            &case("widget-20", 0.9),
            at(20),
            Some("req-0020".to_string()),
        )
        .unwrap();
    let record = decision_record(decision.id);
    assert_eq!(
        record.decision.caller_request_id.as_deref(),
        Some("req-0020")
    );
}

/// PIP-2, EXP-1 and EXP-3: a confident case is advice and is recorded with
/// every field; an unsure case goes to a person and its explanation is
/// recorded with its writer.
#[test]
fn decisions_are_routed_and_recorded() {
    let the_loop = shared_loop();
    let pipeline = pipeline(ScoredSum::new(), false, 0.8).unwrap();

    let confident = pipeline
        .decide(&shared_loop().access.product, &case("widget-1", 0.9), at(1))
        .unwrap();
    assert!(matches!(confident.route, Route::Advice));
    assert_eq!(confident.verdict.answer.label, "fault");
    assert!((confident.verdict.confidence - 0.9).abs() < 1e-6);
    let record = decision_record(confident.id);
    assert_eq!(record.decision.input.task, QUALITY_ROLE);
    assert_eq!(record.decision.input.reference, "line-3/widget-1");
    let input = pipeline.task().build_input(&case("widget-1", 0.9)).unwrap();
    assert_eq!(record.decision.input.digest, input_digest(&input.tensors));
    assert_eq!(record.decision.model_digest, the_loop.model.digest());
    assert_eq!(record.decision.model_version, 1);
    assert_eq!(
        record.decision.runtime_digest,
        the_loop.model.runtime_digest()
    );
    assert_eq!(record.decision.answer, confident.verdict.answer);
    assert_eq!(record.decision.threshold, Some(0.8));
    assert!(!record.decision.sent_to_person);
    assert_eq!(record.decision.caller_request_id, None);
    assert_eq!(record.decision.time, at(1));
    assert_eq!(explanation_record(&the_loop.records, confident.id), None);

    let unsure = pipeline
        .decide(&shared_loop().access.product, &case("widget-2", 0.3), at(2))
        .unwrap();
    let id = unsure.id;
    assert!(decision_record(id).decision.sent_to_person);
    let explanation = pending(unsure)
        .wait(&shared_loop().access.operator)
        .unwrap();
    assert_eq!(
        explanation,
        "case widget-2 on line 3: a real fault with confidence 0.30 against 0.80"
    );
    assert_eq!(
        explanation_record(&the_loop.records, id),
        Some(ExplanationRecord {
            decision: id,
            time: at(2),
            explainer_digest: stand_digest(),
            explainer_version: STAND_VERSION,
            generation: Some(anet_pipeline::GenerationFacts {
                cache_precision: Some(anet_trust::CachePrecision::EightBit),
                ..STAND_GENERATION
            }),
            outcome: ExplanationOutcome::Written {
                text_digest: Sha256Digest::of_bytes(explanation.as_bytes()),
            },
        })
    );

    // Exactly at the threshold counts as confident.
    let boundary = pipeline
        .decide(&shared_loop().access.product, &case("widget-3", 0.8), at(3))
        .unwrap();
    assert!(matches!(boundary.route, Route::Advice));
}

/// PIP-2: a task that misreads the model is refused without a record.
#[test]
fn bad_tasks_are_refused_before_recording() {
    let the_loop = shared_loop();
    let before = the_loop.records.log().head().unwrap().seq;
    let bad_confidence = pipeline(
        ScoredSum {
            bad_confidence: true,
            missing_output: false,
        },
        false,
        0.5,
    )
    .unwrap();
    let result =
        bad_confidence.decide(&shared_loop().access.product, &case("widget-4", 0.5), at(4));
    assert!(
        matches!(result, Err(PipelineError::ConfidenceOutOfRange(c)) if c == 2.0),
        "{result:?}"
    );
    let missing = pipeline(
        ScoredSum {
            bad_confidence: false,
            missing_output: true,
        },
        false,
        0.5,
    )
    .unwrap();
    let result = missing.decide(&shared_loop().access.product, &case("widget-5", 0.5), at(5));
    assert!(
        matches!(result, Err(PipelineError::Task(TaskError::Outputs(_)))),
        "{result:?}"
    );
    // Other tests decide on the shared records meanwhile, so what is
    // checked is that neither refused case left a record, not the head.
    let head = the_loop.records.log().head().unwrap().seq;
    if head > before {
        let recorded = the_loop
            .records
            .read(&shared_loop().access.engineer, before + 1, head)
            .unwrap();
        let refused_was_recorded = recorded.iter().any(|record| {
            matches!(
                record,
                ReadRecord::Decision { record, .. }
                    if record.decision.input.reference.ends_with("widget-4")
                        || record.decision.input.reference.ends_with("widget-5")
            )
        });
        assert!(!refused_was_recorded, "a refused decision was recorded");
    }
}

/// EXP-3: a failing explainer is recorded with its error and reported
/// through the handle with the decision id.
#[test]
fn a_failing_explainer_is_recorded_and_reported() {
    let the_loop = shared_loop();
    let pipeline = pipeline(ScoredSum::new(), true, 0.8).unwrap();
    let unsure = pipeline
        .decide(&shared_loop().access.product, &case("widget-6", 0.2), at(6))
        .unwrap();
    let id = unsure.id;
    let result = pending(unsure).wait(&shared_loop().access.operator);
    let Err(PipelineError::Explanation { decision, source }) = result else {
        panic!("{result:?}");
    };
    assert_eq!(decision, id);
    assert_eq!(source.0, "the explanation model is not loaded");
    assert!(decision_record(id).decision.sent_to_person);
    let record = explanation_record(&the_loop.records, id).expect("the failure was recorded");
    assert_eq!(
        record.outcome,
        ExplanationOutcome::Failed {
            error: "the explanation model is not loaded".to_string()
        }
    );
    assert_eq!(record.explainer_digest, stand_digest());
    let confident = pipeline
        .decide(
            &shared_loop().access.product,
            &case("widget-7", 0.95),
            at(7),
        )
        .unwrap();
    assert!(
        matches!(confident.route, Route::Advice),
        "a confident case needs no explainer"
    );
}

/// EXP-1: `decide` returns with the decision recorded while the explainer
/// is still busy, and other decisions go on meanwhile.
#[test]
fn the_decision_returns_before_the_explanation() {
    let the_loop = shared_loop();
    let (stand, open) = Stand::gated();
    let pipeline = Arc::new(pipeline_with(ScoredSum::new(), stand, 0.8).unwrap());

    let unsure = pipeline
        .decide(&shared_loop().access.product, &case("gate-1", 0.3), at(11))
        .unwrap();
    let id = unsure.id;
    assert!(decision_record(id).decision.sent_to_person);
    assert_eq!(explanation_record(&the_loop.records, id), None);

    let (done, finished) = channel();
    let other = Arc::clone(&pipeline);
    std::thread::spawn(move || {
        let decision = other
            .decide(&shared_loop().access.product, &case("gate-2", 0.95), at(12))
            .unwrap();
        done.send(decision.id).unwrap();
    });
    let other_id = finished
        .recv_timeout(Duration::from_secs(10))
        .expect("a confident decision completed while the explainer was blocked");
    assert!(!decision_record(other_id).decision.sent_to_person);
    assert_eq!(explanation_record(&the_loop.records, id), None);

    open.send(()).unwrap();
    let text = pending(unsure)
        .wait(&shared_loop().access.operator)
        .unwrap();
    assert!(text.starts_with("case gate-1 on line 3"));
    assert!(explanation_record(&the_loop.records, id).is_some());
}

/// EXP-2: explanations are written in the order the decisions were
/// recorded, whichever thread decided them.
#[test]
fn explanations_follow_decision_order() {
    let the_loop = shared_loop();
    let (stand, open) = Stand::gated();
    let pipeline = Arc::new(pipeline_with(ScoredSum::new(), stand, 0.8).unwrap());
    let before = the_loop.records.log().head().unwrap().seq;
    let handles: Vec<_> = (0..4)
        .map(|index| {
            let pipeline = Arc::clone(&pipeline);
            std::thread::spawn(move || {
                pipeline
                    .decide(
                        &shared_loop().access.product,
                        &case(&format!("order-{index}"), 0.3),
                        at(13),
                    )
                    .unwrap()
            })
        })
        .collect();
    let decisions: Vec<Decision> = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect();
    for _ in &decisions {
        open.send(()).unwrap();
    }
    let ids: Vec<DecisionId> = decisions.iter().map(|decision| decision.id).collect();
    for decision in decisions {
        pending(decision)
            .wait(&shared_loop().access.operator)
            .unwrap();
    }
    let head = the_loop.records.log().head().unwrap();
    let mut decided = Vec::new();
    let mut explained = Vec::new();
    for record in the_loop
        .records
        .read(&shared_loop().access.engineer, before + 1, head.seq)
        .unwrap()
    {
        match record {
            ReadRecord::Decision { record, .. } if ids.contains(&record.id) => {
                decided.push(record.id);
            }
            ReadRecord::Explanation { record, .. } if ids.contains(&record.decision) => {
                explained.push(record.decision);
            }
            _ => {}
        }
    }
    assert_eq!(decided.len(), 4);
    assert_eq!(explained, decided);
}

/// EXP-2: dropping the pipeline finishes and records what was queued.
#[test]
fn a_dropped_pipeline_finishes_its_queue() {
    let the_loop = shared_loop();
    let (stand, open) = Stand::gated();
    let pipeline = pipeline_with(ScoredSum::new(), stand, 0.8).unwrap();
    let unsure = pipeline
        .decide(&shared_loop().access.product, &case("queued", 0.3), at(14))
        .unwrap();
    let id = unsure.id;
    let explanation = pending(unsure);
    assert_eq!(explanation_record(&the_loop.records, id), None);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        open.send(()).unwrap();
    });
    drop(pipeline);
    assert!(explanation_record(&the_loop.records, id).is_some());
    explanation.wait(&shared_loop().access.operator).unwrap();
}

/// An explainer whose thread dies on its first explanation.
struct Panicking;

impl Explainer for Panicking {
    fn identity(&self) -> ExplainerIdentity {
        ExplainerIdentity {
            digest: stand_digest(),
            version: STAND_VERSION,
        }
    }

    fn generation(&self) -> anet_pipeline::GenerationFacts {
        STAND_GENERATION
    }

    fn explain(
        &self,
        _session: &Session,
        _request: &ExplanationRequest,
    ) -> Result<anet_pipeline::WrittenExplanation, ExplainError> {
        panic!("the explanation thread ends in this test");
    }
}

fn decision_recorded_for(reference: &str) -> bool {
    all_records(&shared_loop().records)
        .into_iter()
        .any(|record| match record {
            ReadRecord::Decision { record, .. } => record.decision.input.reference == reference,
            _ => false,
        })
}

/// specs/0144, LCF-28: once the explanation thread is gone, an unsure case
/// is refused before its decision is recorded as sent to a person.
#[test]
fn no_decision_is_sent_to_a_person_once_the_explanation_thread_is_gone() {
    let the_loop = shared_loop();
    let pipeline = Pipeline::new(
        ScoredSum::new(),
        Arc::clone(&the_loop.model),
        Arc::new(Panicking),
        Arc::clone(&the_loop.records),
        0.8,
    )
    .unwrap();
    let first = pipeline
        .decide(
            &the_loop.access.product,
            &case("kills-explainer", 0.2),
            at(40),
        )
        .unwrap();
    let lost = pending(first).wait(&the_loop.access.operator);
    assert!(
        matches!(lost, Err(PipelineError::ExplanationLost { .. })),
        "{lost:?}"
    );
    // The reply sender is dropped while the thread unwinds; the thread ends
    // just after.
    std::thread::sleep(Duration::from_millis(500));
    let refused = pipeline.decide(
        &the_loop.access.product,
        &case("after-explainer-died", 0.2),
        at(41),
    );
    assert!(
        matches!(refused, Err(PipelineError::ExplanationWorkerGone)),
        "{refused:?}"
    );
    assert!(!decision_recorded_for("line-3/after-explainer-died"));
    let confident = pipeline
        .decide(
            &the_loop.access.product,
            &case("confident-after-explainer-died", 0.95),
            at(42),
        )
        .unwrap();
    assert!(matches!(confident.route, Route::Advice));
}

/// specs/0090 EQB-1: a pipeline with no room for an explanation is refused,
/// and the default room is 32.
#[test]
fn a_zero_explanation_limit_is_refused() {
    let the_loop = shared_loop();
    let error = Pipeline::with_explanation_limit(
        ScoredSum::new(),
        Arc::clone(&the_loop.model),
        Arc::new(Stand::new(false)),
        Arc::clone(&the_loop.records),
        0.8,
        0,
    )
    .expect_err("refused");
    assert!(
        matches!(error, PipelineError::ExplanationLimitZero),
        "{error}"
    );
    assert_eq!(anet_pipeline::DEFAULT_EXPLANATION_LIMIT, 32);
}

/// specs/0090 EQB-2 to EQB-4: with the explainer held and room for two,
/// every decision is still recorded and returned, the explanations beyond
/// the room are refused at once and recorded as failed with the queue
/// named, and the accepted ones are written in decision order once the
/// explainer goes on.
#[test]
fn explanations_beyond_the_limit_are_refused_and_recorded() {
    const LIMIT: usize = 2;
    const DECISIONS: usize = 6;
    let the_loop = shared_loop();
    let (stand, open) = Stand::gated();
    let pipeline = Pipeline::with_explanation_limit(
        ScoredSum::new(),
        Arc::clone(&the_loop.model),
        Arc::new(stand),
        Arc::clone(&the_loop.records),
        0.8,
        LIMIT,
    )
    .unwrap();
    let decisions: Vec<Decision> = (0..DECISIONS)
        .map(|index| {
            pipeline
                .decide(
                    &shared_loop().access.product,
                    &case(&format!("flood-{index}"), 0.3),
                    at(16),
                )
                .unwrap()
        })
        .collect();
    let mut accepted = Vec::new();
    let mut refused = Vec::new();
    for decision in decisions {
        let id = decision.id;
        assert!(decision_record(id).decision.sent_to_person);
        match explanation_record(&the_loop.records, id) {
            // Recorded before `decide` returned: a refusal.
            Some(record) => {
                let ExplanationOutcome::Failed { error } = &record.outcome else {
                    panic!("decision {id}: a refused explanation is recorded as failed");
                };
                assert!(
                    error.contains("2 explanations were already waiting"),
                    "{error}"
                );
                let answer = pending(decision)
                    .wait(&shared_loop().access.operator)
                    .expect_err("refused");
                assert!(
                    matches!(answer, PipelineError::ExplanationQueueFull { decision, limit: LIMIT } if decision == id),
                    "{answer}"
                );
                refused.push(id);
            }
            None => accepted.push((id, pending(decision))),
        }
    }
    // One explanation is being written and at most LIMIT wait.
    assert!(accepted.len() <= LIMIT + 1, "{} accepted", accepted.len());
    assert!(
        refused.len() >= DECISIONS - LIMIT - 1,
        "{} refused",
        refused.len()
    );
    for _ in &accepted {
        open.send(()).unwrap();
    }
    let accepted_ids: Vec<DecisionId> = accepted.iter().map(|(id, _)| *id).collect();
    for (_, handle) in accepted {
        handle.wait(&shared_loop().access.operator).unwrap();
    }
    let written: Vec<DecisionId> = all_records(&the_loop.records)
        .into_iter()
        .filter_map(|record| match record {
            ReadRecord::Explanation { record, .. }
                if accepted_ids.contains(&record.decision)
                    && matches!(record.outcome, ExplanationOutcome::Written { .. }) =>
            {
                Some(record.decision)
            }
            _ => None,
        })
        .collect();
    assert_eq!(written, accepted_ids);
}

/// EXP-3: a records stream that cannot append the explanation reports the
/// records error through the handle, not the text.
#[test]
fn an_unrecordable_explanation_is_an_error() {
    let the_loop = shared_loop();
    let workspace = anet_test_support::private_temp_dir();
    let directory = workspace.path().join("decision-log");
    private_directory(&directory);
    let (records, _) = DecisionRecords::create(
        &directory,
        SiteKey::from_bytes([6u8; 32]),
        30,
        Arc::clone(&the_loop.access.control),
    )
    .unwrap();
    let records = Arc::new(records);
    let (stand, open) = Stand::gated();
    let pipeline = Pipeline::new(
        ScoredSum::new(),
        Arc::clone(&the_loop.model),
        Arc::new(stand),
        Arc::clone(&records),
        0.8,
    )
    .unwrap();
    let unsure = pipeline
        .decide(&shared_loop().access.product, &case("blocked", 0.3), at(15))
        .unwrap();
    // A directory where the key state's temporary file goes stops the log
    // from evolving its key, so the next record fails (specs/0003).
    std::fs::create_dir(directory.join("key.state.tmp")).unwrap();
    open.send(()).unwrap();
    let result = pending(unsure).wait(&shared_loop().access.operator);
    assert!(
        matches!(result, Err(PipelineError::Records(_))),
        "{result:?}"
    );
}

/// PIP-5: an action is recorded against the decision with the pseudonym.
#[test]
fn actions_are_recorded_against_the_decision() {
    let the_loop = shared_loop();
    let pipeline = pipeline(ScoredSum::new(), false, 0.8).unwrap();
    let decision = pipeline
        .decide(&shared_loop().access.product, &case("widget-8", 0.9), at(8))
        .unwrap();
    pipeline
        .act(
            &shared_loop().access.operator,
            decision.id,
            OperatorAction::Dismiss,
            Some("false alarm".to_string()),
            at(9),
        )
        .unwrap();
    let head = the_loop.records.log().head().unwrap();
    let action = the_loop
        .records
        .read(&shared_loop().access.engineer, 1, head.seq)
        .unwrap()
        .into_iter()
        .find_map(|record| match record {
            ReadRecord::Action { record, .. } if record.decision == decision.id => Some(record),
            _ => None,
        })
        .expect("the action was recorded");
    assert_eq!(
        action.operator,
        the_loop.records.pseudonym("operator").unwrap()
    );
    assert_eq!(action.action, OperatorAction::Dismiss);
    assert_eq!(action.comment.as_deref(), Some("false alarm"));
    assert_eq!(action.time, at(9));
}

/// PIP-6: decisions from several threads all land, one at a time.
#[test]
fn decisions_from_several_threads_are_all_recorded() {
    let the_loop = shared_loop();
    let pipeline = Arc::new(pipeline(ScoredSum::new(), false, 0.5).unwrap());
    let before = the_loop.records.log().head().unwrap().seq;
    let handles: Vec<_> = (0..8)
        .map(|index| {
            let pipeline = Arc::clone(&pipeline);
            std::thread::spawn(move || {
                pipeline
                    .decide(
                        &shared_loop().access.product,
                        &case(&format!("thread-{index}"), 0.9),
                        at(10),
                    )
                    .unwrap()
            })
        })
        .collect();
    let decisions: Vec<Decision> = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect();
    let mut ids: Vec<_> = decisions.iter().map(|decision| decision.id).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 8);
    let head = the_loop.records.log().head().unwrap();
    let recorded = the_loop
        .records
        .read(&shared_loop().access.engineer, before + 1, head.seq)
        .unwrap()
        .into_iter()
        .filter(|record| matches!(record, ReadRecord::Decision { record, .. } if ids.contains(&record.id)))
        .count();
    assert_eq!(recorded, 8);
}

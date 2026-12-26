//! specs/0081 TRE-3, TRE-5, TRE-6 and TRE-7: tree-ensemble bundles load through the decision
//! runtime with no OpenVINO runtime, on the CPU only, answer what the reference library answered,
//! and are recorded in the security log like every other decision model. These tests need no
//! OpenVINO archive.

use super::{Site, big_budget, spec, test_thread_count};
use crate::errors::{LoadDecisionModelError, WorkerSetupError};
use crate::{
    DecisionModel, Device, ElementKind, EntryFormat, FEATURES_INPUT, InputShape, NamedTensor,
    SCORES_OUTPUT, TensorValue,
};
use anet_host::{EngineBudget, MemoryReservation, SpareMemory};
use anet_trust::{ModelRole, Sha256Digest};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const ALLOWANCE: u64 = 64 << 20;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../anet-trees/tests/data")
        .join(name)
}

fn import_trees(site: &Site, model: &str) -> Sha256Digest {
    let bytes = std::fs::read(fixture(&format!("{model}.trees"))).expect("the fixture exists");
    site.import(
        &spec(ModelRole::new("tabular-score").unwrap(), 1, "model.trees"),
        |source| std::fs::write(source.join("model.trees"), &bytes).unwrap(),
    )
}

fn load(
    site: &Site,
    digest: Sha256Digest,
    shapes: &[InputShape],
    device: Device,
) -> Result<DecisionModel, LoadDecisionModelError> {
    load_under(site, digest, shapes, device, &big_budget())
}

fn load_under(
    site: &Site,
    digest: Sha256Digest,
    shapes: &[InputShape],
    device: Device,
    budget: &Arc<EngineBudget>,
) -> Result<DecisionModel, LoadDecisionModelError> {
    DecisionModel::load_trees(
        &site.access.product,
        site.verified(digest),
        test_thread_count(),
        ALLOWANCE,
        shapes,
        device,
        budget,
    )
}

/// A language model's drafter, as the budget sees it.
struct Drafter(Mutex<Option<MemoryReservation>>);

impl SpareMemory for Drafter {
    fn spare_bytes(&self) -> u64 {
        let held = self.0.lock().unwrap();
        held.as_ref().map_or(0, MemoryReservation::bytes)
    }

    fn give_back(&self) -> bool {
        self.0.lock().unwrap().take();
        true
    }
}

/// DRM-24 (specs/0174): a drafter is freed before a decision model is
/// refused.
#[test]
fn a_decision_model_gets_the_room_a_drafter_holds() {
    let site = Site::new();
    let digest = import_trees(&site, "xgboost-classifier");
    let budget = EngineBudget::new(ALLOWANCE, test_thread_count()).unwrap();
    let held = budget.reserve(ALLOWANCE / 2, "The drafter").unwrap();
    let drafter: Arc<dyn SpareMemory> = Arc::new(Drafter(Mutex::new(Some(held))));
    budget.add_spare(&drafter);

    let _model = load_under(&site, digest, &[], Device::Cpu, &budget).expect("there is room");
    assert_eq!(drafter.spare_bytes(), 0);
    assert_eq!(budget.reserved_bytes(), ALLOWANCE);
}

#[test]
fn a_trees_entry_is_its_own_format() {
    assert_eq!(
        EntryFormat::from_entry_name("model.trees"),
        Some(EntryFormat::Trees)
    );
    assert_eq!(EntryFormat::Trees.as_str(), "trees");
    assert_eq!(EntryFormat::from_entry_name("model.tree"), None);
}

#[test]
fn a_tree_model_loads_without_a_runtime_and_answers_the_reference() {
    let site = Site::new();
    let digest = import_trees(&site, "lightgbm-regressor");
    let shapes = [InputShape {
        name: FEATURES_INPUT.to_string(),
        shape: vec![8, 6],
    }];
    let model = load(&site, digest, &shapes, Device::Cpu).expect("the tree model loads");
    assert_eq!(model.format(), EntryFormat::Trees);
    assert_eq!(model.precision(), "f64");
    assert_eq!(model.runtime_digest(), crate::trees_runtime_digest());
    assert_eq!(model.inputs()[0].shape, vec![8, 6]);
    assert_eq!(model.inputs()[0].kind, ElementKind::F64);
    assert_eq!(model.outputs()[0].name, SCORES_OUTPUT);
    assert_eq!(model.outputs()[0].shape, vec![8, 1, 1]);

    let reference: serde_json::Value = serde_json::from_slice(
        &std::fs::read(fixture("lightgbm-regressor.expected.json")).unwrap(),
    )
    .unwrap();
    let input: Vec<f64> = reference["input"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap_or(f64::NAN))
        .collect();
    let expected: Vec<f64> = reference["expected"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect();
    let answer = model
        .infer(&[NamedTensor {
            name: FEATURES_INPUT.to_string(),
            shape: vec![8, 6],
            value: TensorValue::F64(input),
        }])
        .expect("the model answers");
    let TensorValue::F64(scores) = &answer[0].value else {
        panic!("f64 scores expected, got {:?}", answer[0].value.kind());
    };
    for (score, wanted) in scores.iter().zip(&expected) {
        assert!((score - wanted).abs() <= 1e-12 * wanted.abs().max(1.0));
    }
}

#[test]
fn a_tree_model_on_another_device_is_refused() {
    let site = Site::new();
    let digest = import_trees(&site, "xgboost-classifier");
    for device in [Device::Gpu, Device::Npu] {
        let error = load(&site, digest, &[], device).expect_err("refused");
        assert!(
            matches!(error, LoadDecisionModelError::TreesNeedTheCpu { device: refused } if refused == device),
            "{error}"
        );
    }
}

#[test]
fn a_declared_shape_the_model_cannot_take_is_refused() {
    let site = Site::new();
    let digest = import_trees(&site, "xgboost-classifier");
    for (name, shape) in [
        ("features", vec![1, 5]),
        ("features", vec![0, 6]),
        ("features", vec![6]),
        ("input_ids", vec![1, 6]),
    ] {
        let shapes = [InputShape {
            name: name.to_string(),
            shape: shape.clone(),
        }];
        let error = load(&site, digest, &shapes, Device::Cpu).expect_err("refused");
        assert!(
            matches!(
                error,
                LoadDecisionModelError::Worker(WorkerSetupError::TreesShape { .. })
            ),
            "{name} {shape:?}: {error}"
        );
    }
}

#[test]
fn an_ir_bundle_without_a_runtime_is_refused_naming_it() {
    let site = Site::new();
    let digest = site.import(
        &spec(ModelRole::new("quality-check").unwrap(), 1, "model.xml"),
        super::write_decision_source,
    );
    let error = DecisionModel::load_trees(
        &site.access.product,
        site.verified(digest),
        test_thread_count(),
        ALLOWANCE,
        &[],
        Device::Cpu,
        &big_budget(),
    )
    .expect_err("refused");
    assert!(
        matches!(
            error,
            LoadDecisionModelError::RuntimeNeeded { format: "ir" }
        ),
        "{error}"
    );
}

#[test]
fn a_damaged_tree_model_is_refused_and_both_outcomes_are_recorded() {
    let site = Site::new();
    let good = import_trees(&site, "xgboost-classifier");
    let mut damaged_bytes =
        std::fs::read(fixture("xgboost-classifier.trees")).expect("the fixture exists");
    damaged_bytes.push(0);
    let damaged = site.import(
        &spec(ModelRole::new("tabular-score").unwrap(), 2, "model.trees"),
        |source| std::fs::write(source.join("model.trees"), &damaged_bytes).unwrap(),
    );
    let log = Arc::clone(site.verified(good).security_log());
    let model = load(&site, good, &[], Device::Cpu).expect("the good model loads");
    let error = load(&site, damaged, &[], Device::Cpu).expect_err("the damaged model is refused");
    assert!(
        error.to_string().contains("bytes follow the last tree"),
        "{error}"
    );

    let head = log.head().unwrap().seq;
    let mut exported = Vec::new();
    anet_trust::security_log::export_records(log.directory(), 1, head, &mut exported).unwrap();
    let records = String::from_utf8(exported).unwrap();
    let runtime_name = format!(
        "\"runtime_name\":\"anet-trees {}\"",
        anet_trees::LIBRARY_VERSION
    );
    assert!(
        records.lines().any(|line| line.contains("model_loaded")
            && line.contains("\"format\":\"trees\"")
            && line.contains("\"device\":\"cpu\"")
            && line.contains("\"precision\":\"f32\"")
            && line.contains(&runtime_name)
            && line.contains(&model.runtime_digest().to_string())),
        "no model_loaded record for the tree model: {records}"
    );
    assert!(
        records
            .lines()
            .any(|line| line.contains("model_load_refused") && line.contains(&damaged.to_string())),
        "no refusal record for the damaged model: {records}"
    );
}

#[test]
fn an_allowance_below_twice_the_file_is_refused_before_reading_it() {
    let site = Site::new();
    let digest = import_trees(&site, "lightgbm-random-forest");
    let error = DecisionModel::load_trees(
        &site.access.product,
        site.verified(digest),
        test_thread_count(),
        1024,
        &[],
        Device::Cpu,
        &big_budget(),
    )
    .expect_err("refused");
    assert!(
        matches!(
            error,
            LoadDecisionModelError::AllowanceBelowFloor {
                allowance: 1024,
                ..
            }
        ),
        "{error}"
    );
}

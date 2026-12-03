//! specs/0088 NPC-6: a model compiled for an NPU card loads only on the device `npu-card`, through
//! the process `anet-serve` starts for it, keeps the tensor contract and is recorded with that
//! process as its runtime. The process here is a test double; `anet-serve`'s tests start the real
//! card worker.

use super::{Site, big_budget, spec, test_thread_count};
use crate::elsewhere::{ElsewhereError, ModelElsewhere, StartElsewhere, StartedElsewhere};
use crate::errors::{InferError, LoadDecisionModelError};
use crate::{
    DecisionModel, Device, ElementKind, EntryFormat, NamedTensor, TensorSpec, TensorValue,
};
use anet_trust::{ModelRole, Sha256Digest, VerifiedBundle};
use std::sync::Mutex;

const ALLOWANCE: u64 = 64 << 20;

fn import_compiled(site: &Site) -> Sha256Digest {
    site.import(
        &spec(ModelRole::new("image-class").unwrap(), 3, "model.hef"),
        |source| std::fs::write(source.join("model.hef"), b"compiled for the card").unwrap(),
    )
}

fn import_trees(site: &Site) -> Sha256Digest {
    let bytes = std::fs::read(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../anet-trees/tests/data/xgboost-classifier.trees"),
    )
    .expect("the fixture exists");
    site.import(
        &spec(ModelRole::new("tabular-score").unwrap(), 1, "model.trees"),
        |source| std::fs::write(source.join("model.trees"), &bytes).unwrap(),
    )
}

fn port(name: &str, elements: usize) -> TensorSpec {
    TensorSpec {
        name: name.to_string(),
        kind: ElementKind::F32,
        shape: vec![elements],
    }
}

/// Doubles its one input.
struct Doubling;

impl ModelElsewhere for Doubling {
    fn infer(&mut self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError> {
        let TensorValue::F32(values) = &inputs[0].value else {
            panic!("the contract was checked before the model was asked");
        };
        Ok(vec![NamedTensor {
            name: "scores".to_string(),
            shape: vec![values.len()],
            value: TensorValue::F32(values.iter().map(|value| value * 2.0).collect()),
        }])
    }
}

/// Starts `Doubling`, or refuses as the card worker refuses when no card is present, and keeps
/// what it was handed.
struct TestStarter {
    refuse: bool,
    handed: Mutex<Vec<(String, u64)>>,
}

impl StartElsewhere for TestStarter {
    fn start(
        &self,
        bundle: VerifiedBundle,
        entry: &str,
        memory_bytes: u64,
    ) -> Result<StartedElsewhere, ElsewhereError> {
        assert_eq!(bundle.entry_name(), entry);
        self.handed
            .lock()
            .unwrap()
            .push((entry.to_string(), memory_bytes));
        if self.refuse {
            return Err(ElsewhereError::Refused {
                code: "no-card".to_string(),
                message: "no card is present".to_string(),
            });
        }
        Ok(StartedElsewhere {
            model: Box::new(Doubling),
            inputs: vec![port("pixels", 3)],
            outputs: vec![port("scores", 3)],
            precision: "UINT8".to_string(),
            target: "CARD8".to_string(),
            runtime_name: "anet-npu-card".to_string(),
            runtime_digest: Sha256Digest::of_bytes(b"the worker executable"),
        })
    }
}

fn starter(refuse: bool) -> TestStarter {
    TestStarter {
        refuse,
        handed: Mutex::new(Vec::new()),
    }
}

#[test]
fn a_hef_entry_is_its_own_format() {
    assert_eq!(
        EntryFormat::from_entry_name("model.hef"),
        Some(EntryFormat::Hef)
    );
    assert_eq!(EntryFormat::Hef.as_str(), "hef");
    // specs/0133 BDG-9: the microcontroller tier's entries run on a board, never in OpenVINO.
    for (entry, format, name) in [
        ("model.tflite", EntryFormat::MicroRuntime, "micro-runtime"),
        ("model.micro-trees", EntryFormat::MicroTrees, "micro-trees"),
    ] {
        assert_eq!(EntryFormat::from_entry_name(entry), Some(format));
        assert_eq!(format.as_str(), name);
        assert!(format.runs_on_a_board() && format.runs_elsewhere());
    }
    assert!(!EntryFormat::Hef.runs_on_a_board() && EntryFormat::Hef.runs_elsewhere());
    assert!(!EntryFormat::Trees.runs_elsewhere());
    assert_eq!(Device::Board.as_str(), "board");
    assert_eq!(Device::Board.as_openvino(), None);
    assert_eq!(Device::NpuCard.as_str(), "npu-card");
    assert_eq!(Device::NpuCard.as_openvino(), None);
}

#[test]
fn a_compiled_model_loads_on_the_card_and_answers_through_its_process() {
    let site = Site::new();
    let digest = import_compiled(&site);
    let starter = starter(false);
    let model = DecisionModel::load_elsewhere(
        &site.access.product,
        &starter,
        site.verified(digest),
        ALLOWANCE,
        Device::NpuCard,
        &big_budget(),
    )
    .expect("the compiled model loads");
    assert_eq!(
        *starter.handed.lock().unwrap(),
        vec![("model.hef".to_string(), ALLOWANCE)]
    );
    assert_eq!(model.format(), EntryFormat::Hef);
    assert_eq!(model.device(), Device::NpuCard);
    assert_eq!(model.precision(), "UINT8");
    assert_eq!(model.target(), Some("CARD8"));
    assert_eq!(
        model.runtime_digest(),
        Sha256Digest::of_bytes(b"the worker executable")
    );
    let answer = model
        .infer(&[NamedTensor {
            name: "pixels".to_string(),
            shape: vec![3],
            value: TensorValue::F32(vec![1.0, 2.0, 3.0]),
        }])
        .expect("the model answers");
    assert_eq!(answer[0].value, TensorValue::F32(vec![2.0, 4.0, 6.0]));
    let error = model
        .infer(&[NamedTensor {
            name: "pixels".to_string(),
            shape: vec![4],
            value: TensorValue::F32(vec![1.0; 4]),
        }])
        .expect_err("the contract is checked before the process is asked");
    assert!(matches!(error, InferError::ShapeMismatch { .. }), "{error}");
}

#[test]
fn a_refusal_of_the_process_is_named() {
    let site = Site::new();
    let digest = import_compiled(&site);
    let error = DecisionModel::load_elsewhere(
        &site.access.product,
        &starter(true),
        site.verified(digest),
        ALLOWANCE,
        Device::NpuCard,
        &big_budget(),
    )
    .expect_err("refused");
    assert!(
        matches!(&error, LoadDecisionModelError::RefusedElsewhere { code, .. } if code == "no-card"),
        "{error}"
    );
}

#[test]
fn a_compiled_model_on_another_device_is_refused() {
    let site = Site::new();
    let digest = import_compiled(&site);
    for device in [Device::Cpu, Device::Gpu, Device::Npu] {
        let starter = starter(false);
        let error = DecisionModel::load_elsewhere(
            &site.access.product,
            &starter,
            site.verified(digest),
            ALLOWANCE,
            device,
            &big_budget(),
        )
        .expect_err("refused");
        assert!(
            matches!(error, LoadDecisionModelError::CompiledModelNeedsTheCard { device: refused } if refused == device),
            "{error}"
        );
        assert!(starter.handed.lock().unwrap().is_empty());
        let error = DecisionModel::load_trees(
            &site.access.product,
            site.verified(digest),
            test_thread_count(),
            ALLOWANCE,
            &[],
            device,
            &big_budget(),
        )
        .expect_err("refused");
        assert!(
            matches!(error, LoadDecisionModelError::CompiledModelNeedsTheCard { device: refused } if refused == device),
            "{error}"
        );
    }
}

#[test]
fn the_card_takes_only_compiled_models() {
    let site = Site::new();
    let digest = import_trees(&site);
    let starter = starter(false);
    let error = DecisionModel::load_elsewhere(
        &site.access.product,
        &starter,
        site.verified(digest),
        ALLOWANCE,
        Device::NpuCard,
        &big_budget(),
    )
    .expect_err("refused");
    assert!(
        matches!(
            error,
            LoadDecisionModelError::CardTakesCompiledModels { format: "trees" }
        ),
        "{error}"
    );
    assert!(starter.handed.lock().unwrap().is_empty());
    let error = DecisionModel::load_trees(
        &site.access.product,
        site.verified(digest),
        test_thread_count(),
        ALLOWANCE,
        &[],
        Device::NpuCard,
        &big_budget(),
    )
    .expect_err("refused");
    assert!(
        matches!(
            error,
            LoadDecisionModelError::CardTakesCompiledModels { format: "trees" }
        ),
        "{error}"
    );
}

#[test]
fn an_allowance_below_two_files_is_refused_before_the_process_starts() {
    let site = Site::new();
    let digest = import_compiled(&site);
    let starter = starter(false);
    let error = DecisionModel::load_elsewhere(
        &site.access.product,
        &starter,
        site.verified(digest),
        10,
        Device::NpuCard,
        &big_budget(),
    )
    .expect_err("refused");
    assert!(
        matches!(
            error,
            LoadDecisionModelError::AllowanceBelowFloor { allowance: 10, .. }
        ),
        "{error}"
    );
    assert!(starter.handed.lock().unwrap().is_empty());
}

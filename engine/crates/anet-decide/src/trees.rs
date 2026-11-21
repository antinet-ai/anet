//! Tree-ensemble decision models (specs/0081): a `.trees` entry read from its verified bundle into
//! memory, loaded and checked by the engine's tree library, and run on its own worker in the
//! budget's scheduling class, like the OpenVINO models beside it. No OpenVINO runtime is involved.

use crate::errors::{InferError, WorkerSetupError};
use crate::model::{InferenceRequest, InputShape, Ports};
use crate::tensor::{ElementKind, NamedTensor, TensorSpec, TensorValue};
use anet_host::ComputePriority;
use anet_trees::{Precision, TreeModel};
use anet_trust::Sha256Digest;
use std::sync::mpsc;

/// The one input a tree model takes: `[rows, num_feature]` values, NaN meaning missing (TRE-5).
pub const FEATURES_INPUT: &str = "features";
/// The one output: `[rows, num_target, max_num_class]` scores after post-processing (TRE-5).
pub const SCORES_OUTPUT: &str = "scores";

/// What the security log and the decision records name as the runtime of a tree model: the
/// library built into this engine, identified by its version, since no runtime bundle exists.
pub fn runtime_name() -> String {
    format!("anet-trees {}", anet_trees::LIBRARY_VERSION)
}

pub fn runtime_digest() -> Sha256Digest {
    Sha256Digest::of_bytes(runtime_name().as_bytes())
}

/// Loads the model, checks the declared shapes, warms it up and serves requests until the
/// sender is dropped. Runs on the model's own worker thread.
pub(crate) fn run_worker(
    priority: ComputePriority,
    memory_allowance: u64,
    bytes: Vec<u8>,
    shapes: &[InputShape],
    setup: &mpsc::Sender<Result<Ports, WorkerSetupError>>,
    requests: &mpsc::Receiver<InferenceRequest>,
) {
    let model = match set_up(priority, memory_allowance, bytes, shapes) {
        Ok(set_up) => set_up,
        Err(error) => {
            let _ = setup.send(Err(error));
            return;
        }
    };
    let ports = Ports {
        inputs: vec![model.input.clone()],
        outputs: vec![model.output.clone()],
        memory_measured: model.memory_measured,
        precision: model.model.shape().precision.as_str().to_string(),
    };
    if setup.send(Ok(ports)).is_err() {
        return;
    }
    while let Ok(request) = requests.recv() {
        let result = model.run(&request.inputs);
        let _ = request.reply.send(result);
    }
}

struct LoadedTrees {
    model: TreeModel,
    input: TensorSpec,
    output: TensorSpec,
    rows: u64,
    memory_measured: u64,
}

impl LoadedTrees {
    fn run(&self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError> {
        let features = inputs
            .iter()
            .find(|input| input.name == FEATURES_INPUT)
            .ok_or_else(|| InferError::MissingInput {
                name: FEATURES_INPUT.to_string(),
            })?;
        let value = match &features.value {
            TensorValue::F32(values) => {
                TensorValue::F32(self.model.predict_f32(values, self.rows)?)
            }
            TensorValue::F64(values) => {
                TensorValue::F64(self.model.predict_f64(values, self.rows)?)
            }
            other => {
                return Err(InferError::ElementTypeMismatch {
                    name: FEATURES_INPUT.to_string(),
                    expected: self.input.kind,
                    found: other.kind(),
                });
            }
        };
        Ok(vec![NamedTensor {
            name: SCORES_OUTPUT.to_string(),
            shape: self.output.shape.clone(),
            value,
        }])
    }
}

fn set_up(
    priority: ComputePriority,
    memory_allowance: u64,
    bytes: Vec<u8>,
    shapes: &[InputShape],
) -> Result<LoadedTrees, WorkerSetupError> {
    if priority == ComputePriority::Idle {
        anet_host::enter_idle_class().map_err(WorkerSetupError::IdleClass)?;
    }
    let memory_before =
        anet_host::private_memory_bytes().map_err(WorkerSetupError::PrivateMemory)?;
    let model = TreeModel::load(&bytes)?;
    drop(bytes);
    let shape = model.shape();
    let rows = declared_rows(shapes, shape.num_feature)?;
    let kind = match shape.precision {
        Precision::F32 => ElementKind::F32,
        Precision::F64 => ElementKind::F64,
    };
    let input = TensorSpec {
        name: FEATURES_INPUT.to_string(),
        kind,
        shape: vec![rows, shape.num_feature as usize],
    };
    let output = TensorSpec {
        name: SCORES_OUTPUT.to_string(),
        kind,
        shape: vec![
            rows,
            shape.num_target as usize,
            shape.max_num_class as usize,
        ],
    };
    let loaded = LoadedTrees {
        model,
        input,
        output,
        rows: rows as u64,
        memory_measured: 0,
    };
    let warm_up = NamedTensor {
        name: FEATURES_INPUT.to_string(),
        shape: loaded.input.shape.clone(),
        value: match kind {
            ElementKind::F64 => TensorValue::F64(vec![0.0; loaded.input.element_count()]),
            _ => TensorValue::F32(vec![0.0; loaded.input.element_count()]),
        },
    };
    loaded.run(&[warm_up]).map_err(WorkerSetupError::WarmUp)?;
    let memory_after =
        anet_host::private_memory_bytes().map_err(WorkerSetupError::PrivateMemory)?;
    let memory_measured = memory_after.saturating_sub(memory_before);
    if memory_measured > memory_allowance {
        return Err(WorkerSetupError::MemoryAboveAllowance {
            measured: memory_measured,
            allowance: memory_allowance,
        });
    }
    Ok(LoadedTrees {
        memory_measured,
        ..loaded
    })
}

/// The rows per request: one unless the task declares `features` as `[rows, num_feature]`.
fn declared_rows(shapes: &[InputShape], num_feature: u32) -> Result<usize, WorkerSetupError> {
    let mut rows = 1;
    for declared in shapes {
        let fits = declared.name == FEATURES_INPUT
            && declared.shape.len() == 2
            && declared.shape[0] >= 1
            && declared.shape[1] == num_feature as usize;
        if !fits {
            return Err(WorkerSetupError::TreesShape {
                name: declared.name.clone(),
                shape: declared.shape.clone(),
                num_feature,
            });
        }
        rows = declared.shape[0];
    }
    Ok(rows)
}

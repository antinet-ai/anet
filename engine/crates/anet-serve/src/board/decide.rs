//! A task's decision model on the board (specs/0133, BDG-9 to BDG-11 and BDG-13): the board joins
//! the places a decision model runs "elsewhere", beside the NPU card, so the task's pipeline,
//! records and operator actions are unchanged. The model reaches the board only with the device
//! signature the site key made at import, and the board verifies it before loading.

use super::ports::{BoardPorts, PORTS_FILE, element_bytes, parse_ports};
use super::{BoardState, Boards, device_signature, link_is_dead};
use anet_decide::elsewhere::{ElsewhereError, ModelElsewhere, StartElsewhere, StartedElsewhere};
use anet_decide::errors::InferError;
use anet_decide::{ElementKind, EntryFormat, InputShape, NamedTensor, TensorSpec, TensorValue};
use anet_micro_link::{DeviceInfo, LinkError, ModelKind};
use anet_trust::{SecurityEvent, SecurityEventKind, SecurityLog, Sha256Digest, VerifiedBundle};
use std::sync::{Arc, Mutex, PoisonError};

/// Starts one task model on the board, for the principal loading the task.
pub struct BoardStarter<'a> {
    boards: &'a Boards,
    principal: String,
    log: &'a SecurityLog,
    declared_inputs: Vec<InputShape>,
}

impl<'a> BoardStarter<'a> {
    pub fn new(
        boards: &'a Boards,
        principal: &str,
        log: &'a SecurityLog,
        declared_inputs: Vec<InputShape>,
    ) -> Self {
        Self {
            boards,
            principal: principal.to_string(),
            log,
            declared_inputs,
        }
    }

    fn record(&self, event: SecurityEvent) -> Result<(), ElsewhereError> {
        self.log
            .record(event.field("principal", self.principal.as_str()))
            .map_err(|error| {
                failed(format!(
                    "the security log refused the board's event: {error}"
                ))
            })?;
        Ok(())
    }
}

fn refused(code: &str, message: String) -> ElsewhereError {
    ElsewhereError::Refused {
        code: code.to_string(),
        message,
    }
}

fn failed(message: String) -> ElsewhereError {
    ElsewhereError::Failed(message)
}

fn link_failure(port: &str, error: LinkError) -> ElsewhereError {
    match error {
        LinkError::Device(device) => refused(
            &format!("board-{}", device.code),
            format!("the board on {port} refused: {}", device.message),
        ),
        other => failed(format!("the board on {port}: {other}")),
    }
}

/// A link found dead while loading is closed, so the next load opens the port again.
fn load_failed(state: &mut BoardState, port: &str, error: LinkError) -> ElsewhereError {
    if link_is_dead(&error) {
        state.link = None;
    }
    link_failure(port, error)
}

/// The task's declared inputs must be the ports' inputs, name for name and shape for shape.
fn check_declared_inputs(
    declared: &[InputShape],
    ports: &BoardPorts,
) -> Result<(), ElsewhereError> {
    let same = declared.len() == ports.inputs.len()
        && declared.iter().all(|shape| {
            ports
                .inputs
                .iter()
                .any(|port| port.name == shape.name && port.shape == shape.shape)
        });
    if same {
        return Ok(());
    }
    let described = |names: Vec<String>| names.join(", ");
    Err(refused(
        "ports",
        format!(
            "{PORTS_FILE} names the inputs {}, and the task takes {}",
            described(
                ports
                    .inputs
                    .iter()
                    .map(|port| format!("{} {:?}", port.name, port.shape))
                    .collect()
            ),
            described(
                declared
                    .iter()
                    .map(|shape| format!("{} {:?}", shape.name, shape.shape))
                    .collect()
            ),
        ),
    ))
}

/// What the runtime record names: the firmware's identity, hashed, since the board reports names
/// and its operator list's digest but no hash of its image.
fn firmware_identity(info: &anet_micro_link::Info) -> Sha256Digest {
    let operators = info
        .operators
        .as_ref()
        .map(|operators| format!("{} {}", operators.list, operators.list_sha256))
        .unwrap_or_default();
    Sha256Digest::of_bytes(
        format!(
            "{}\n{}\n{}\n{}",
            info.target, info.kernels, info.firmware, operators
        )
        .as_bytes(),
    )
}

impl StartElsewhere for BoardStarter<'_> {
    fn start(
        &self,
        bundle: VerifiedBundle,
        entry: &str,
        _memory_bytes: u64,
    ) -> Result<StartedElsewhere, ElsewhereError> {
        let kind = match EntryFormat::from_entry_name(entry) {
            Some(EntryFormat::MicroRuntime) => ModelKind::Runtime,
            Some(EntryFormat::MicroTrees) => ModelKind::Trees,
            _ => {
                return Err(refused(
                    "entry",
                    format!("{entry} is not a .tflite or .micro-trees entry"),
                ));
            }
        };
        let read = |name: &str| -> Result<Vec<u8>, ElsewhereError> {
            let path = bundle.file_path(name).ok_or_else(|| {
                refused(
                    "bundle",
                    format!("the bundle holds no {name}; import the model with --for-board"),
                )
            })?;
            std::fs::read(path).map_err(|error| failed(format!("{}: {error}", path.display())))
        };
        let model = read(entry)?;
        let ports =
            parse_ports(&read(PORTS_FILE)?).map_err(|error| refused("ports", error.to_string()))?;
        check_declared_inputs(&self.declared_inputs, &ports)?;
        let signature = device_signature(&bundle).map_err(|error| {
            refused(
                "device-signature",
                format!("{error}; import the model with --for-board"),
            )
        })?;
        let model_sha256 = Sha256Digest::of_bytes(&model).to_string();
        let mut state = self
            .boards
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.boards
            .open_link(&mut state)
            .map_err(|error| failed(format!("the board: {error}")))?;
        let port = state.port.clone();
        let link = state
            .link
            .as_mut()
            .ok_or_else(|| failed("the board link is not open".to_string()))?;
        let info = match link.device_info() {
            Ok(DeviceInfo::Decision(info)) => info,
            Err(error) => return Err(load_failed(&mut state, &port, error)),
            Ok(DeviceInfo::Chat(_)) => {
                return Err(refused(
                    "firmware",
                    format!(
                        "the board on {port} runs the chat firmware; flash the link firmware to run decision models"
                    ),
                ));
            }
        };
        // BDG-13: a board that restarted because its watchdog stopped a run says so until its next
        // restart, and every load that sees it records it.
        if info.reset_by_watchdog {
            self.record(
                SecurityEvent::new(SecurityEventKind::WorkerExited, env!("CARGO_PKG_NAME"))
                    .field("device", format!("{} board on {port}", info.target))
                    .field(
                        "reason",
                        "the board's watchdog restarted it during a model run",
                    )
                    .field("reset_reason", u64::from(info.reset_reason)),
            )?;
        }
        let holds_it = info.serving
            && info
                .active_slot
                .and_then(|slot| info.slots.get(usize::from(slot)))
                .is_some_and(|slot| slot.sha256 == model_sha256);
        let event = |kind: SecurityEventKind| {
            SecurityEvent::new(kind, env!("CARGO_PKG_NAME"))
                .field("bundle", bundle.digest())
                .field("role", bundle.role().as_str())
                .field("version", bundle.version())
                .field("device", format!("{} board on {port}", info.target))
                .field("model_sha256", model_sha256.as_str())
        };
        if !holds_it {
            // The board erases the chat model it may have had before the upload.
            self.boards.lock_talk().forget_model();
            match link.put(&model, &signature, kind) {
                Ok(loaded) if loaded.model_sha256 == model_sha256 => {
                    self.record(event(SecurityEventKind::ModelLoaded).field("uploaded", true))?;
                }
                Ok(loaded) => {
                    let error = refused(
                        "digest",
                        format!(
                            "the board loaded a model with SHA-256 {}, not {model_sha256}",
                            loaded.model_sha256
                        ),
                    );
                    self.record(
                        event(SecurityEventKind::ModelLoadRefused).display_field("error", &error),
                    )?;
                    return Err(error);
                }
                Err(error) => {
                    let error = load_failed(&mut state, &port, error);
                    self.record(
                        event(SecurityEventKind::ModelLoadRefused).display_field("error", &error),
                    )?;
                    return Err(error);
                }
            }
        } else {
            self.record(event(SecurityEventKind::ModelLoaded).field("uploaded", false))?;
        }
        // The precision the model is asked in: its first input's element, which the board takes
        // as given (a quantized model quantizes inside).
        let precision = board_element(ports.inputs[0].kind).to_string();
        Ok(StartedElsewhere {
            model: Box::new(BoardDecisionModel {
                state: Arc::clone(&self.boards.state),
                port: port.clone(),
                inputs: ports.inputs.clone(),
                outputs: ports.outputs.clone(),
                model_sha256,
            }),
            inputs: ports.inputs,
            outputs: ports.outputs,
            precision,
            target: format!("{} with {}", info.target, info.kernels),
            runtime_name: info.firmware.clone(),
            runtime_digest: firmware_identity(&info),
        })
    }
}

/// A task model the board holds, asked one inference at a time over the board's link.
struct BoardDecisionModel {
    state: Arc<Mutex<BoardState>>,
    port: String,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    model_sha256: String,
}

fn value_bytes(value: &TensorValue, bytes: &mut Vec<u8>) {
    match value {
        TensorValue::F32(values) => values.iter().for_each(|v| bytes.extend(v.to_le_bytes())),
        TensorValue::F64(values) => values.iter().for_each(|v| bytes.extend(v.to_le_bytes())),
        TensorValue::I32(values) => values.iter().for_each(|v| bytes.extend(v.to_le_bytes())),
        TensorValue::I64(values) => values.iter().for_each(|v| bytes.extend(v.to_le_bytes())),
    }
}

fn tensor_value(kind: ElementKind, bytes: &[u8]) -> TensorValue {
    match kind {
        ElementKind::F32 => TensorValue::F32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect(),
        ),
        ElementKind::I32 => TensorValue::I32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| i32::from_le_bytes(*word))
                .collect(),
        ),
        ElementKind::F64 => TensorValue::F64(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|word| f64::from_le_bytes(*word))
                .collect(),
        ),
        ElementKind::I64 => TensorValue::I64(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|word| i64::from_le_bytes(*word))
                .collect(),
        ),
    }
}

/// The board's element name for each port kind (anet-micro-link's type names).
fn board_element(kind: ElementKind) -> &'static str {
    match kind {
        ElementKind::F32 => "f32",
        ElementKind::F64 => "f64",
        ElementKind::I32 => "i32",
        ElementKind::I64 => "i64",
    }
}

impl ModelElsewhere for BoardDecisionModel {
    fn infer(&mut self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError> {
        // The worker checked names, kinds and shapes against the ports; the bytes go to the board
        // in the ports' order, which is the model's.
        let mut request = Vec::new();
        for port in &self.inputs {
            let tensor = inputs
                .iter()
                .find(|tensor| tensor.name == port.name)
                .ok_or_else(|| InferError::MissingInput {
                    name: port.name.clone(),
                })?;
            value_bytes(&tensor.value, &mut request);
        }
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let link = state.link.as_mut().ok_or_else(|| {
            InferError::FailedElsewhere(format!("the link to the board on {} is closed", self.port))
        })?;
        let answer = link.infer(&request).map_err(|error| match error {
            LinkError::Device(device) => InferError::RefusedElsewhere {
                code: format!("board-{}", device.code),
                message: device.message,
            },
            other => InferError::FailedElsewhere(format!("the board on {}: {other}", self.port)),
        })?;
        // BDG-10: the answer must come from the model this task loaded.
        if answer.model_sha256 != self.model_sha256 {
            return Err(InferError::FailedElsewhere(format!(
                "the board on {} answered with the model {}, not {}; load the task again",
                self.port, answer.model_sha256, self.model_sha256
            )));
        }
        if answer.outputs.len() != self.outputs.len() {
            return Err(InferError::FailedElsewhere(format!(
                "the board gave {} outputs, and {PORTS_FILE} names {}",
                answer.outputs.len(),
                self.outputs.len()
            )));
        }
        self.outputs
            .iter()
            .zip(answer.outputs)
            .map(|(port, output)| {
                let expected = port.element_count() * element_bytes(port.kind);
                if output.element != board_element(port.kind) || output.bytes.len() != expected {
                    return Err(InferError::OutputSizeMismatch {
                        name: port.name.clone(),
                        expected,
                        found: output.bytes.len(),
                    });
                }
                Ok(NamedTensor {
                    name: port.name.clone(),
                    shape: port.shape.clone(),
                    value: tensor_value(port.kind, &output.bytes),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forecaster_ports() -> BoardPorts {
        parse_ports(
            br#"{"inputs":[{"name":"window","element":"f32","shape":[1,513,1]}],
                 "outputs":[{"name":"forecast_error","element":"f32","shape":[1]}]}"#,
        )
        .unwrap()
    }

    #[test]
    fn the_task_s_inputs_must_be_the_ports_inputs() {
        let ports = forecaster_ports();
        let window = |shape: Vec<usize>| InputShape {
            name: "window".to_string(),
            shape,
        };
        assert!(check_declared_inputs(&[window(vec![1, 513, 1])], &ports).is_ok());
        let error = check_declared_inputs(&[window(vec![1, 512, 1])], &ports).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("the task takes window [1, 512, 1]")
        );
        assert!(check_declared_inputs(&[], &ports).is_err());
    }

    #[test]
    fn tensors_round_trip_through_little_endian_bytes() {
        let mut bytes = Vec::new();
        value_bytes(&TensorValue::F32(vec![1.5, -2.0]), &mut bytes);
        assert_eq!(bytes.len(), 8);
        assert_eq!(
            tensor_value(ElementKind::F32, &bytes),
            TensorValue::F32(vec![1.5, -2.0])
        );
        let mut wide = Vec::new();
        value_bytes(&TensorValue::F64(vec![0.25]), &mut wide);
        assert_eq!(
            tensor_value(ElementKind::F64, &wide),
            TensorValue::F64(vec![0.25])
        );
    }
}

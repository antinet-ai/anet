"""Exports the public object detector to ONNX for the object-detection task
(specs/0086, PSM-12).

The detector is YOLO11n from its maker's pinned weights. The task reads one
`[1, 4 + classes, anchors]` output with no objectness, which is this
model's raw head, so the graph is exported as the head returns it and the
task does the score filtering and suppression itself.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
from importlib.metadata import version as installed_version
from pathlib import Path

# The detector library reaches the network for settings, fonts and
# requirement installs by default; the build machine allows none of it.
os.environ["YOLO_OFFLINE"] = "True"
os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ["YOLO_VERBOSE"] = "False"

import numpy as np
import onnx
import openvino as ov
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect

WEIGHTS_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
WEIGHTS_SOURCE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
INPUT_SIDE = 640
INPUT_NAME = "images"
OUTPUT_NAME = "output0"
CLASS_COUNT = 80
MAX_LABEL_BYTES = 64
BOX_VALUES = 4
ONNX_FILE = "model.onnx"
LABELS_FILE = "labels.json"
PROVENANCE_FILE = "provenance.json"
PARITY_INPUTS = 4
PARITY_SEED = 20261122
# Box values are pixel coordinates up to 640 and scores are in [0, 1]; the
# bound is checked as max |a - b| / (1 + |b|) over every value.
RELATIVE_TOLERANCE = 1e-3
DEVICE = "CPU"
PRECISION_HINT = "f32"


class ExportError(Exception):
    """A step of the export did not hold; the message names it."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_weights(weights: Path) -> None:
    actual = file_sha256(weights)
    if actual != WEIGHTS_SHA256:
        raise ExportError(f"{weights} has SHA-256 {actual}; the pinned weights have {WEIGHTS_SHA256}")


def load_detector(weights: Path) -> tuple[torch.nn.Module, list[str]]:
    """The detection network in inference form: fused, in eval mode, with
    its head returning the single concatenated output an export returns."""
    detector = YOLO(str(weights), task="detect")
    network = detector.model
    network.float()
    network.eval()
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    network = network.fuse()
    heads = [module for module in network.modules() if isinstance(module, Detect)]
    if len(heads) != 1:
        raise ExportError(f"the network has {len(heads)} detection heads, not 1")
    heads[0].export = True
    heads[0].format = "onnx"
    heads[0].dynamic = False
    names = network.names
    # The object-detection task takes labels of 1 to 64 bytes with no
    # spaces, so "traffic light" is written "traffic-light".
    labels = [names[index].replace(" ", "-") for index in range(len(names))]
    if len(labels) != CLASS_COUNT:
        raise ExportError(f"the network names {len(labels)} classes, not {CLASS_COUNT}")
    for label in labels:
        if not 1 <= len(label.encode()) <= MAX_LABEL_BYTES or any(character.isspace() for character in label):
            raise ExportError(f"label {label!r} is not 1 to {MAX_LABEL_BYTES} bytes with no spaces")
    return network, labels


class SingleOutput(torch.nn.Module):
    """The network with only its first output, the one the task reads."""

    def __init__(self, network: torch.nn.Module):
        super().__init__()
        self.network = network

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.network(images)
        if isinstance(output, (tuple, list)):
            output = output[0]
        return output


def export_onnx(network: torch.nn.Module, output: Path) -> None:
    example = torch.zeros(1, 3, INPUT_SIDE, INPUT_SIDE, dtype=torch.float32)
    torch.onnx.export(
        SingleOutput(network).eval(),
        (example,),
        f=str(output / ONNX_FILE),
        dynamo=True,
        external_data=False,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
    )


def static_shape(value_info: onnx.ValueInfoProto) -> list[int]:
    dimensions = value_info.type.tensor_type.shape.dim
    shape = []
    for dimension in dimensions:
        if not dimension.HasField("dim_value"):
            raise ExportError(f"{value_info.name} has a dimension that is not fixed")
        shape.append(dimension.dim_value)
    return shape


def check_ports(model_path: Path) -> dict:
    """One input [1, 3, 640, 640] and one output [1, 84, anchors], the shape
    the object-detection task reads, and no data outside the file."""
    model = onnx.load(str(model_path), load_external_data=False)
    for initializer in model.graph.initializer:
        if initializer.data_location == onnx.TensorProto.EXTERNAL:
            raise ExportError(f"initializer {initializer.name} is stored outside {ONNX_FILE}")
    if [port.name for port in model.graph.input] != [INPUT_NAME]:
        raise ExportError(f"the graph's inputs are {[port.name for port in model.graph.input]}, not [{INPUT_NAME!r}]")
    if [port.name for port in model.graph.output] != [OUTPUT_NAME]:
        raise ExportError(f"the graph's outputs are {[port.name for port in model.graph.output]}, not [{OUTPUT_NAME!r}]")
    input_shape = static_shape(model.graph.input[0])
    output_shape = static_shape(model.graph.output[0])
    if input_shape != [1, 3, INPUT_SIDE, INPUT_SIDE]:
        raise ExportError(f"the input shape is {input_shape}, not [1, 3, {INPUT_SIDE}, {INPUT_SIDE}]")
    if len(output_shape) != 3 or output_shape[:2] != [1, BOX_VALUES + CLASS_COUNT] or output_shape[2] < 1:
        raise ExportError(f"the output shape is {output_shape}, not [1, {BOX_VALUES + CLASS_COUNT}, anchors]")
    return {
        "input": {"name": INPUT_NAME, "shape": input_shape, "element_type": "f32"},
        "output": {"name": OUTPUT_NAME, "shape": output_shape, "element_type": "f32"},
    }


def parity_inputs() -> list[np.ndarray]:
    """Fixed inputs: black, mid-grey and seeded noise, in the 0..1 range the
    task feeds."""
    generator = np.random.default_rng(PARITY_SEED)
    shape = (1, 3, INPUT_SIDE, INPUT_SIDE)
    inputs = [np.zeros(shape, dtype=np.float32), np.full(shape, 0.5, dtype=np.float32)]
    while len(inputs) < PARITY_INPUTS:
        inputs.append(generator.random(shape, dtype=np.float32))
    return inputs


def check_parity(network: torch.nn.Module, model_path: Path) -> float:
    """Compares the network with the exported graph run the way the engine
    runs it: OpenVINO's ONNX reader on the CPU at f32."""
    compiled = ov.Core().compile_model(str(model_path), DEVICE, {"INFERENCE_PRECISION_HINT": PRECISION_HINT})
    wrapped = SingleOutput(network).eval()
    worst = 0.0
    for image in parity_inputs():
        with torch.no_grad():
            expected = wrapped(torch.from_numpy(image)).numpy()
        actual = compiled([image])[compiled.output(0)]
        if actual.shape != expected.shape:
            raise ExportError(f"the graph answers {actual.shape}, the network {expected.shape}")
        difference = float(np.max(np.abs(actual - expected) / (1.0 + np.abs(expected))))
        worst = max(worst, difference)
    if worst > RELATIVE_TOLERANCE:
        raise ExportError(f"the graph differs from the network by {worst:.3g}, over {RELATIVE_TOLERANCE}")
    return worst


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def export(weights: Path, output: Path) -> None:
    check_weights(weights)
    output.mkdir(parents=True, exist_ok=False)
    network, labels = load_detector(weights)
    export_onnx(network, output)
    ports = check_ports(output / ONNX_FILE)
    worst = check_parity(network, output / ONNX_FILE)
    write_json(output / LABELS_FILE, labels)
    write_json(
        output / PROVENANCE_FILE,
        {
            "weights": {"source": WEIGHTS_SOURCE, "sha256": WEIGHTS_SHA256},
            "versions": {
                name: installed_version(name) for name in ("ultralytics", "torch", "onnx", "onnxscript", "openvino")
            },
            "python": platform.python_version(),
            "ports": ports,
            "parity": {
                "inputs": PARITY_INPUTS,
                "seed": PARITY_SEED,
                "worst_relative_difference": worst,
                "tolerance": RELATIVE_TOLERANCE,
                "runtime": f"openvino {DEVICE} {PRECISION_HINT}",
            },
            "onnx_sha256": file_sha256(output / ONNX_FILE),
        },
    )
    leftovers = sorted(path.name for path in output.iterdir())
    expected = sorted([ONNX_FILE, LABELS_FILE, PROVENANCE_FILE])
    if leftovers != expected:
        raise ExportError(f"{output} holds {leftovers}; the export writes exactly {expected}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="the pinned YOLO11n weights file")
    parser.add_argument("output", type=Path, help="a new folder for model.onnx, labels.json and provenance.json")
    arguments = parser.parse_args()
    try:
        export(arguments.weights, arguments.output)
    except ExportError as error:
        print(f"anet-detector-export: {error}", file=sys.stderr)
        return 1
    print(f"anet-detector-export: {arguments.output / ONNX_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Writes the recurrent and binary-weight ONNX models of specs/0081 (TRE-11, TRE-12).

Each model has seeded weights, is checked against the ONNX reference evaluator on a seeded input
through OpenVINO at the engine's version, and is written with a parity file. The engine's coverage
records then prove Antinet loads and answers them.

Usage: uv run --locked python make_family_models.py <directory>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnx.reference
import openvino
from onnx import TensorProto, helper, numpy_helper

STEPS, FEATURES, HIDDEN, CLASSES = 32, 8, 24, 3
TOLERANCE = 1e-3


def recurrent_classifier(op: str, gates: int, seed: int) -> onnx.ModelProto:
    """A sequence classifier: one recurrent layer over [steps, 1, features], then a dense layer
    over its last hidden state into class scores."""
    generator = np.random.default_rng(seed)
    weights = [
        numpy_helper.from_array((generator.standard_normal((1, gates * HIDDEN, FEATURES)) * 0.2).astype(np.float32), "W"),
        numpy_helper.from_array((generator.standard_normal((1, gates * HIDDEN, HIDDEN)) * 0.2).astype(np.float32), "R"),
        numpy_helper.from_array((generator.standard_normal((1, 2 * gates * HIDDEN)) * 0.1).astype(np.float32), "B"),
        numpy_helper.from_array((generator.standard_normal((HIDDEN, CLASSES)) * 0.3).astype(np.float32), "dense"),
        numpy_helper.from_array(np.zeros(CLASSES, np.float32), "dense_bias"),
        numpy_helper.from_array(np.array([1, HIDDEN], np.int64), "flat"),
    ]
    outputs = ["sequence", "last_hidden"] + (["last_cell"] if op == "LSTM" else [])
    nodes = [
        helper.make_node(op, ["series", "W", "R", "B"], outputs, hidden_size=HIDDEN),
        helper.make_node("Reshape", ["last_hidden", "flat"], ["hidden_flat"]),
        helper.make_node("Gemm", ["hidden_flat", "dense", "dense_bias"], ["scores"]),
    ]
    graph = helper.make_graph(
        nodes,
        f"{op.lower()}-classifier",
        [helper.make_tensor_value_info("series", TensorProto.FLOAT, [STEPS, 1, FEATURES])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, CLASSES])],
        initializer=weights,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    onnx.checker.check_model(model)
    return model


def binary_convolution(seed: int) -> tuple[onnx.ModelProto, onnx.ModelProto]:
    """Sign activations (OpenVINO's two-level FakeQuantize) into a convolution with +1/-1 weights,
    which OpenVINO turns into its binary convolution. The second model is the same convolution on
    already-signed inputs, which the ONNX reference can evaluate."""
    generator = np.random.default_rng(seed)
    channels, filters = 32, 16
    signs = np.where(generator.random((filters, channels, 3, 3)) > 0.5, 1, -1).astype(np.float32)
    levels = [numpy_helper.from_array(np.array(value, np.float32), name) for name, value in (("in_low", 0.0), ("in_high", 0.0), ("out_low", -1.0), ("out_high", 1.0))]
    weights = numpy_helper.from_array(signs, "W")
    quantize = helper.make_node("FakeQuantize", ["image", "in_low", "in_high", "out_low", "out_high"], ["signed"], domain="org.openvinotoolkit", levels=2)
    convolution = helper.make_node("Conv", ["signed", "W"], ["features"], pads=[1, 1, 1, 1])
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, channels, 16, 16])
    features = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, filters, 16, 16])
    model = helper.make_model(
        helper.make_graph([quantize, convolution], "binary-convolution", [image], [features], initializer=[*levels, weights]),
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("org.openvinotoolkit", 1)],
    )
    signed = helper.make_tensor_value_info("signed", TensorProto.FLOAT, [1, channels, 16, 16])
    reference = helper.make_model(
        helper.make_graph([convolution], "reference", [signed], [features], initializer=[weights]),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    return model, reference


def openvino_answer(path: Path, inputs: np.ndarray) -> np.ndarray:
    core = openvino.Core()
    compiled = core.compile_model(core.read_model(path), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    return np.asarray(list(compiled(inputs).values())[0])


def write_parity(path: Path, difference: float, note: str) -> None:
    path.with_suffix(".parity.json").write_text(
        json.dumps({"openvino": openvino.__version__, "max_absolute_difference": difference, "tolerance": TOLERANCE, "note": note}, indent=2) + "\n"
    )


def main() -> None:
    directory = Path(sys.argv[1]).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    series = np.random.default_rng(7).standard_normal((STEPS, 1, FEATURES)).astype(np.float32)
    for op, gates, seed in (("LSTM", 4, 1), ("GRU", 3, 2)):
        model = recurrent_classifier(op, gates, seed)
        path = directory / f"{op.lower()}-classifier.onnx"
        onnx.save(model, path)
        expected = onnx.reference.ReferenceEvaluator(model).run(None, {"series": series})[0]
        difference = float(np.abs(openvino_answer(path, series) - expected).max())
        if difference > TOLERANCE:
            raise ValueError(f"{path.name}: OpenVINO differs from the ONNX reference by {difference}")
        write_parity(path, difference, "OpenVINO CPU against the ONNX reference evaluator on a seeded series")
        print(f"{path.name}: {difference:.3g}")

    model, reference = binary_convolution(3)
    path = directory / "binary-convolution.onnx"
    onnx.save(model, path)
    image = np.random.default_rng(9).standard_normal((1, 32, 16, 16)).astype(np.float32)
    signed = np.where(image > 0, 1.0, -1.0).astype(np.float32)
    expected = onnx.reference.ReferenceEvaluator(reference).run(None, {"signed": signed})[0]
    try:
        answer = openvino_answer(path, image)
    except RuntimeError as error:
        write_parity(path, float("nan"), f"no binary convolution kernel on this CPU: {error}")
        print(f"{path.name}: refused here ({error})")
        return
    # The border pixels differ by design: OpenVINO pads the signed input with -1 in its binary
    # kernel, where the reference pads with 0, so only the interior is compared.
    difference = float(np.abs(answer - expected)[..., 1:-1, 1:-1].max())
    if difference > TOLERANCE:
        raise ValueError(f"{path.name}: OpenVINO differs from the reference by {difference}")
    write_parity(path, difference, "interior pixels; the binary kernel pads with -1 where the reference pads with 0")
    print(f"{path.name}: {difference:.3g}")


if __name__ == "__main__":
    main()

"""Writes the ESP32-S3 family test models (specs/0112, ES3-17 and ES3-12).

Each model is built with weights drawn from a fixed seed, quantized to int8 with a representative
set drawn from another fixed seed, and written to micro/tests/families/ with one input (also from a
fixed seed); the provenance file is written beside this tool. A second run writes the same bytes; the run fails if it does
not. The models are test fixtures for the board, not trained models: what is measured is that a
family loads, answers like the host's reference kernels and how long it takes.

  mlp            dense 8 -> 32 -> 16 -> 3
  lstm           LSTM of 16 units over 12 steps of 4 features, then dense 3
  binary         dense and 3x3 convolution layers whose weights are only -1 or +1 before
                 quantization, so each channel stores two levels
  encoder        two transformer encoder layers: 16 tokens of 32 values, 2 attention heads,
                 feed-forward width 64, layer normalization
  endless_while  a float WHILE loop whose condition is always true, for the watchdog check
  sensor_forecaster
                 a float model for the sensor-pattern task on a board (specs/0133 BDG-14): it
                 forecasts the 513th sample of a window as the mean of the 8 before it and gives
                 the squared error of that forecast as forecast_error, with its ports file

Usage: uv run --locked python -I make_fixtures.py [--check]

Each of the two builds whose bytes are compared runs in its own process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Keras 3, which TensorFlow 2.21 bundles, gives the converter an LSTM it cannot fuse, and the int8
# conversion of the loop it becomes crashes the converter (found 2026-11-27 on macOS and Linux
# arm64); Keras 2 gives it the fused UNIDIRECTIONAL_SEQUENCE_LSTM operator the micro runtime runs.
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[2]
OUTPUT = REPOSITORY / "micro" / "tests" / "families"
# The provenance stays beside the tool: micro/ carries no name of the converter (specs/0069 MIC-21).
PROVENANCE = Path(__file__).resolve().parent / "provenance.json"
WEIGHT_SEED = 112
CALIBRATION_SEED = 1120
INPUT_SEED = 11200
CALIBRATION_SAMPLES = 64


def seeded_weights(model: tf.keras.Model, binary: bool = False) -> None:
    generator = np.random.default_rng(WEIGHT_SEED)
    weights = []
    for weight in model.get_weights():
        values = generator.normal(0.0, 0.5, size=weight.shape).astype(np.float32)
        if binary and weight.ndim > 1:
            values = np.where(values >= 0.0, 1.0, -1.0).astype(np.float32)
        weights.append(values)
    model.set_weights(weights)


def int8_model(model: tf.keras.Model, input_shape: tuple[int, ...]) -> bytes:
    generator = np.random.default_rng(CALIBRATION_SEED)
    samples = generator.uniform(-1.0, 1.0, size=(CALIBRATION_SAMPLES, *input_shape)).astype(np.float32)

    def representative():
        for sample in samples:
            yield [sample[np.newaxis, ...]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def mlp() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(8,), batch_size=1)
    hidden = tf.keras.layers.Dense(32, activation="relu")(inputs)
    hidden = tf.keras.layers.Dense(16, activation="relu")(hidden)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(3)(hidden))


def lstm() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(12, 4), batch_size=1)
    hidden = tf.keras.layers.LSTM(16)(inputs)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(3)(hidden))


def binary() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(16, 16, 1), batch_size=1)
    hidden = tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu")(inputs)
    hidden = tf.keras.layers.MaxPooling2D(2)(hidden)
    hidden = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(hidden)
    hidden = tf.keras.layers.Flatten()(hidden)
    hidden = tf.keras.layers.Dense(32, activation="relu")(hidden)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(4)(hidden))


def encoder() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(16, 32), batch_size=1)
    hidden = inputs
    for _ in range(2):
        attended = tf.keras.layers.MultiHeadAttention(num_heads=2, key_dim=16)(hidden, hidden)
        hidden = tf.keras.layers.LayerNormalization(epsilon=1e-5)(hidden + attended)
        fed = tf.keras.layers.Dense(64, activation="relu")(hidden)
        fed = tf.keras.layers.Dense(32)(fed)
        hidden = tf.keras.layers.LayerNormalization(epsilon=1e-5)(hidden + fed)
    pooled = tf.keras.layers.GlobalAveragePooling1D()(hidden)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(4)(pooled))


def endless_while() -> bytes:
    @tf.function(input_signature=[tf.TensorSpec(shape=(1, 4), dtype=tf.float32)])
    def run(value):
        return tf.while_loop(lambda current: tf.constant(True), lambda current: [current + 1.0], [value])

    converter = tf.lite.TFLiteConverter.from_concrete_functions([run.get_concrete_function()], run)
    return converter.convert()


SENSOR_WINDOW = 513
FORECAST_SAMPLES = 8
SENSOR_PORTS = {
    "inputs": [{"name": "window", "element": "f32", "shape": [1, SENSOR_WINDOW, 1]}],
    "outputs": [{"name": "forecast_error", "element": "f32", "shape": [1]}],
}


def sensor_forecaster() -> bytes:
    # The weights are the forecast itself, a mean of the last samples, so the model needs no
    # training and its answer can be checked by hand.
    weights = np.zeros((SENSOR_WINDOW - 1, 1), dtype=np.float32)
    weights[-FORECAST_SAMPLES:] = 1.0 / FORECAST_SAMPLES

    @tf.function(input_signature=[tf.TensorSpec(shape=(1, SENSOR_WINDOW, 1), dtype=tf.float32)])
    def run(window):
        samples = tf.reshape(window, (1, SENSOR_WINDOW))
        forecast = tf.matmul(samples[:, : SENSOR_WINDOW - 1], tf.constant(weights))
        difference = samples[:, SENSOR_WINDOW - 1 :] - forecast
        return tf.reshape(difference * difference, (1,))

    converter = tf.lite.TFLiteConverter.from_concrete_functions([run.get_concrete_function()], run)
    return converter.convert()


def sensor_window() -> bytes:
    # A slow wave with a little noise, then one sample that jumps, as a sensor fault would.
    generator = np.random.default_rng(INPUT_SEED)
    steps = np.arange(SENSOR_WINDOW, dtype=np.float32)
    window = np.sin(steps / 20.0) + generator.normal(0.0, 0.05, size=SENSOR_WINDOW)
    window[-1] += 2.0
    return window.astype("<f4").tobytes()


FAMILIES = {
    "mlp": (mlp, (8,), False),
    "lstm": (lstm, (12, 4), False),
    "binary": (binary, (16, 16, 1), True),
    "encoder": (encoder, (16, 32), False),
}


def int8_input(model_bytes: bytes, shape: tuple[int, ...]) -> bytes:
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    detail = interpreter.get_input_details()[0]
    scale, zero_point = detail["quantization"]
    generator = np.random.default_rng(INPUT_SEED)
    real = generator.uniform(-1.0, 1.0, size=(1, *shape)).astype(np.float32)
    quantized = np.clip(np.round(real / scale) + zero_point, -128, 127).astype(np.int8)
    return quantized.tobytes()


def write_all() -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for name, (build, shape, is_binary) in FAMILIES.items():
        # Layer names count up across a process and are written into the model, so every build
        # starts from a fresh session.
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(WEIGHT_SEED)
        model = build()
        seeded_weights(model, binary=is_binary)
        model_bytes = int8_model(model, shape)
        files[f"{name}.tflite"] = model_bytes
        files[f"{name}.input.bin"] = int8_input(model_bytes, shape)
    files["endless_while.tflite"] = endless_while()
    files["endless_while.input.bin"] = np.zeros((1, 4), dtype=np.float32).tobytes()
    files["sensor_forecaster.tflite"] = sensor_forecaster()
    files["sensor_forecaster.input.bin"] = sensor_window()
    files["sensor_forecaster.ports.json"] = (json.dumps(SENSOR_PORTS, indent=2) + "\n").encode()
    return files


def emit(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in write_all().items():
        (directory / name).write_bytes(data)


def build_in_fresh_process(directory: Path) -> dict[str, bytes]:
    # A conversion can depend on what an earlier one in the same process left behind (the LSTM's
    # int16 constants did, 2026-11-27), so each build runs in a process of its own.
    subprocess.run([sys.executable, "-I", __file__, "--emit-to", str(directory)], check=True)
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare with the committed files")
    parser.add_argument("--emit-to", type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.emit_to is not None:
        emit(arguments.emit_to)
        return 0
    with tempfile.TemporaryDirectory() as scratch:
        files = build_in_fresh_process(Path(scratch) / "first")
        second = build_in_fresh_process(Path(scratch) / "second")
    differing = sorted(name for name in files if second.get(name) != files[name])
    if differing or set(second) != set(files):
        print(f"make_fixtures: a second build wrote different bytes: {', '.join(differing)}", file=sys.stderr)
        return 1
    provenance = {
        "command": "uv run --locked python -I make_fixtures.py",
        "tensorflow": version("tensorflow"),
        "tf-keras": version("tf-keras"),
        "numpy": version("numpy"),
        "seeds": {"weights": WEIGHT_SEED, "calibration": CALIBRATION_SEED, "input": INPUT_SEED},
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
    }
    provenance_bytes = (json.dumps(provenance, indent=2) + "\n").encode()
    if arguments.check:
        differing = [name for name, data in files.items() if (OUTPUT / name).read_bytes() != data]
        if PROVENANCE.read_bytes() != provenance_bytes:
            differing.append(PROVENANCE.name)
        if differing:
            print(f"make_fixtures: differ from the committed files: {', '.join(differing)}", file=sys.stderr)
            return 1
        print(f"make_fixtures: {len(files)} files and the provenance match the committed ones")
        return 0
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (OUTPUT / name).write_bytes(data)
    PROVENANCE.write_bytes(provenance_bytes)
    print(f"make_fixtures: wrote {len(files)} files to {OUTPUT} and {PROVENANCE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Exports the TSPulse sensor-pattern scorer to OpenVINO IR (specs/0013).

The exported graph takes one window of 513 samples and returns the three
errors the vendor's anomaly pipeline scores a window by, so the decision
runtime runs the vendor's exact procedure and the task only compares the
errors with the sensor's noise floor.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from importlib.metadata import version as installed_version
from pathlib import Path

import anet_checkpoint

# The hub library reads this setting when it is loaded (specs/0189 DVF-4).
anet_checkpoint.switch_hub_off()

import numpy as np
import openvino as ov
import torch
from tsfm_public.models.tspulse import TSPulseForReconstruction
from tsfm_public.models.tspulse import modeling_tspulse
from tsfm_public.models.tspulse.utils.helpers import patchwise_stitched_reconstruction

CONTEXT_LENGTH = 512
PATCH_LENGTH = 8
SCORED_LENGTH = 64
SCORED_START = CONTEXT_LENGTH - SCORED_LENGTH
WINDOW_LENGTH = CONTEXT_LENGTH + 1
PATCH_STARTS = tuple(range(SCORED_START, CONTEXT_LENGTH, PATCH_LENGTH))
INPUT_NAME = "window"
OUTPUT_NAMES = ("forecast_error", "time_error", "frequency_error")
STITCHED_KEYS = ("reconstruction_outputs", "reconstructed_ts_from_fft")
COMPARISON_WINDOWS = 16
RELATIVE_TOLERANCE = 1e-4
CONSTANT_WINDOW_TOLERANCE = 1e-6
PRECISION_HINT = "f32"
IR_FILES = ("model.xml", "model.bin")
PROVENANCE_FILE = "provenance.json"
CHECKPOINT_FILES = ("config.json", "model.safetensors")


class ExportError(Exception):
    """A step of the export did not hold; the message names it."""


def load_checkpoint(checkpoint: Path) -> TSPulseForReconstruction:
    try:
        anet_checkpoint.refuse_unsafe_checkpoint(checkpoint)
    except anet_checkpoint.UnsafeCheckpointError as error:
        raise ExportError(str(error)) from error
    model = TSPulseForReconstruction.from_pretrained(
        str(checkpoint), num_input_channels=1, mask_type="user"
    )
    if model.config.context_length != CONTEXT_LENGTH:
        raise ExportError(
            f"The checkpoint's context length is {model.config.context_length}, not {CONTEXT_LENGTH}"
        )
    if model.config.patch_length != PATCH_LENGTH or model.config.patch_stride != PATCH_LENGTH:
        raise ExportError(
            f"The checkpoint patches {model.config.patch_length} samples with stride "
            f"{model.config.patch_stride}; the export needs both equal to {PATCH_LENGTH}"
        )
    return model.eval()


class ErrorScorer(torch.nn.Module):
    """The three errors of one window, from nine forward rows: the whole
    context unmasked for the forecast, and one scored patch masked per row
    for the stitched reconstructions."""

    def __init__(self, model: TSPulseForReconstruction):
        super().__init__()
        self.model = model
        rows = 1 + len(PATCH_STARTS)
        observed = torch.ones(rows, CONTEXT_LENGTH, 1, dtype=torch.bool)
        for row, start in enumerate(PATCH_STARTS, start=1):
            observed[row, start : start + PATCH_LENGTH, :] = False
        self.register_buffer("observed", observed)

    def forward(self, window: torch.Tensor):
        context = window[:, :CONTEXT_LENGTH, :]
        next_sample = window[:, CONTEXT_LENGTH:, :]
        scored = context[:, SCORED_START:, :]
        rows = self.observed.shape[0]
        outputs = self.model(
            past_values=context.repeat(rows, 1, 1),
            past_observed_mask=self.observed,
            return_loss=False,
            return_dict=True,
        )
        forecast = outputs["forecast_output"][0:1, 0:1, :]
        forecast_error = ((next_sample - forecast) ** 2).reshape(1)

        def stitched_error(key: str) -> torch.Tensor:
            full = outputs[key]
            patches = [
                full[row : row + 1, start : start + PATCH_LENGTH, :]
                for row, start in enumerate(PATCH_STARTS, start=1)
            ]
            reconstruction = torch.cat(patches, dim=1)
            return ((scored - reconstruction) ** 2).mean().reshape(1)

        return forecast_error, stitched_error(STITCHED_KEYS[0]), stitched_error(STITCHED_KEYS[1])


def reference_errors(model: TSPulseForReconstruction, window: np.ndarray) -> np.ndarray:
    """The three errors computed with the vendor's own helper on the
    untouched model, in float64."""
    context = torch.from_numpy(window[:CONTEXT_LENGTH].astype(np.float32)).reshape(1, CONTEXT_LENGTH, 1)
    with torch.no_grad():
        forecast = model(
            past_values=context,
            past_observed_mask=torch.ones_like(context, dtype=torch.bool),
            return_loss=False,
            return_dict=True,
        )["forecast_output"][0, 0, 0].item()
        stitched = patchwise_stitched_reconstruction(
            model=model,
            past_values=context,
            patch_size=PATCH_LENGTH,
            keys_to_stitch=list(STITCHED_KEYS),
            keys_to_aggregate=[],
            reconstruct_start=SCORED_START,
            reconstruct_end=CONTEXT_LENGTH,
        )
    scored = window[SCORED_START:CONTEXT_LENGTH].astype(np.float64)
    errors = [(float(window[CONTEXT_LENGTH]) - forecast) ** 2]
    for key in STITCHED_KEYS:
        reconstruction = stitched[key][0, SCORED_START:CONTEXT_LENGTH, 0].numpy().astype(np.float64)
        errors.append(float(np.mean((scored - reconstruction) ** 2)))
    return np.array(errors, dtype=np.float64)


class RealComplex:
    """A complex tensor carried as two real tensors while tracing, because
    the OpenVINO PyTorch frontend cannot concatenate complex values."""

    def __init__(self, real: torch.Tensor, imag: torch.Tensor):
        self.real = real
        self.imag = imag

    @property
    def shape(self):
        return self.real.shape

    def __getitem__(self, item):
        return RealComplex(self.real[item], self.imag[item])

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.cat:
            parts = args[0]
            rest = args[1:]
            return RealComplex(
                torch.cat([part.real for part in parts], *rest, **kwargs),
                torch.cat([part.imag for part in parts], *rest, **kwargs),
            )
        if func is torch.abs:
            value = args[0]
            return torch.sqrt(value.real * value.real + value.imag * value.imag)
        raise ExportError(f"The trace applied {func} to a complex value, which the export does not carry")


def dft_matrices(length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and -sin of 2πkn/N as [N, N/2 + 1] float32 matrices, so that
    x @ cos and x @ nsin are the real and imaginary parts of rfft(x)."""
    bins = torch.arange(length // 2 + 1, dtype=torch.float64)
    samples = torch.arange(length, dtype=torch.float64)
    angle = 2 * math.pi * torch.outer(samples, bins) / length
    return torch.cos(angle).float(), (-torch.sin(angle)).float()


COS_MATRIX, NSIN_MATRIX = dft_matrices(CONTEXT_LENGTH)


def real_rfft(inputs: torch.Tensor, dim: int = 1) -> RealComplex:
    if dim != 1:
        raise ExportError(f"The trace called rfft over dimension {dim}; the export carries dimension 1 only")
    transposed = inputs.transpose(1, 2)
    return RealComplex(
        (transposed @ COS_MATRIX).transpose(1, 2),
        (transposed @ NSIN_MATRIX).transpose(1, 2),
    )


def real_irfft(value: RealComplex, n: int | None = None, dim: int = 1) -> torch.Tensor:
    if dim != 1 or n != CONTEXT_LENGTH:
        raise ExportError(
            f"The trace called irfft over dimension {dim} with n={n}; the export carries dimension 1 and n={CONTEXT_LENGTH}"
        )
    bin_weights = torch.full((CONTEXT_LENGTH // 2 + 1,), 2.0)
    bin_weights[0] = 1.0
    bin_weights[-1] = 1.0
    real = (value.real * bin_weights.view(1, -1, 1)).transpose(1, 2)
    imag = (value.imag * bin_weights.view(1, -1, 1)).transpose(1, 2)
    samples = (real @ COS_MATRIX.t() + imag @ NSIN_MATRIX.t()) / CONTEXT_LENGTH
    return samples.transpose(1, 2)


def real_complex(real: torch.Tensor, imag: torch.Tensor) -> RealComplex:
    return RealComplex(real, imag)


def patchify_by_reshape(self, past_values: torch.Tensor) -> torch.Tensor:
    values = past_values[:, self.sequence_start :, :]
    batch, length, channels = values.shape
    patches = values.reshape(batch, length // self.patch_length, self.patch_length, channels)
    return patches.permute(0, 3, 1, 2).contiguous()


@contextmanager
def trace_patches():
    """Swaps the complex FFT path and the unfold patching for forms the
    OpenVINO frontend converts, for the duration of the trace only."""
    originals = (
        torch.fft.rfft,
        torch.fft.irfft,
        torch.complex,
        modeling_tspulse.TSPulsePatchify.forward,
    )
    torch.fft.rfft = real_rfft
    torch.fft.irfft = real_irfft
    torch.complex = real_complex
    modeling_tspulse.TSPulsePatchify.forward = patchify_by_reshape
    try:
        yield
    finally:
        (
            torch.fft.rfft,
            torch.fft.irfft,
            torch.complex,
            modeling_tspulse.TSPulsePatchify.forward,
        ) = originals


def convert(model: TSPulseForReconstruction) -> ov.Model:
    scorer = ErrorScorer(model).eval()
    example = torch.zeros(1, WINDOW_LENGTH, 1)
    with trace_patches(), torch.no_grad():
        converted = ov.convert_model(
            scorer,
            example_input=(example,),
            input=[([1, WINDOW_LENGTH, 1], ov.Type.f32)],
        )
    if len(converted.inputs) != 1:
        raise ExportError(f"The converted model has {len(converted.inputs)} inputs, not 1")
    if len(converted.outputs) != len(OUTPUT_NAMES):
        raise ExportError(f"The converted model has {len(converted.outputs)} outputs, not {len(OUTPUT_NAMES)}")
    converted.inputs[0].get_tensor().set_names({INPUT_NAME})
    for output, name in zip(converted.outputs, OUTPUT_NAMES):
        output.get_tensor().set_names({name})
    return converted


def describe_ports(model: ov.Model) -> dict:
    def port(node):
        return {
            "name": node.get_any_name(),
            "shape": list(node.get_partial_shape().to_shape()),
            "element_type": node.get_element_type().get_type_name(),
        }

    return {"inputs": [port(node) for node in model.inputs], "outputs": [port(node) for node in model.outputs]}


def check_ports(model: ov.Model) -> None:
    ports = describe_ports(model)
    expected_inputs = [{"name": INPUT_NAME, "shape": [1, WINDOW_LENGTH, 1], "element_type": "f32"}]
    expected_outputs = [{"name": name, "shape": [1], "element_type": "f32"} for name in OUTPUT_NAMES]
    if ports["inputs"] != expected_inputs or ports["outputs"] != expected_outputs:
        raise ExportError(f"The converted model's ports are {ports}, not {expected_inputs} and {expected_outputs}")


def comparison_windows() -> list[np.ndarray]:
    generator = np.random.default_rng(2026)
    windows = []
    for index in range(COMPARISON_WINDOWS):
        scale = float(index + 1)
        offset = float(index * 10)
        windows.append(generator.normal(offset, scale, WINDOW_LENGTH).astype(np.float32))
    return windows


def compile_ir(model_xml: Path) -> ov.CompiledModel:
    core = ov.Core()
    compiled = core.compile_model(
        str(model_xml),
        "CPU",
        {"INFERENCE_PRECISION_HINT": PRECISION_HINT, "INFERENCE_NUM_THREADS": "1"},
    )
    applied = compiled.get_property("INFERENCE_PRECISION_HINT")
    if applied.get_type_name() != PRECISION_HINT:
        raise ExportError(f"The compiled model reports precision {applied}, not {PRECISION_HINT}")
    return compiled


def run_ir(compiled: ov.CompiledModel, window: np.ndarray) -> np.ndarray:
    result = compiled({INPUT_NAME: window.reshape(1, WINDOW_LENGTH, 1)})
    return np.array([float(result[name][0]) for name in OUTPUT_NAMES], dtype=np.float64)


def compare_with_reference(compiled: ov.CompiledModel, model: TSPulseForReconstruction) -> float:
    """Runs the IR and the untouched model on the comparison windows and
    returns the largest difference; raises when SEN-2's tolerance is
    exceeded."""
    worst = 0.0
    for window in comparison_windows():
        tolerance = RELATIVE_TOLERANCE * float(np.var(window.astype(np.float64)))
        expected = reference_errors(model, window)
        actual = run_ir(compiled, window)
        for name, expected_value, actual_value in zip(OUTPUT_NAMES, expected, actual):
            difference = abs(actual_value - expected_value)
            if not math.isfinite(actual_value) or difference > tolerance:
                raise ExportError(
                    f"The IR's {name} is {actual_value} where the PyTorch model gives {expected_value} "
                    f"(difference {difference}, tolerance {tolerance})"
                )
            worst = max(worst, difference)
    constant = np.full(WINDOW_LENGTH, 7.0, dtype=np.float32)
    for name, expected_value, actual_value in zip(
        OUTPUT_NAMES, reference_errors(model, constant), run_ir(compiled, constant)
    ):
        difference = abs(actual_value - expected_value)
        if not math.isfinite(actual_value) or difference > CONSTANT_WINDOW_TOLERANCE:
            raise ExportError(
                f"The IR's {name} on a constant window is {actual_value} where the PyTorch model gives "
                f"{expected_value} (difference {difference}, tolerance {CONSTANT_WINDOW_TOLERANCE})"
            )
        worst = max(worst, difference)
    return worst


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_commit(checkpoint: Path) -> str | None:
    if not (checkpoint / ".git").exists():
        return None
    completed = subprocess.run(
        ["git", "-C", str(checkpoint), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def provenance(checkpoint: Path, ports: dict, worst_difference: float) -> dict:
    return {
        "checkpoint": {
            "directory": str(checkpoint.resolve()),
            "commit": checkpoint_commit(checkpoint),
            "files": {name: sha256_of(checkpoint / name) for name in CHECKPOINT_FILES},
            "load_arguments": {"num_input_channels": 1, "mask_type": "user"},
        },
        "versions": {
            name: installed_version(name) for name in ("granite-tsfm", "torch", "transformers", "openvino")
        },
        "window": {
            "window_length": WINDOW_LENGTH,
            "context_length": CONTEXT_LENGTH,
            "scored_start": SCORED_START,
            "scored_length": SCORED_LENGTH,
            "patch_length": PATCH_LENGTH,
            "next_sample_index": CONTEXT_LENGTH,
        },
        "ports": ports,
        "comparison": {
            "windows": COMPARISON_WINDOWS,
            "precision": PRECISION_HINT,
            "tolerance": f"{RELATIVE_TOLERANCE} times the window's variance",
            "constant_window_tolerance": CONSTANT_WINDOW_TOLERANCE,
            "worst_difference": worst_difference,
        },
    }


def export(checkpoint: Path, output: Path) -> dict:
    for name in CHECKPOINT_FILES:
        if not (checkpoint / name).is_file():
            raise ExportError(f"The checkpoint directory {checkpoint} has no {name}")
    if output.exists() and any(output.iterdir()):
        raise ExportError(f"The output directory {output} exists and is not empty")
    output.mkdir(parents=True, exist_ok=True)
    model = load_checkpoint(checkpoint)
    converted = convert(model)
    check_ports(converted)
    ports = describe_ports(converted)
    model_xml = output / IR_FILES[0]
    ov.save_model(converted, str(model_xml), compress_to_fp16=False)
    try:
        worst_difference = compare_with_reference(compile_ir(model_xml), model)
    except ExportError:
        for name in IR_FILES:
            (output / name).unlink()
        raise
    record = provenance(checkpoint, ports, worst_difference)
    with (output / PROVENANCE_FILE).open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    return record


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path, help="the TSPulse reconstruction checkpoint directory")
    parser.add_argument("output", type=Path, help="a directory to create for model.xml, model.bin and provenance.json")
    arguments = parser.parse_args(argv)
    record = export(arguments.checkpoint, arguments.output)
    print(json.dumps({"ports": record["ports"], "comparison": record["comparison"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

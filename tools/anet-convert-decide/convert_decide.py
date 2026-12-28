"""Converts a Hugging Face classifier or encoder to OpenVINO IR or ONNX for the anet decision runtime (specs/0027).

The converted model is checked against the checkpoint in PyTorch on fixed
inputs at f32 before anything is kept, and the output directory carries a
provenance.json with the checkpoint's revision and digests, every package
version and the parity figures, so the signature covers that record.
"""

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import distributions
from pathlib import Path

import anet_checkpoint

# The hub library reads this setting when it is loaded (specs/0189 DVF-4).
anet_checkpoint.switch_hub_off()

import numpy as np
import openvino as ov
import torch
from PIL import Image
from transformers import (
    AutoFeatureExtractor,
    AutoImageProcessor,
    AutoModel,
    AutoModelForAudioClassification,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

TOOL_NAME = "anet-convert-decide"
PRECISION_HINT = "f32"
DEVICE = "CPU"
IR_FILES = ("model.xml", "model.bin")
ONNX_FILE = "model.onnx"
SHAPES_FILE = "shapes.json"
COVERAGE_SHAPES_FILE = "model.shapes.json"
PROVENANCE_FILE = "provenance.json"
CHECKPOINT_CONFIG = "config.json"
DOWNLOAD_METADATA_DIRECTORY = Path(".cache") / "huggingface" / "download"
DIRECTORIES_NOT_IN_CHECKPOINT = (".cache", ".git")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
CACHE_REPOSITORY_PREFIX = "models--"

PARITY_SENTENCES = (
    "The package arrived on time and everything worked on the first try.",
    "I waited two hours and nobody answered the phone.",
    "It is fine, I suppose, though the manual could be clearer.",
    "Absolutely wonderful: quick, quiet and easy to set up!",
    "Numbers like 3.14159, 2026 and 1e-4 should tokenize without surprises.",
    " ".join(
        f"Clause {index} of a long review keeps going so the tokenizer has to truncate it at the declared length."
        for index in range(1, 21)
    ),
)
PARITY_IMAGE_SIZES = ((224, 224), (256, 320), (480, 360), (97, 131))
PARITY_IMAGE_SEED = 2027
PARITY_WAVEFORM_COUNT = 4
PARITY_WAVEFORM_SEED = 2028
PARITY_WAVEFORM_SCALE = 0.1


class ConversionError(Exception):
    """A step of the conversion did not hold; the message names it."""


@dataclass(frozen=True)
class ParityBound:
    absolute: float
    relative: float


TEXT_AND_IMAGE_BOUND = ParityBound(absolute=1e-4, relative=1e-4)
AUDIO_BOUND = ParityBound(absolute=1e-3, relative=1e-3)


@dataclass(frozen=True)
class Task:
    name: str
    model_class: type
    modality: str
    input_names: tuple[str, ...]
    input_element_types: tuple[str, ...]
    output_name: str
    classifies: bool
    bound: ParityBound


TASKS = {
    task.name: task
    for task in (
        Task(
            name="text-classification",
            model_class=AutoModelForSequenceClassification,
            modality="text",
            input_names=("input_ids", "attention_mask"),
            input_element_types=("i64", "i64"),
            output_name="logits",
            classifies=True,
            bound=TEXT_AND_IMAGE_BOUND,
        ),
        Task(
            name="feature-extraction",
            model_class=AutoModel,
            modality="text",
            input_names=("input_ids", "attention_mask"),
            input_element_types=("i64", "i64"),
            output_name="last_hidden_state",
            classifies=False,
            bound=TEXT_AND_IMAGE_BOUND,
        ),
        Task(
            name="image-classification",
            model_class=AutoModelForImageClassification,
            modality="image",
            input_names=("pixel_values",),
            input_element_types=("f32",),
            output_name="logits",
            classifies=True,
            bound=TEXT_AND_IMAGE_BOUND,
        ),
        Task(
            name="audio-classification",
            model_class=AutoModelForAudioClassification,
            modality="audio",
            input_names=("input_values",),
            input_element_types=("f32",),
            output_name="logits",
            classifies=True,
            bound=AUDIO_BOUND,
        ),
    )
}
FORMATS = ("ir", "onnx")


@dataclass(frozen=True)
class SigningRequest:
    anet_sign: Path
    key: Path
    role: str
    version: int


class TextTaskModel(torch.nn.Module):
    """Takes token ids and their mask by name and returns one plain tensor,
    so the converted model's ports have stable names."""

    def __init__(self, model: torch.nn.Module, output_name: str):
        super().__init__()
        self.model = model
        self.output_name = output_name

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return getattr(outputs, self.output_name)


class ImageTaskModel(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, output_name: str):
        super().__init__()
        self.model = model
        self.output_name = output_name

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.model(pixel_values=pixel_values, return_dict=True)
        return getattr(outputs, self.output_name)


class AudioTaskModel(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, output_name: str):
        super().__init__()
        self.model = model
        self.output_name = output_name

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_values=input_values, return_dict=True)
        return getattr(outputs, self.output_name)


TASK_MODEL_CLASSES = {"text": TextTaskModel, "image": ImageTaskModel, "audio": AudioTaskModel}


def task_model(task: Task, model: torch.nn.Module) -> torch.nn.Module:
    return TASK_MODEL_CLASSES[task.modality](model, task.output_name).eval()


def parse_shape(text: str) -> tuple[str, list[int]]:
    name, separator, dimensions = text.partition("=")
    if not separator or not name or not dimensions:
        raise ConversionError(f"--shape {text!r} is not of the form name=d1,d2,...")
    shape = []
    for dimension in dimensions.split(","):
        if not dimension.isdigit() or int(dimension) < 1:
            raise ConversionError(f"--shape {text!r} has {dimension!r}, which is not a positive whole number")
        shape.append(int(dimension))
    return name, shape


def declared_shapes(task: Task, shape_arguments: list[str]) -> dict[str, list[int]]:
    shapes: dict[str, list[int]] = {}
    for text in shape_arguments:
        name, shape = parse_shape(text)
        if name in shapes:
            raise ConversionError(f"--shape declares {name} twice")
        shapes[name] = shape
    missing = [name for name in task.input_names if name not in shapes]
    unknown = [name for name in shapes if name not in task.input_names]
    if missing or unknown:
        raise ConversionError(
            f"The task {task.name} takes the inputs {list(task.input_names)}; "
            f"--shape is missing {missing} and declares unknown {unknown}"
        )
    ordered = {name: shapes[name] for name in task.input_names}
    allowed_ranks = {"text": (2,), "image": (4,), "audio": (2, 3)}
    for name, shape in ordered.items():
        if len(shape) not in allowed_ranks[task.modality]:
            raise ConversionError(
                f"{name} is declared as {shape}; the {task.modality} task takes "
                f"{' or '.join(map(str, allowed_ranks[task.modality]))} dimensions"
            )
    if task.modality == "text" and ordered["input_ids"] != ordered["attention_mask"]:
        raise ConversionError(
            f"input_ids is declared as {ordered['input_ids']} and attention_mask as {ordered['attention_mask']}; they must match"
        )
    if task.modality == "image" and ordered["pixel_values"][1] != 3:
        raise ConversionError(f"pixel_values is declared with {ordered['pixel_values'][1]} channels; the images are RGB")
    return ordered


def load_model(checkpoint: Path, task: Task) -> torch.nn.Module:
    if not (checkpoint / CHECKPOINT_CONFIG).is_file():
        raise ConversionError(f"The checkpoint directory {checkpoint} has no {CHECKPOINT_CONFIG}")
    try:
        anet_checkpoint.refuse_unsafe_checkpoint(checkpoint)
    except anet_checkpoint.UnsafeCheckpointError as error:
        raise ConversionError(str(error)) from error
    model = task.model_class.from_pretrained(str(checkpoint), dtype=torch.float32, local_files_only=True)
    return model.eval()


def text_samples(checkpoint: Path, sequence_length: int) -> dict[str, np.ndarray]:
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    encoded = tokenizer(
        list(PARITY_SENTENCES),
        padding="max_length",
        truncation=True,
        max_length=sequence_length,
        return_tensors="np",
    )
    return {name: np.asarray(encoded[name], dtype=np.int64) for name in ("input_ids", "attention_mask")}


def image_samples(checkpoint: Path) -> dict[str, np.ndarray]:
    processor = AutoImageProcessor.from_pretrained(str(checkpoint), backend="pil", local_files_only=True)
    generator = np.random.default_rng(PARITY_IMAGE_SEED)
    images = [
        Image.fromarray(generator.integers(0, 256, size=(height, width, 3), dtype=np.uint8), mode="RGB")
        for height, width in PARITY_IMAGE_SIZES
    ]
    processed = processor(images=images, return_tensors="np")
    return {"pixel_values": np.asarray(processed["pixel_values"], dtype=np.float32)}


def audio_samples(checkpoint: Path, input_values_shape: list[int]) -> dict[str, np.ndarray]:
    """Seeded waveforms through the checkpoint's feature extractor. A
    [batch, samples] input is the waveform itself, so the waveforms have the
    declared length; a [batch, frames, bins] input is a spectrogram the
    extractor pads or cuts to its own length, so the waveforms last one
    second at its sampling rate."""
    feature_extractor = AutoFeatureExtractor.from_pretrained(str(checkpoint), local_files_only=True)
    if len(input_values_shape) == 2:
        waveform_length = input_values_shape[1]
    else:
        waveform_length = int(feature_extractor.sampling_rate)
    generator = np.random.default_rng(PARITY_WAVEFORM_SEED)
    waveforms = [
        (generator.standard_normal(waveform_length) * PARITY_WAVEFORM_SCALE).astype(np.float32)
        for _ in range(PARITY_WAVEFORM_COUNT)
    ]
    extracted = feature_extractor(
        waveforms, sampling_rate=feature_extractor.sampling_rate, return_tensors="np"
    )
    return {"input_values": np.asarray(extracted["input_values"], dtype=np.float32)}


def parity_samples(checkpoint: Path, task: Task, shapes: dict[str, list[int]]) -> dict[str, np.ndarray]:
    """One row per fixed input, every row already at the declared shape
    without its batch dimension."""
    if task.modality == "text":
        samples = text_samples(checkpoint, shapes["input_ids"][1])
    elif task.modality == "image":
        samples = image_samples(checkpoint)
    else:
        samples = audio_samples(checkpoint, shapes["input_values"])
    for name, values in samples.items():
        expected_row = shapes[name][1:]
        if list(values.shape[1:]) != expected_row:
            raise ConversionError(
                f"The checkpoint's preprocessing gives {name} rows of shape {list(values.shape[1:])}, "
                f"but {name} is declared as {shapes[name]}"
            )
    return samples


def parity_batches(samples: dict[str, np.ndarray], batch_size: int) -> list[dict[str, np.ndarray]]:
    """Batch i holds rows i, i+1, ... (wrapping), so every fixed input leads
    one batch whatever the declared batch size."""
    sample_count = next(iter(samples.values())).shape[0]
    batches = []
    for first in range(sample_count):
        rows = [(first + offset) % sample_count for offset in range(batch_size)]
        batches.append({name: np.ascontiguousarray(values[rows]) for name, values in samples.items()})
    return batches


def torch_inputs(batch: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {name: torch.from_numpy(values) for name, values in batch.items()}


def run_torch(model: torch.nn.Module, batch: dict[str, np.ndarray]) -> np.ndarray:
    with torch.no_grad():
        output = model(**torch_inputs(batch))
    if output.dtype != torch.float32:
        raise ConversionError(f"The PyTorch model returned {output.dtype}, not float32")
    return output.numpy()


def convert_to_openvino(wrapped: torch.nn.Module, example: dict[str, np.ndarray], conversion_path: str) -> ov.Model:
    with torch.no_grad():
        return ov.convert_model(
            wrapped,
            example_input=torch_inputs(example),
            dynamo=conversion_path == "dynamo",
        )


def convert_with_trace_then_dynamo(
    wrapped: torch.nn.Module, example: dict[str, np.ndarray]
) -> tuple[ov.Model, str, str | None]:
    """Converts with torch.jit.trace; a model that does not trace is said so
    on stderr and converted with torch.export (spec 0027, risk 2), and the
    trace's failure is kept for the provenance record."""
    try:
        return convert_to_openvino(wrapped, example, "trace"), "trace", None
    except Exception as trace_error:
        trace_failure = f"{type(trace_error).__name__}: {trace_error}"
        print(f"Tracing failed, converting with dynamo=True instead: {trace_failure}", file=sys.stderr)
        try:
            return convert_to_openvino(wrapped, example, "dynamo"), "dynamo", trace_failure
        except Exception as dynamo_error:
            raise ConversionError(
                f"Neither conversion path worked. Trace: {trace_failure}. "
                f"Dynamo: {type(dynamo_error).__name__}: {dynamo_error}"
            ) from dynamo_error


def describe_ports(model: ov.Model) -> dict:
    def port(node) -> dict:
        partial_shape = node.get_partial_shape()
        if not partial_shape.is_static:
            raise ConversionError(f"The port {node.get_any_name()} still has the dynamic shape {partial_shape}")
        return {
            "name": node.get_any_name(),
            "shape": list(partial_shape.to_shape()),
            "element_type": node.get_element_type().get_type_name(),
        }

    return {"inputs": [port(node) for node in model.inputs], "outputs": [port(node) for node in model.outputs]}


def check_ports(model: ov.Model, task: Task, shapes: dict[str, list[int]], output_shape: list[int]) -> dict:
    ports = describe_ports(model)
    expected_inputs = [
        {"name": name, "shape": shapes[name], "element_type": element_type}
        for name, element_type in zip(task.input_names, task.input_element_types)
    ]
    expected_outputs = [{"name": task.output_name, "shape": output_shape, "element_type": "f32"}]
    inputs_by_name = sorted(ports["inputs"], key=lambda port: port["name"])
    if inputs_by_name != sorted(expected_inputs, key=lambda port: port["name"]):
        raise ConversionError(f"The converted model's inputs are {ports['inputs']}, not {expected_inputs}")
    if ports["outputs"] != expected_outputs:
        raise ConversionError(f"The converted model's outputs are {ports['outputs']}, not {expected_outputs}")
    return ports


def write_ir(
    wrapped: torch.nn.Module,
    task: Task,
    shapes: dict[str, list[int]],
    example: dict[str, np.ndarray],
    output_shape: list[int],
    output: Path,
) -> tuple[dict, str, str | None]:
    converted, conversion_path, trace_failure = convert_with_trace_then_dynamo(wrapped, example)
    input_names = {port.get_any_name() for port in converted.inputs}
    if input_names != set(task.input_names):
        raise ConversionError(f"The converted model's inputs are named {sorted(input_names)}, not {list(task.input_names)}")
    converted.reshape({name: ov.PartialShape(shape) for name, shape in shapes.items()})
    if len(converted.outputs) != 1:
        raise ConversionError(f"The converted model has {len(converted.outputs)} outputs, not 1")
    converted.outputs[0].get_tensor().set_names({task.output_name})
    ports = check_ports(converted, task, shapes, output_shape)
    ov.save_model(converted, str(output / IR_FILES[0]), compress_to_fp16=False)
    return ports, f"openvino.convert_model {conversion_path}", trace_failure


def require_only(output: Path, expected_files: set[str]) -> None:
    present = {path.name for path in output.iterdir()}
    if present != expected_files:
        raise ConversionError(
            f"The output directory {output} holds {sorted(present)}, not only {sorted(expected_files)}; "
            "a second file means the export wrote external data"
        )


def write_onnx(
    wrapped: torch.nn.Module,
    task: Task,
    shapes: dict[str, list[int]],
    example: dict[str, np.ndarray],
    output_shape: list[int],
    output: Path,
) -> tuple[dict, str, None]:
    with torch.no_grad():
        torch.onnx.export(
            wrapped,
            kwargs=torch_inputs(example),
            f=str(output / ONNX_FILE),
            dynamo=True,
            external_data=False,
            input_names=list(task.input_names),
            output_names=[task.output_name],
        )
    require_only(output, {ONNX_FILE})
    ports = check_ports(ov.Core().read_model(str(output / ONNX_FILE)), task, shapes, output_shape)
    return ports, "torch.onnx.export dynamo", None


def entry_file(model_format: str) -> str:
    return IR_FILES[0] if model_format == "ir" else ONNX_FILE


def compile_for_parity(model_path: Path) -> ov.CompiledModel:
    """Reads IR or ONNX through OpenVINO's own readers, the ones the engine
    uses, and compiles on the CPU at f32 so the plugin cannot pick bf16 or
    f16 on hardware that has them."""
    compiled = ov.Core().compile_model(str(model_path), DEVICE, {"INFERENCE_PRECISION_HINT": PRECISION_HINT})
    applied = compiled.get_property("INFERENCE_PRECISION_HINT")
    if applied.get_type_name() != PRECISION_HINT:
        raise ConversionError(f"The compiled model reports precision {applied}, not {PRECISION_HINT}")
    return compiled


def check_parity(
    compiled: ov.CompiledModel,
    reference: torch.nn.Module,
    task: Task,
    batches: list[dict[str, np.ndarray]],
) -> dict:
    """Runs every batch through OpenVINO and through the PyTorch reference;
    raises naming the output, the input index and the worst difference when
    the bound or the predicted class does not hold."""
    bound = task.bound
    if not batches:
        raise ConversionError("Parity requires at least one input batch")
    worst_difference = 0.0
    worst_bound_fraction = 0.0
    worst_input_index = 0
    agreeing_predictions = 0
    compared_predictions = 0
    for input_index, batch in enumerate(batches):
        expected = run_torch(reference, batch).astype(np.float64)
        if expected.size == 0 or not np.all(np.isfinite(expected)):
            raise ConversionError(f"The PyTorch {task.output_name} on input {input_index} must be nonempty and finite")
        actual = np.asarray(compiled(batch)[task.output_name], dtype=np.float64)
        if actual.shape != expected.shape:
            raise ConversionError(
                f"The converted {task.output_name} on input {input_index} has shape {list(actual.shape)}, "
                f"PyTorch gives {list(expected.shape)}"
            )
        if not np.all(np.isfinite(actual)):
            raise ConversionError(f"The converted {task.output_name} on input {input_index} is not finite")
        difference = np.abs(actual - expected)
        allowed = bound.absolute + bound.relative * np.abs(expected)
        batch_worst_difference = float(difference.max())
        batch_worst_fraction = float((difference / allowed).max())
        if batch_worst_fraction > 1.0:
            position = np.unravel_index(int(np.argmax(difference / allowed)), difference.shape)
            raise ConversionError(
                f"The converted {task.output_name} on input {input_index} differs from PyTorch by "
                f"{float(difference[position])} at {list(map(int, position))} (converted {float(actual[position])}, "
                f"PyTorch {float(expected[position])}, allowed {float(allowed[position])}); "
                f"worst difference on this input {batch_worst_difference}"
            )
        if batch_worst_difference > worst_difference:
            worst_input_index = input_index
        worst_difference = max(worst_difference, batch_worst_difference)
        worst_bound_fraction = max(worst_bound_fraction, batch_worst_fraction)
        if task.classifies:
            expected_classes = expected.argmax(axis=-1)
            actual_classes = actual.argmax(axis=-1)
            if not np.array_equal(expected_classes, actual_classes):
                raise ConversionError(
                    f"The converted {task.output_name} on input {input_index} predicts classes "
                    f"{actual_classes.tolist()} where PyTorch predicts {expected_classes.tolist()} "
                    f"(worst difference {batch_worst_difference})"
                )
            agreeing_predictions += int(expected_classes.size)
            compared_predictions += int(expected_classes.size)
    return {
        "device": DEVICE,
        "precision": PRECISION_HINT,
        "inputs": len(batches),
        "bound": {"absolute": bound.absolute, "relative": bound.relative, "rule": "abs(diff) <= absolute + relative * abs(pytorch)"},
        "outputs": {
            task.output_name: {
                "worst_absolute_difference": worst_difference,
                "worst_fraction_of_bound": worst_bound_fraction,
                "worst_input_index": worst_input_index,
            }
        },
        "predicted_class_agreement": (
            {"agreeing": agreeing_predictions, "compared": compared_predictions} if task.classifies else None
        ),
    }


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_files(checkpoint: Path) -> dict[str, str]:
    digests = {}
    for path in sorted(checkpoint.rglob("*")):
        relative = path.relative_to(checkpoint)
        if relative.parts[0] in DIRECTORIES_NOT_IN_CHECKPOINT or not path.is_file():
            continue
        digests[relative.as_posix()] = sha256_of(path)
    return digests


def snapshot_source(checkpoint: Path) -> tuple[str | None, str | None]:
    """The repository and commit of a Hugging Face cache snapshot
    (`models--org--name/snapshots/<commit>`), or none for another path."""
    resolved = checkpoint.resolve()
    if resolved.parent.name != "snapshots" or not COMMIT_PATTERN.match(resolved.name):
        return None, None
    cache_name = resolved.parent.parent.name
    if not cache_name.startswith(CACHE_REPOSITORY_PREFIX):
        raise ConversionError(f"The snapshot {resolved} is not inside a models--<org>--<name> cache directory")
    return cache_name.removeprefix(CACHE_REPOSITORY_PREFIX).replace("--", "/"), resolved.name


def download_metadata_commit(checkpoint: Path, file_digests: dict[str, str]) -> str | None:
    """The commit a `local_dir` download recorded per file. Every metadata
    file must name the same commit, and where its etag is a SHA-256 (LFS
    files) the file on disk must still have that digest."""
    metadata_root = checkpoint / DOWNLOAD_METADATA_DIRECTORY
    if not metadata_root.is_dir():
        return None
    commits = set()
    recorded = set()
    for metadata in sorted(metadata_root.rglob("*.metadata")):
        lines = metadata.read_text(encoding="utf-8").splitlines()
        if len(lines) < 2 or not COMMIT_PATTERN.match(lines[0]):
            raise ConversionError(f"The download metadata {metadata} does not start with a commit hash and an etag")
        commits.add(lines[0])
        relative = metadata.relative_to(metadata_root).as_posix().removesuffix(".metadata")
        etag = lines[1]
        if relative not in file_digests:
            raise ConversionError(f"{metadata} records {relative}, which the checkpoint does not hold")
        if SHA256_PATTERN.fullmatch(etag):
            actual = file_digests[relative]
        elif COMMIT_PATTERN.fullmatch(etag):
            file_path = checkpoint / relative
            digest = hashlib.sha1(f"blob {file_path.stat().st_size}\0".encode())
            with file_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            actual = digest.hexdigest()
        else:
            raise ConversionError(f"{metadata} records the etag {etag!r}, neither a SHA-256 nor a git hash")
        if actual != etag:
            raise ConversionError(
                f"The checkpoint file {relative} no longer matches its download record "
                f"({actual}, recorded {etag})"
            )
        recorded.add(relative)
    unrecorded = sorted(set(file_digests) - recorded)
    if unrecorded:
        raise ConversionError(
            f"{unrecorded[0]} (and {len(unrecorded) - 1} more) has no download record in {metadata_root}"
        )
    if len(commits) > 1:
        raise ConversionError(f"The download metadata of {checkpoint} names several commits: {sorted(commits)}")
    return commits.pop() if commits else None


def checkpoint_source(checkpoint: Path, file_digests: dict[str, str]) -> dict:
    repository, snapshot_commit = snapshot_source(checkpoint)
    metadata_commit = download_metadata_commit(checkpoint, file_digests)
    if snapshot_commit is not None and metadata_commit is not None and snapshot_commit != metadata_commit:
        raise ConversionError(
            f"The snapshot path names commit {snapshot_commit}, the download metadata {metadata_commit}"
        )
    if snapshot_commit is not None:
        commit_source = "snapshot path"
    elif metadata_commit is not None:
        commit_source = "download metadata"
    else:
        commit_source = None
    return {
        "directory": str(checkpoint.resolve()),
        "repository": repository,
        "commit": snapshot_commit or metadata_commit,
        "commit_source": commit_source,
        "files": file_digests,
    }


def provenance(
    checkpoint_record: dict,
    task: Task,
    model_format: str,
    conversion_path: str,
    trace_failure: str | None,
    attention_implementation: str | None,
    shapes: dict[str, list[int]],
    ports: dict,
    parity: dict,
) -> dict:
    return {
        "tool": TOOL_NAME,
        "python": platform.python_version(),
        "versions": {
            distribution.metadata["Name"]: distribution.version
            for distribution in sorted(distributions(), key=lambda item: item.metadata["Name"].lower())
        },
        "checkpoint": checkpoint_record,
        "task": task.name,
        "format": model_format,
        "entry": entry_file(model_format),
        "conversion_path": conversion_path,
        "trace_failure": trace_failure,
        "attention_implementation": attention_implementation,
        "declared_shapes": shapes,
        "ports": ports,
        "parity": parity,
    }


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


@contextmanager
def output_removed_on_failure(output: Path) -> Iterator[None]:
    """Creates the output directory and removes it with everything in it
    when any later step raises, so a failed conversion leaves nothing that
    could be signed or loaded."""
    if output.exists():
        raise ConversionError(f"The output directory {output} already exists")
    output.mkdir(parents=True)
    try:
        yield
    except BaseException:
        shutil.rmtree(output)
        raise


def write_model(
    wrapped: torch.nn.Module,
    task: Task,
    model_format: str,
    shapes: dict[str, list[int]],
    example: dict[str, np.ndarray],
    output: Path,
) -> tuple[dict, str, str | None]:
    output_shape = list(run_torch(wrapped, example).shape)
    writer = write_ir if model_format == "ir" else write_onnx
    return writer(wrapped, task, shapes, example, output_shape, output)


def sign(output: Path, model_format: str, request: SigningRequest) -> None:
    subprocess.run(
        [
            str(request.anet_sign),
            "bundle",
            str(output),
            "--role",
            request.role,
            "--kind",
            "base",
            "--version",
            str(request.version),
            "--entry",
            entry_file(model_format),
            "--key",
            str(request.key),
        ],
        check=True,
    )


def convert(
    checkpoint: Path,
    output: Path,
    task: Task,
    model_format: str,
    shapes: dict[str, list[int]],
    signing: SigningRequest | None,
) -> dict:
    model = load_model(checkpoint, task)
    wrapped = task_model(task, model)
    batches = parity_batches(parity_samples(checkpoint, task, shapes), next(iter(shapes.values()))[0])
    file_digests = checkpoint_files(checkpoint)
    checkpoint_record = checkpoint_source(checkpoint, file_digests)
    with output_removed_on_failure(output):
        ports, conversion_path, trace_failure = write_model(wrapped, task, model_format, shapes, batches[0], output)
        parity = check_parity(compile_for_parity(output / entry_file(model_format)), wrapped, task, batches)
        write_json(output / SHAPES_FILE, shapes)
        write_json(output / COVERAGE_SHAPES_FILE, shapes)
        record = provenance(
            checkpoint_record,
            task,
            model_format,
            conversion_path,
            trace_failure,
            getattr(model.config, "_attn_implementation", None),
            shapes,
            ports,
            parity,
        )
        write_json(output / PROVENANCE_FILE, record)
        if signing is not None:
            sign(output, model_format, signing)
    return record


def signing_request(arguments: argparse.Namespace) -> SigningRequest | None:
    signing_options = {
        "--anet-sign": arguments.anet_sign,
        "--key": arguments.key,
        "--role": arguments.role,
        "--version": arguments.version,
    }
    if not arguments.sign:
        given = [flag for flag, value in signing_options.items() if value is not None]
        if given:
            raise ConversionError(f"{given} only apply with --sign")
        return None
    missing = [flag for flag, value in signing_options.items() if value is None]
    if missing:
        raise ConversionError(f"--sign needs {missing}")
    for flag in ("--anet-sign", "--key"):
        if not signing_options[flag].is_file():
            raise ConversionError(f"{flag} {signing_options[flag]} is not a file")
    if arguments.version < 0:
        raise ConversionError(f"--version {arguments.version} is negative")
    return SigningRequest(
        anet_sign=arguments.anet_sign, key=arguments.key, role=arguments.role, version=arguments.version
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    convert_parser = commands.add_parser("convert", help="convert one checkpoint, check parity, write provenance")
    convert_parser.add_argument("checkpoint", type=Path, help="the Hugging Face checkpoint directory")
    convert_parser.add_argument("output", type=Path, help="a new directory for the model, shapes and provenance")
    convert_parser.add_argument("--task", required=True, choices=sorted(TASKS))
    convert_parser.add_argument("--format", required=True, choices=FORMATS, dest="model_format")
    convert_parser.add_argument(
        "--shape", required=True, action="append", metavar="NAME=D1,D2,...", help="the static shape of one input"
    )
    convert_parser.add_argument("--sign", action="store_true", help="sign the output with anet-sign after parity passed")
    convert_parser.add_argument("--anet-sign", type=Path, help="the anet-sign binary")
    convert_parser.add_argument("--key", type=Path, help="the signing key file")
    convert_parser.add_argument("--role", help="the bundle's role")
    convert_parser.add_argument("--version", type=int, help="the bundle's version")
    arguments = parser.parse_args(argv)

    task = TASKS[arguments.task]
    shapes = declared_shapes(task, arguments.shape)
    signing = signing_request(arguments)
    record = convert(arguments.checkpoint, arguments.output, task, arguments.model_format, shapes, signing)
    print(
        json.dumps(
            {
                "conversion_path": record["conversion_path"],
                "ports": record["ports"],
                "parity": record["parity"],
                "signed": signing is not None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Tests for the decision-model conversion tool (specs/0027 CNV-6, CNV-7,
CNV-10). They need ANET_TEST_DISTILBERT_CHECKPOINT set to the
distilbert-base-uncased-finetuned-sst-2-english checkpoint directory."""

import copy
import base64
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import numpy as np
import torch
from torch.onnx._internal.exporter import _onnx_program

import convert_decide as tool

from huggingface_hub import constants as hub_settings

CHECKPOINT_VARIABLE = "ANET_TEST_DISTILBERT_CHECKPOINT"
TASK = tool.TASKS["text-classification"]
SHAPES = {"input_ids": [1, 128], "attention_mask": [1, 128]}


def checkpoint_directory() -> Path:
    value = os.environ.get(CHECKPOINT_VARIABLE)
    if value is None:
        pytest.fail(f"Set {CHECKPOINT_VARIABLE} to the distilbert-base-uncased-finetuned-sst-2-english checkpoint")
    return Path(value)


@pytest.fixture(scope="module")
def model():
    return tool.load_model(checkpoint_directory(), TASK)


@pytest.fixture(scope="module")
def batches():
    return tool.parity_batches(tool.parity_samples(checkpoint_directory(), TASK, SHAPES), 1)


def test_parity_passes_on_the_untouched_model(model, batches, tmp_path):
    output = tmp_path / "out"
    wrapped = tool.task_model(TASK, model)
    with tool.output_removed_on_failure(output):
        tool.write_model(wrapped, TASK, "ir", SHAPES, batches[0], output)
        parity = tool.check_parity(tool.compile_for_parity(output / "model.xml"), wrapped, TASK, batches)
    assert sorted(path.name for path in output.iterdir()) == sorted(tool.IR_FILES)
    assert parity["outputs"]["logits"]["worst_fraction_of_bound"] <= 1.0
    assert parity["predicted_class_agreement"] == {"agreeing": len(batches), "compared": len(batches)}


def test_parity_fails_on_a_perturbed_classifier_and_removes_the_output(model, batches, tmp_path):
    output = tmp_path / "out"
    perturbed = copy.deepcopy(model)
    with torch.no_grad():
        perturbed.classifier.bias[0] += 0.5
    with pytest.raises(tool.ConversionError, match="differs from PyTorch"):
        with tool.output_removed_on_failure(output):
            tool.write_model(tool.task_model(TASK, model), TASK, "ir", SHAPES, batches[0], output)
            tool.check_parity(
                tool.compile_for_parity(output / "model.xml"), tool.task_model(TASK, perturbed), TASK, batches
            )
    assert not output.exists()


def test_onnx_export_with_external_data_is_refused_and_removed(model, batches, tmp_path, monkeypatch):
    # The exporter forces external data above this initializer size; at
    # zero it writes model.onnx.data beside model.onnx for any model.
    monkeypatch.setattr(_onnx_program, "_LARGE_MODEL_THRESHOLD", 0)
    output = tmp_path / "out"
    with pytest.raises(tool.ConversionError, match="external data"):
        with tool.output_removed_on_failure(output):
            tool.write_model(tool.task_model(TASK, model), TASK, "onnx", SHAPES, batches[0], output)
    assert not output.exists()


@pytest.fixture(scope="module")
def compiled(model, batches, tmp_path_factory):
    output = tmp_path_factory.mktemp("finite-parity")
    tool.write_model(tool.task_model(TASK, model), TASK, "ir", SHAPES, batches[0], output)
    return tool.compile_for_parity(output / "model.xml")


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_reference_is_refused(model, batches, compiled, invalid):
    perturbed = copy.deepcopy(model)
    with torch.no_grad():
        perturbed.classifier.bias[0] = invalid
    with pytest.raises(tool.ConversionError, match="PyTorch logits.*nonempty and finite"):
        tool.check_parity(compiled, tool.task_model(TASK, perturbed), TASK, batches)


def test_parity_requires_observations(model, compiled):
    with pytest.raises(tool.ConversionError, match="at least one input batch"):
        tool.check_parity(compiled, tool.task_model(TASK, model), TASK, [])


def test_json_refuses_nonfinite_evidence(tmp_path):
    with pytest.raises(ValueError, match="JSON compliant"):
        tool.write_json(tmp_path / "provenance.json", {"parity": np.nan})


def write_checkpoint_with_records(checkpoint):
    checkpoint.mkdir()
    metadata = checkpoint / tool.DOWNLOAD_METADATA_DIRECTORY
    metadata.mkdir(parents=True)
    for name, content in (("config.json", b"{}"), ("model.safetensors", b"weights")):
        (checkpoint / name).write_bytes(content)
        digest = (
            hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
            if name == "config.json"
            else hashlib.sha256(content).hexdigest()
        )
        (metadata / f"{name}.metadata").write_text(f"{'a' * 40}\n{digest}\n0\n", encoding="utf-8")
    return metadata


def test_download_records_verify_every_checkpoint_file(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    write_checkpoint_with_records(checkpoint)
    record = tool.checkpoint_source(checkpoint, tool.checkpoint_files(checkpoint))
    assert record["commit"] == "a" * 40
    assert record["commit_source"] == "download metadata"
    (checkpoint / "config.json").write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(tool.ConversionError, match="config.json no longer matches"):
        tool.checkpoint_source(checkpoint, tool.checkpoint_files(checkpoint))


@pytest.mark.parametrize("change", ["unrecorded", "missing", "invalid-etag", "mixed-commits"])
def test_incomplete_or_inconsistent_download_records_are_refused(tmp_path, change):
    checkpoint = tmp_path / "checkpoint"
    metadata = write_checkpoint_with_records(checkpoint)
    if change == "unrecorded":
        (metadata / "config.json.metadata").unlink()
        message = "config.json.*has no download record"
    elif change == "missing":
        (checkpoint / "config.json").unlink()
        message = "records config.json, which the checkpoint does not hold"
    elif change == "invalid-etag":
        (metadata / "config.json.metadata").write_text(f"{'a' * 40}\ninvalid\n0\n", encoding="utf-8")
        message = "neither a SHA-256 nor a git hash"
    else:
        path = metadata / "config.json.metadata"
        path.write_text(path.read_text(encoding="utf-8").replace("a" * 40, "b" * 40), encoding="utf-8")
        message = "several commits"
    with pytest.raises(tool.ConversionError, match=message):
        tool.checkpoint_source(checkpoint, tool.checkpoint_files(checkpoint))


@pytest.fixture(scope="module")
def signing(tmp_path_factory):
    value = os.environ.get("ANET_TEST_ANET_SIGN")
    if value is None:
        pytest.fail("Set ANET_TEST_ANET_SIGN to the anet-sign binary")
    binary = Path(value)
    directory = tmp_path_factory.mktemp("signing") / "key"
    subprocess.run([str(binary), "keygen", str(directory)], check=True, capture_output=True)
    return tool.SigningRequest(binary, directory / "signing-key.json", "text-quality", 1)


def test_conversion_signs_model_shapes_and_complete_provenance(tmp_path, signing):
    output = tmp_path / "signed"
    record = tool.convert(checkpoint_directory(), output, TASK, "ir", SHAPES, signing)
    envelope = json.loads((output / "bundle.dsse.json").read_text(encoding="utf-8"))
    manifest = json.loads(base64.b64decode(envelope["payload"]))
    assert len(envelope["signatures"]) == 2
    assert {entry["name"] for entry in manifest["files"]} == {
        *tool.IR_FILES, tool.SHAPES_FILE, tool.COVERAGE_SHAPES_FILE, tool.PROVENANCE_FILE
    }
    for entry in manifest["files"]:
        assert entry["sha256"] == tool.sha256_of(output / entry["name"])
    assert record["checkpoint"]["commit"] is not None
    # The package metadata, which the tool records, not `torch.__version__`:
    # the CPU wheels for Windows and Linux report "2.11.0+cpu" there.
    assert record["versions"]["torch"] == importlib.metadata.version("torch")
    assert "sympy" in record["versions"]
    assert record["parity"]["outputs"]["logits"]["worst_fraction_of_bound"] <= 1.0


def test_nonfinite_reference_removes_conversion_before_signing(tmp_path, signing, monkeypatch):
    original_parity = tool.check_parity
    original_sign = tool.sign
    signed = []

    def perturbed_parity(compiled, reference, task, batches):
        with torch.no_grad():
            reference.model.classifier.bias[0] = float("nan")
        return original_parity(compiled, reference, task, batches)

    def observed_sign(output, model_format, request):
        signed.append(output)
        original_sign(output, model_format, request)

    monkeypatch.setattr(tool, "check_parity", perturbed_parity)
    monkeypatch.setattr(tool, "sign", observed_sign)
    output = tmp_path / "invalid"
    with pytest.raises(tool.ConversionError, match="PyTorch logits.*nonempty and finite"):
        tool.convert(checkpoint_directory(), output, TASK, "ir", SHAPES, signing)
    assert not output.exists()
    assert signed == []


def test_a_checkpoint_that_names_code_is_refused_by_the_command(tmp_path):
    """specs/0189 DVF-2, DVF-4."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"configuration_files": ["config.4.0.0.json"]}', encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"")
    completed = subprocess.run(
        [sys.executable, tool.__file__, "convert", checkpoint, tmp_path / "output", "--task", "feature-extraction",
         "--format", "ir", "--shape", "input_ids=1,8", "--shape", "attention_mask=1,8"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "other configuration files" in completed.stderr
    assert hub_settings.HF_HUB_OFFLINE

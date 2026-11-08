"""Tests for the decision-model conversion tool (specs/0027 CNV-6, CNV-7,
CNV-10). They need ANET_TEST_DISTILBERT_CHECKPOINT set to the
distilbert-base-uncased-finetuned-sst-2-english checkpoint directory."""

import copy
import os
from pathlib import Path

import pytest
import torch
from torch.onnx._internal.exporter import _onnx_program

import convert_decide as tool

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

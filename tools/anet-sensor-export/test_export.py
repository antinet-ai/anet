"""Tests for the export tool (specs/0013 SEN-2). They need
ANET_TEST_TSPULSE_CHECKPOINT set to the checkpoint directory."""

import copy
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import openvino as ov
import pytest
import torch

import export_sensor_model as tool

from huggingface_hub import constants as hub_settings

CHECKPOINT_VARIABLE = "ANET_TEST_TSPULSE_CHECKPOINT"


def checkpoint_directory() -> Path:
    value = os.environ.get(CHECKPOINT_VARIABLE)
    if value is None:
        pytest.fail(f"Set {CHECKPOINT_VARIABLE} to the TSPulse checkpoint directory")
    return Path(value)


@pytest.fixture(scope="module")
def model():
    return tool.load_checkpoint(checkpoint_directory())


@pytest.fixture(scope="module")
def compiled(model, tmp_path_factory):
    output = tmp_path_factory.mktemp("export")
    converted = tool.convert(model)
    tool.check_ports(converted)
    model_xml = output / tool.IR_FILES[0]
    ov.save_model(converted, str(model_xml), compress_to_fp16=False)
    return tool.compile_ir(model_xml)


def test_dft_stand_ins_match_torch_fft():
    generator = torch.Generator().manual_seed(7)
    values = torch.randn(3, tool.CONTEXT_LENGTH, 2, generator=generator) * 5 + 3
    expected = torch.fft.rfft(values, dim=1)
    actual = tool.real_rfft(values, dim=1)
    assert torch.allclose(actual.real, expected.real, atol=1e-3, rtol=1e-5)
    assert torch.allclose(actual.imag, expected.imag, atol=1e-3, rtol=1e-5)
    inverted = tool.real_irfft(tool.RealComplex(expected.real, expected.imag), n=tool.CONTEXT_LENGTH, dim=1)
    assert torch.allclose(inverted, values, atol=1e-4, rtol=1e-5)


def test_comparison_passes_on_the_untouched_model(compiled, model):
    worst = tool.compare_with_reference(compiled, model)
    assert worst >= 0.0


def test_comparison_fails_on_a_perturbed_model(compiled, model):
    perturbed = copy.deepcopy(model)
    with torch.no_grad():
        weight = perturbed.decoder_with_head.time_head.base_reconstruction_block.weight
        weight.add_(0.5)
    with pytest.raises(tool.ExportError, match="where the PyTorch model gives"):
        tool.compare_with_reference(compiled, perturbed)


def test_scorer_matches_the_reference_errors(model):
    scorer = tool.ErrorScorer(model).eval()
    window = np.random.default_rng(3).normal(20.0, 4.0, tool.WINDOW_LENGTH).astype(np.float32)
    with torch.no_grad():
        outputs = scorer(torch.from_numpy(window).reshape(1, tool.WINDOW_LENGTH, 1))
    actual = np.array([float(output[0]) for output in outputs])
    expected = tool.reference_errors(model, window)
    assert np.allclose(actual, expected, rtol=1e-4, atol=1e-6)


def test_a_checkpoint_that_names_code_is_refused_by_the_command(tmp_path):
    """specs/0189 DVF-2, DVF-4."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"configuration_files": ["config.4.0.0.json"]}', encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"")
    completed = subprocess.run(
        [sys.executable, tool.__file__, checkpoint, tmp_path / "output"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "other configuration files" in completed.stderr
    assert hub_settings.HF_HUB_OFFLINE

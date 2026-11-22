"""Tests for the detector export (specs/0086 PSM-12). They need
ANET_TEST_DETECTOR_WEIGHTS set to the pinned YOLO11n weights file."""

import json
import os
from pathlib import Path

import onnx
import pytest

import export_detector as tool

WEIGHTS_VARIABLE = "ANET_TEST_DETECTOR_WEIGHTS"


def weights_file() -> Path:
    value = os.environ.get(WEIGHTS_VARIABLE)
    if value is None:
        pytest.fail(f"Set {WEIGHTS_VARIABLE} to the pinned YOLO11n weights file")
    return Path(value)


@pytest.fixture(scope="module")
def exported(tmp_path_factory) -> Path:
    output = tmp_path_factory.mktemp("detector") / "out"
    tool.export(weights_file(), output)
    return output


def test_weights_other_than_the_pinned_ones_are_refused(tmp_path):
    changed = tmp_path / "yolo11n.pt"
    changed.write_bytes(weights_file().read_bytes() + b"x")
    with pytest.raises(tool.ExportError, match="pinned weights"):
        tool.export(changed, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_export_writes_the_graph_labels_and_provenance(exported):
    assert sorted(path.name for path in exported.iterdir()) == ["labels.json", "model.onnx", "provenance.json"]
    labels = json.loads((exported / "labels.json").read_text())
    assert len(labels) == tool.CLASS_COUNT
    assert labels[0] == "person"
    assert "traffic-light" in labels
    assert all(" " not in label for label in labels)
    provenance = json.loads((exported / "provenance.json").read_text())
    assert provenance["weights"]["sha256"] == tool.WEIGHTS_SHA256
    assert provenance["onnx_sha256"] == tool.file_sha256(exported / "model.onnx")
    assert provenance["parity"]["worst_relative_difference"] <= tool.RELATIVE_TOLERANCE


def test_the_graph_has_the_shape_the_task_reads(exported):
    ports = tool.check_ports(exported / "model.onnx")
    assert ports["input"]["shape"] == [1, 3, 640, 640]
    assert ports["output"]["shape"][:2] == [1, 84]


def test_a_graph_with_another_output_is_refused(exported, tmp_path):
    model = onnx.load(str(exported / "model.onnx"))
    model.graph.output[0].name = "boxes"
    renamed = tmp_path / "model.onnx"
    onnx.save(model, str(renamed))
    with pytest.raises(tool.ExportError, match="outputs"):
        tool.check_ports(renamed)

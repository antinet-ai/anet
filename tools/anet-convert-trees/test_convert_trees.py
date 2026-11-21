"""specs/0081 TRE-9: each source format converts with parity, a changed conversion fails parity,
and pickles are refused."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import lightgbm
import numpy as np
import pytest
import xgboost

from convert_trees import ConversionError, compare, convert


def training_rows(seed: int) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    rows = generator.random((200, 5))
    return rows, rows[:, 0] * 3.0 - rows[:, 1]


def write_sample(directory: Path, rows: np.ndarray) -> Path:
    path = directory / "sample.npy"
    np.save(path, rows[:10], allow_pickle=False)
    return path


@pytest.mark.parametrize("suffix", [".json", ".ubj"])
def test_xgboost_models_convert_with_parity(tmp_path: Path, suffix: str) -> None:
    rows, target = training_rows(1)
    booster = xgboost.train({"objective": "reg:squarederror", "max_depth": 3}, xgboost.DMatrix(rows, label=target), 8)
    source = tmp_path / f"model{suffix}"
    booster.save_model(str(source))
    figures = convert(source, "xgboost", write_sample(tmp_path, rows), tmp_path / "model.trees")
    assert figures.rows == 10
    provenance = json.loads((tmp_path / "model.provenance.json").read_text())
    assert provenance["tree_library_version"] == "4.8.1"
    assert provenance["parity"]["max_absolute_difference"] <= 1e-6


def test_lightgbm_multiclass_converts_with_parity(tmp_path: Path) -> None:
    rows, target = training_rows(2)
    labels = np.digitize(target, np.quantile(target, [0.33, 0.66]))
    booster = lightgbm.train({"objective": "multiclass", "num_class": 3, "verbose": -1}, lightgbm.Dataset(rows, label=labels), 6)
    source = tmp_path / "model.txt"
    booster.save_model(str(source))
    figures = convert(source, "lightgbm", write_sample(tmp_path, rows), tmp_path / "model.trees")
    assert figures.outputs_per_row == 3


def test_a_changed_conversion_fails_parity() -> None:
    expected = np.array([[0.25], [0.5]])
    with pytest.raises(ConversionError, match="row 1, output 0"):
        compare(expected, np.array([[0.25], [0.5001]]))


def test_pickles_are_refused_by_name_and_by_content(tmp_path: Path) -> None:
    rows, _ = training_rows(3)
    sample = write_sample(tmp_path, rows)
    named = tmp_path / "model.pkl"
    named.write_bytes(b"irrelevant")
    with pytest.raises(ConversionError, match="pickle"):
        convert(named, "xgboost", sample, tmp_path / "out.trees")
    disguised = tmp_path / "model.json"
    disguised.write_bytes(pickle.dumps({"a": 1}))
    with pytest.raises(ConversionError, match="starts like a pickle"):
        convert(disguised, "xgboost", sample, tmp_path / "out.trees")


def test_the_output_must_be_a_trees_entry(tmp_path: Path) -> None:
    rows, target = training_rows(4)
    booster = xgboost.train({"objective": "reg:squarederror"}, xgboost.DMatrix(rows, label=target), 2)
    source = tmp_path / "model.json"
    booster.save_model(str(source))
    with pytest.raises(ConversionError, match="must end in .trees"):
        convert(source, "xgboost", write_sample(tmp_path, rows), tmp_path / "model.bin")

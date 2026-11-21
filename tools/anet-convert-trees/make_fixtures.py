"""Writes the tree models the engine's tests load (specs/0081 TRE-4, TRE-5, TRE-10).

Each model is trained here on seeded data, converted with convert_trees.py, and written with its
sample rows and the library's own predictions on them, so the engine's predictions can be compared
with the reference.

Usage: uv run --locked python make_fixtures.py <directory>
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import lightgbm
import numpy as np
import treelite
import xgboost

from convert_trees import convert

FEATURES = 6
TRAINING_ROWS = 400
SAMPLE_ROWS = 8


def data(seed: int) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    rows = generator.random((TRAINING_ROWS, FEATURES))
    rows[generator.random(rows.shape) < 0.05] = np.nan
    target = np.nan_to_num(rows[:, 0]) * 2.0 + np.nan_to_num(rows[:, 1]) - np.nan_to_num(rows[:, 2]) * 0.5
    return rows, target


def sample(rows: np.ndarray) -> np.ndarray:
    picked = rows[:SAMPLE_ROWS].copy()
    picked[0, 3] = np.nan
    return picked


def write_expected(directory: Path, name: str, sample_rows: np.ndarray) -> None:
    model = treelite.Model.deserialize_bytes((directory / f"{name}.trees").read_bytes())
    dtype = np.float64 if model.input_type == "float64" else np.float32
    typed_rows = sample_rows.astype(dtype)
    expected = treelite.gtil.predict(model, typed_rows, pred_margin=False)
    record = {
        "precision": "f64" if dtype is np.float64 else "f32",
        "rows": int(typed_rows.shape[0]),
        "num_feature": int(typed_rows.shape[1]),
        "output_shape": [int(size) for size in expected.shape],
        "input": [None if np.isnan(value) else float(value) for value in typed_rows.reshape(-1)],
        "expected": [float(value) for value in np.asarray(expected).reshape(-1)],
    }
    (directory / f"{name}.expected.json").write_text(json.dumps(record, indent=1) + "\n")


def main() -> None:
    directory = Path(sys.argv[1]).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch_name:
        write_models(directory, Path(scratch_name))


def write_models(directory: Path, scratch: Path) -> None:

    rows, target = data(1)
    labels = (target > np.median(target)).astype(int)
    booster = xgboost.train(
        {"objective": "binary:logistic", "max_depth": 4, "eta": 0.3, "seed": 1},
        xgboost.DMatrix(rows, label=labels),
        num_boost_round=12,
    )
    booster.save_model(str(scratch / "xgboost-classifier.json"))

    rows_regression, target_regression = data(2)
    regressor = lightgbm.train(
        {"objective": "regression", "num_leaves": 15, "seed": 2, "verbose": -1, "deterministic": True},
        lightgbm.Dataset(rows_regression, label=target_regression),
        num_boost_round=20,
    )
    regressor.save_model(str(scratch / "lightgbm-regressor.txt"))

    rows_forest, target_forest = data(3)
    forest = lightgbm.train(
        {
            "boosting": "rf",
            "objective": "regression",
            "num_leaves": 15,
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "seed": 3,
            "verbose": -1,
            "deterministic": True,
        },
        lightgbm.Dataset(rows_forest, label=target_forest),
        num_boost_round=15,
    )
    forest.save_model(str(scratch / "lightgbm-random-forest.txt"))

    cases = [
        ("xgboost-classifier", scratch / "xgboost-classifier.json", "xgboost", rows),
        ("lightgbm-regressor", scratch / "lightgbm-regressor.txt", "lightgbm", rows_regression),
        ("lightgbm-random-forest", scratch / "lightgbm-random-forest.txt", "lightgbm", rows_forest),
    ]
    for name, source, framework, training in cases:
        sample_rows = sample(training)
        sample_path = scratch / f"{name}.sample.npy"
        np.save(sample_path, sample_rows, allow_pickle=False)
        convert(source, framework, sample_path, directory / f"{name}.trees")
        write_expected(directory, name, sample_rows)
        print(f"wrote {name}")


if __name__ == "__main__":
    main()

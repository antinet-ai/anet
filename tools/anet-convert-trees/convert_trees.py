"""Converts an XGBoost or LightGBM model into the engine's tree-ensemble file (specs/0081 TRE-9).

The conversion runs on the build machine. It checks that the converted file predicts what the
source framework predicts on the given sample rows, then writes the `.trees` file and a provenance
file beside it. Pickles are refused: loading one runs code from the file.

Usage:
    uv run --locked python convert_trees.py --source <model> --framework xgboost|lightgbm \
        --sample <rows.npy> --out <model.trees>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm
import numpy as np
import treelite
import xgboost

RELATIVE_TOLERANCE = 1e-5
ABSOLUTE_TOLERANCE = 1e-6
PICKLE_SUFFIXES = {".pkl", ".pickle", ".joblib", ".sav"}
PICKLE_FIRST_BYTE = 0x80


class ConversionError(ValueError):
    """A model that cannot be converted, or whose conversion does not match its source."""


@dataclass(frozen=True)
class ParityFigures:
    rows: int
    outputs_per_row: int
    max_absolute_difference: float
    max_relative_difference: float


def refuse_pickle(source: Path) -> None:
    if source.suffix.lower() in PICKLE_SUFFIXES:
        raise ConversionError(f"{source} is a pickle file, which runs code when loaded; save the model in its framework's own format")
    with source.open("rb") as handle:
        first = handle.read(1)
    if first and first[0] == PICKLE_FIRST_BYTE:
        raise ConversionError(f"{source} starts like a pickle, which runs code when loaded; save the model in its framework's own format")


def xgboost_format(source: Path) -> str:
    suffix = source.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix == ".ubj":
        return "ubjson"
    raise ConversionError(f"{source}: an XGBoost model must be saved as .json or .ubj")


def load_into_library(source: Path, framework: str) -> treelite.Model:
    if framework == "xgboost":
        return treelite.frontend.load_xgboost_model(str(source), format_choice=xgboost_format(source))
    if framework == "lightgbm":
        return treelite.frontend.load_lightgbm_model(str(source))
    raise ConversionError(f"unknown framework {framework!r}; expected xgboost or lightgbm")


def framework_predictions(source: Path, framework: str, rows: np.ndarray) -> np.ndarray:
    if framework == "xgboost":
        booster = xgboost.Booster()
        booster.load_model(str(source))
        return np.asarray(booster.predict(xgboost.DMatrix(rows)), dtype=np.float64)
    booster = lightgbm.Booster(model_file=str(source))
    return np.asarray(booster.predict(rows), dtype=np.float64)


def compare(expected: np.ndarray, actual: np.ndarray) -> ParityFigures:
    rows = expected.shape[0]
    expected_flat = expected.reshape(rows, -1)
    actual_flat = actual.reshape(rows, -1)
    if expected_flat.shape != actual_flat.shape:
        raise ConversionError(f"the source predicts {expected_flat.shape[1]} outputs per row and the conversion {actual_flat.shape[1]}")
    difference = np.abs(expected_flat - actual_flat)
    relative = difference / np.maximum(np.abs(expected_flat), np.finfo(np.float64).tiny)
    beyond = (difference > ABSOLUTE_TOLERANCE) & (relative > RELATIVE_TOLERANCE)
    if np.any(beyond):
        row, column = np.argwhere(beyond)[0]
        raise ConversionError(
            f"row {row}, output {column}: the source predicts {expected_flat[row, column]!r} and the conversion "
            f"{actual_flat[row, column]!r}, beyond {RELATIVE_TOLERANCE} relative and {ABSOLUTE_TOLERANCE} absolute"
        )
    return ParityFigures(
        rows=rows,
        outputs_per_row=expected_flat.shape[1],
        max_absolute_difference=float(difference.max(initial=0.0)),
        max_relative_difference=float(relative.max(initial=0.0)),
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(source: Path, framework: str, sample: Path, out: Path) -> ParityFigures:
    refuse_pickle(source)
    if out.suffix != ".trees":
        raise ConversionError(f"{out} must end in .trees, the entry name the engine reads as a tree model")
    rows = np.load(sample, allow_pickle=False)
    if rows.ndim != 2 or rows.shape[0] == 0:
        raise ConversionError(f"{sample} must hold a non-empty two-dimensional array of rows")
    model = load_into_library(source, framework)
    if rows.shape[1] != model.num_feature:
        raise ConversionError(f"{sample} has {rows.shape[1]} features per row and the model {model.num_feature}")
    file_bytes = model.serialize_bytes()
    reloaded = treelite.Model.deserialize_bytes(file_bytes)
    threshold_dtype = np.float64 if reloaded.input_type == "float64" else np.float32
    converted = treelite.gtil.predict(reloaded, rows.astype(threshold_dtype), pred_margin=False)
    figures = compare(framework_predictions(source, framework, rows), np.asarray(converted, dtype=np.float64))
    out.write_bytes(file_bytes)
    provenance = {
        "source": {"file": source.name, "sha256": sha256(source)},
        "framework": framework,
        "framework_version": xgboost.__version__ if framework == "xgboost" else lightgbm.__version__,
        "tree_library_version": treelite.__version__,
        "output": {"file": out.name, "sha256": sha256(out)},
        "parity": {
            "sample_sha256": sha256(sample),
            "rows": figures.rows,
            "outputs_per_row": figures.outputs_per_row,
            "max_absolute_difference": figures.max_absolute_difference,
            "max_relative_difference": figures.max_relative_difference,
            "relative_tolerance": RELATIVE_TOLERANCE,
            "absolute_tolerance": ABSOLUTE_TOLERANCE,
        },
    }
    out.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--framework", choices=["xgboost", "lightgbm"], required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    figures = convert(arguments.source, arguments.framework, arguments.sample, arguments.out)
    print(f"converted {arguments.source} to {arguments.out}: {figures.rows} rows, largest difference {figures.max_absolute_difference:.3g}")


if __name__ == "__main__":
    main()

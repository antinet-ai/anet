"""specs/0089 SKL-1 to SKL-5: scikit-learn tree ensembles saved with skops convert with parity,
a file naming a type outside the trusted list or holding another estimator is refused, and the
provenance names the framework, its versions, the estimator and the types the file used."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import skops.io
from sklearn import ensemble, linear_model, preprocessing
from sklearn.pipeline import Pipeline

import sklearn_source
from convert_trees import ConversionError, convert


def rows_and_targets(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    rows = generator.random((300, 5))
    rows[generator.random(rows.shape) < 0.05] = np.nan
    value = np.nan_to_num(rows[:, 0]) * 3.0 - np.nan_to_num(rows[:, 1])
    return rows, value, np.digitize(value, np.quantile(value, [0.33, 0.66]))


ESTIMATORS = {
    "random-forest-classifier": lambda: ensemble.RandomForestClassifier(n_estimators=5, random_state=0),
    "random-forest-regressor": lambda: ensemble.RandomForestRegressor(n_estimators=5, random_state=0),
    "extra-trees-classifier": lambda: ensemble.ExtraTreesClassifier(n_estimators=5, random_state=0),
    "extra-trees-regressor": lambda: ensemble.ExtraTreesRegressor(n_estimators=5, random_state=0),
    "gradient-boosting-classifier-binary": lambda: ensemble.GradientBoostingClassifier(n_estimators=5, random_state=0),
    "gradient-boosting-classifier": lambda: ensemble.GradientBoostingClassifier(n_estimators=5, random_state=0),
    "gradient-boosting-regressor": lambda: ensemble.GradientBoostingRegressor(n_estimators=5, random_state=0),
    "hist-gradient-boosting-classifier-binary": lambda: ensemble.HistGradientBoostingClassifier(max_iter=5, random_state=0),
    "hist-gradient-boosting-classifier": lambda: ensemble.HistGradientBoostingClassifier(max_iter=5, random_state=0),
    "hist-gradient-boosting-regressor": lambda: ensemble.HistGradientBoostingRegressor(max_iter=5, random_state=0),
    "isolation-forest": lambda: ensemble.IsolationForest(n_estimators=5, random_state=0),
}

# Gradient boosting (not the histogram kind) takes no missing values.
NEEDS_COMPLETE_ROWS = {"gradient-boosting-classifier-binary", "gradient-boosting-classifier", "gradient-boosting-regressor"}


def fit(name: str, rows: np.ndarray, value: np.ndarray, classes: np.ndarray):
    estimator = ESTIMATORS[name]()
    if name == "isolation-forest":
        return estimator.fit(rows)
    if name.endswith("-binary"):
        return estimator.fit(rows, (classes > 0).astype(int))
    if "classifier" in name:
        return estimator.fit(rows, classes)
    return estimator.fit(rows, value)


def save(directory: Path, estimator, name: str = "model.skops") -> Path:
    path = directory / name
    skops.io.dump(estimator, path)
    return path


def sample(directory: Path, rows: np.ndarray) -> Path:
    path = directory / "sample.npy"
    np.save(path, rows[:12], allow_pickle=False)
    return path


@pytest.mark.parametrize("name", sorted(ESTIMATORS))
def test_each_tree_ensemble_converts_with_parity(tmp_path: Path, name: str) -> None:
    rows, value, classes = rows_and_targets(7)
    if name in NEEDS_COMPLETE_ROWS:
        rows = np.nan_to_num(rows)
    source = save(tmp_path, fit(name, rows, value, classes))
    figures = convert(source, "sklearn", sample(tmp_path, rows), tmp_path / "model.trees")
    assert figures.rows == 12
    assert figures.max_absolute_difference <= 1e-6 or figures.max_relative_difference <= 1e-5
    if name.endswith("-binary"):
        assert figures.outputs_per_row == 1
    elif "classifier" in name:
        assert figures.outputs_per_row == 3


def test_the_provenance_names_the_framework_and_the_types_used(tmp_path: Path) -> None:
    rows, value, classes = rows_and_targets(8)
    source = save(tmp_path, fit("hist-gradient-boosting-regressor", rows, value, classes))
    convert(source, "sklearn", sample(tmp_path, rows), tmp_path / "model.trees")
    provenance = json.loads((tmp_path / "model.provenance.json").read_text())
    assert provenance["framework"] == "sklearn"
    assert provenance["framework_version"] == "1.9.1"
    assert provenance["skops_version"] == "0.16.0"
    assert provenance["estimator"].endswith("HistGradientBoostingRegressor")
    assert "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor" in provenance["trusted_types"]
    assert set(provenance["trusted_types"]) <= sklearn_source.TRUSTED_TYPES


def test_a_type_outside_the_list_is_refused_before_anything_is_built(tmp_path: Path) -> None:
    rows, value, classes = rows_and_targets(9)
    pipeline = Pipeline([("scale", preprocessing.StandardScaler()), ("forest", ensemble.RandomForestRegressor(n_estimators=3, random_state=0))])
    source = save(tmp_path, pipeline.fit(np.nan_to_num(rows), value))
    with pytest.raises(ConversionError, match=r"outside the converter's trusted list: .*Pipeline.*StandardScaler"):
        convert(source, "sklearn", sample(tmp_path, rows), tmp_path / "model.trees")
    assert not (tmp_path / "model.trees").exists()


def test_an_estimator_that_is_not_a_tree_ensemble_is_refused_by_class(tmp_path: Path) -> None:
    rows, value, _ = rows_and_targets(10)
    source = save(tmp_path, linear_model.LinearRegression().fit(np.nan_to_num(rows), value))
    widened = sklearn_source.TRUSTED_TYPES | sklearn_source.file_types(source)
    with pytest.raises(ConversionError, match="LinearRegression, which is not a tree ensemble"):
        convert(source, "sklearn", sample(tmp_path, rows), tmp_path / "model.trees", trusted_types=widened)


def test_a_model_not_saved_with_skops_is_refused(tmp_path: Path) -> None:
    rows, _, _ = rows_and_targets(11)
    source = tmp_path / "model.zip"
    source.write_bytes(b"PK\x05\x06" + bytes(18))
    with pytest.raises(ConversionError, match=r"\.skops file"):
        convert(source, "sklearn", sample(tmp_path, rows), tmp_path / "model.trees")
    renamed = tmp_path / "model.skops"
    renamed.write_bytes(b"PK\x05\x06" + bytes(18))
    with pytest.raises(ConversionError, match="is not a skops file"):
        convert(renamed, "sklearn", sample(tmp_path, rows), tmp_path / "model.trees")


def test_pickles_are_refused_for_scikit_learn_too(tmp_path: Path) -> None:
    rows, value, classes = rows_and_targets(12)
    estimator = fit("random-forest-regressor", rows, value, classes)
    named = tmp_path / "model.joblib"
    named.write_bytes(pickle.dumps(estimator))
    with pytest.raises(ConversionError, match="pickle"):
        convert(named, "sklearn", sample(tmp_path, rows), tmp_path / "model.trees")
    disguised = tmp_path / "model.skops"
    disguised.write_bytes(pickle.dumps(estimator))
    with pytest.raises(ConversionError, match="starts like a pickle"):
        convert(disguised, "sklearn", sample(tmp_path, rows), tmp_path / "model.trees")

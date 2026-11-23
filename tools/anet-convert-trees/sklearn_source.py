"""scikit-learn tree models saved with skops, for the converter (specs/0089).

A skops file is a zip archive whose `schema.json` names the type of every object the file builds.
The converter reads that list itself and refuses any type outside its own fixed list before skops
builds anything, so a file cannot ask to be trusted for more than a tree ensemble needs.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import skops
import skops.io
import sklearn

SKOPS_SUFFIX = ".skops"
SCHEMA_NAME = "schema.json"

# The two types skops does not trust by default (their raw state is not validated) and every tree
# ensemble holds. Trusting them is the decision recorded in specs/0089, Design: the conversion runs
# on the build machine, and the engine validates the .trees file it receives whole.
TREE_STATE_TYPES = (
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
)

# Every type the nine estimators' files name, read from files saved with scikit-learn 1.9.1 and
# skops 0.16.0 (2026-11-23), and numpy's array and scalar types.
TRUSTED_TYPES = frozenset(
    {
        "builtins.dict",
        "builtins.list",
        "builtins.str",
        "builtins.tuple",
        "numpy.ndarray",
        "numpy.bool_",
        "numpy.float32",
        "numpy.float64",
        "numpy.int32",
        "numpy.int64",
        "numpy.uint8",
        "numpy.uint32",
        "numpy.uint64",
        "numpy.random._generator.Generator",
        "numpy.random.mtrand.RandomState",
        "sklearn._loss._loss.CyHalfBinomialLoss",
        "sklearn._loss._loss.CyHalfMultinomialLoss",
        "sklearn._loss._loss.CyHalfSquaredError",
        "sklearn._loss.link.IdentityLink",
        "sklearn._loss.link.Interval",
        "sklearn._loss.link.LogitLink",
        "sklearn._loss.link.MultinomialLogit",
        "sklearn._loss.loss.HalfBinomialLoss",
        "sklearn._loss.loss.HalfMultinomialLoss",
        "sklearn._loss.loss.HalfSquaredError",
        "sklearn.dummy.DummyClassifier",
        "sklearn.dummy.DummyRegressor",
        "sklearn.ensemble._forest.ExtraTreesClassifier",
        "sklearn.ensemble._forest.ExtraTreesRegressor",
        "sklearn.ensemble._forest.RandomForestClassifier",
        "sklearn.ensemble._forest.RandomForestRegressor",
        "sklearn.ensemble._gb.GradientBoostingClassifier",
        "sklearn.ensemble._gb.GradientBoostingRegressor",
        "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
        "sklearn.ensemble._hist_gradient_boosting.gradient_boosting.HistGradientBoostingClassifier",
        "sklearn.ensemble._hist_gradient_boosting.gradient_boosting.HistGradientBoostingRegressor",
        "sklearn.ensemble._iforest.IsolationForest",
        "sklearn.preprocessing._label.LabelEncoder",
        "sklearn.tree._classes.DecisionTreeClassifier",
        "sklearn.tree._classes.DecisionTreeRegressor",
        "sklearn.tree._classes.ExtraTreeClassifier",
        "sklearn.tree._classes.ExtraTreeRegressor",
        *TREE_STATE_TYPES,
    }
)

CLASSIFIERS = frozenset(
    {
        "sklearn.ensemble._forest.RandomForestClassifier",
        "sklearn.ensemble._forest.ExtraTreesClassifier",
        "sklearn.ensemble._gb.GradientBoostingClassifier",
        "sklearn.ensemble._hist_gradient_boosting.gradient_boosting.HistGradientBoostingClassifier",
    }
)
REGRESSORS = frozenset(
    {
        "sklearn.ensemble._forest.RandomForestRegressor",
        "sklearn.ensemble._forest.ExtraTreesRegressor",
        "sklearn.ensemble._gb.GradientBoostingRegressor",
        "sklearn.ensemble._hist_gradient_boosting.gradient_boosting.HistGradientBoostingRegressor",
    }
)
ANOMALY_SCORERS = frozenset({"sklearn.ensemble._iforest.IsolationForest"})


class SklearnSourceError(ValueError):
    """A skops file the converter refuses."""


@dataclass(frozen=True)
class SklearnModel:
    estimator: object
    estimator_type: str
    file_types: tuple[str, ...]

    def predictions(self, rows: np.ndarray) -> np.ndarray:
        """scikit-learn's own answer, in the form the converted model gives (SKL-3)."""
        return estimator_predictions(self.estimator, self.estimator_type)(rows)


def qualified_name(value: object) -> str:
    kind = type(value)
    return f"{kind.__module__}.{kind.__qualname__}"


def file_types(source: Path) -> set[str]:
    """Every type the skops file asks to build, read from its schema without building anything."""
    try:
        with zipfile.ZipFile(source) as archive:
            schema = json.loads(archive.read(SCHEMA_NAME))
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as error:
        raise SklearnSourceError(f"{source} is not a skops file: {error}") from error
    found: set[str] = set()
    pending = [schema]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            module, name = node.get("__module__"), node.get("__class__")
            if isinstance(module, str) and isinstance(name, str):
                found.add(f"{module}.{name}")
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return found


def load(source: Path, trusted_types: frozenset[str] = TRUSTED_TYPES) -> SklearnModel:
    """SKL-1 and SKL-2: the file's types must all be trusted, and the estimator a tree ensemble."""
    if source.suffix.lower() != SKOPS_SUFFIX:
        raise SklearnSourceError(f"{source}: a scikit-learn model must be saved with skops as a {SKOPS_SUFFIX} file")
    types = file_types(source)
    outside = sorted(types - trusted_types)
    if outside:
        raise SklearnSourceError(f"{source} names types outside the converter's trusted list: {', '.join(outside)}")
    estimator = skops.io.load(source, trusted=sorted(types & trusted_types))
    estimator_type = qualified_name(estimator)
    if estimator_type not in CLASSIFIERS | REGRESSORS | ANOMALY_SCORERS:
        raise SklearnSourceError(
            f"{source} holds a {estimator_type}, which is not a tree ensemble the converter takes "
            "(random forests, extra trees, gradient boosting, histogram gradient boosting, isolation forests)"
        )
    return SklearnModel(estimator=estimator, estimator_type=estimator_type, file_types=tuple(sorted(types)))


def estimator_predictions(estimator: object, estimator_type: str) -> Callable[[np.ndarray], np.ndarray]:
    if estimator_type in CLASSIFIERS:

        def classify(rows: np.ndarray) -> np.ndarray:
            probabilities = np.asarray(estimator.predict_proba(rows), dtype=np.float64)
            # A binary gradient-boosting model answers one probability, the second class's; a
            # forest answers both, as scikit-learn does.
            is_boosting = "_gb." in estimator_type or "_hist_gradient_boosting" in estimator_type
            if is_boosting and probabilities.shape[1] == 2:
                return probabilities[:, 1:]
            return probabilities

        return classify
    if estimator_type in REGRESSORS:
        return lambda rows: np.asarray(estimator.predict(rows), dtype=np.float64)
    # The converted isolation forest answers the negated score_samples (the tree library's importer).
    return lambda rows: -np.asarray(estimator.score_samples(rows), dtype=np.float64)


def versions() -> dict[str, str]:
    return {"framework_version": sklearn.__version__, "skops_version": skops.__version__}

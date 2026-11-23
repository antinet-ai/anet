# 0089 scikit-learn tree models through the skops format

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | TODO.md "Every family on the CPU first (specs/0081)", the owed scikit-learn models; specs/0080 HWC-2 for the Tr column on every CPU row |
| Affects | `tools/anet-convert-trees` (the `sklearn` framework, its pinned packages, tests, fixtures), `engine/crates/anet-trees` (two fixtures and their test), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23, by delegation ("finish your duties, there are many stuff to do") |

## Problem and outcome

Many plant data teams train their tree models in scikit-learn, not XGBoost or LightGBM: random forests, extra trees, gradient boosting and isolation forests for anomaly scores. specs/0081 brought tree ensembles into the engine, but its converter takes only XGBoost and LightGBM files, because scikit-learn models are usually saved as pickles, and loading a pickle runs code from the file. A site with a scikit-learn model today cannot run it on Antinet.

skops saves scikit-learn models in a format that is loaded without running code from the file: each object is rebuilt only if its type is on a list the loader trusts.

Outcome:
- The converter turns a scikit-learn tree model saved with skops into a `.trees` file, with the same parity check and provenance as the other frameworks.
- A skops file naming any type outside a fixed list is refused, naming those types.
- Pickles stay refused.

## Intent

Let scikit-learn tree models reach the engine through skops files, loaded with a fixed list of trusted types, and checked against scikit-learn's own predictions.

## Context

- **Read from source, 2026-11-23:**
  - **The tree library's importer** (`treelite.sklearn.import_model`, 4.8.1, the version pinned by specs/0081) takes `RandomForestRegressor`, `RandomForestClassifier`, `ExtraTreesRegressor`, `ExtraTreesClassifier`, `GradientBoostingRegressor`, `GradientBoostingClassifier`, `HistGradientBoostingRegressor`, `HistGradientBoostingClassifier` and `IsolationForest`. A `GradientBoosting*` model with a custom `init` estimator is refused by the importer.
  - **IsolationForest:** the converted model predicts the negated `score_samples` of scikit-learn.
  - **The converter** (`tools/anet-convert-trees/convert_trees.py`) refuses pickles by suffix and by their first byte, compares the source framework's predictions with the library's on sample rows (1e-5 relative or 1e-6 absolute), and writes a provenance file.
- **Read from the skops documentation, 2026-11-23:**
  - `skops.io.get_untrusted_types(file=...)` lists the types a file would build that skops does not trust by default, and `skops.io.load(file, trusted=[...])` builds only trusted types. `trusted=True` was removed.
  - Since 0.14 the scikit-learn tree arrays (`sklearn.tree._tree.Tree`) and the histogram boosting predictor (`sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor`) are no longer trusted by default, because their raw state is not validated.
  - A model is loaded with the scikit-learn version it was saved with; other versions are not supported.

## Scope

In scope:
- The `sklearn` framework in the converter, for the nine estimators above.
- The pinned scikit-learn and skops packages of the tool.
- Two fixtures for the engine's tests.
- The threat-model entry.

Out of scope:
- Pipelines and preprocessing steps saved with a model; a site converts the estimator alone and feeds it the features the pipeline would.
- scikit-learn models other than tree ensembles.

## Requirements

| ID | Requirement |
|---|---|
| SKL-1 | `convert_trees.py --framework sklearn` SHALL read a model saved with skops (a `.skops` file) and SHALL build it only with `skops.io.load` and an explicit list of trusted types: the nine estimators, the scikit-learn types they are made of, and numpy's array and scalar types. IF the file names any other type, THEN the conversion SHALL be refused before the model is built, naming every such type. |
| SKL-2 | The conversion SHALL accept the nine estimators of the tree library's importer and SHALL refuse any other estimator, naming its class. |
| SKL-3 | The conversion SHALL compare scikit-learn's predictions with the converted model's on the sample rows, with the tolerances of specs/0081 TRE-9: `predict_proba` for classifiers (for a binary gradient-boosting classifier, the probability of the second class), `predict` for regressors, and the negated `score_samples` for `IsolationForest`. |
| SKL-4 | The provenance file SHALL record the framework `sklearn`, the scikit-learn and skops versions, the estimator's class and the trusted types the file used, besides what TRE-9 records. |
| SKL-5 | Pickle files SHALL stay refused, by suffix and by content, for every framework. |
| SKL-6 | `make_fixtures.py` SHALL write a scikit-learn random forest classifier with three classes and a histogram gradient boosting regressor, both trained on rows with missing values, through the skops route; `anet-trees`' fixture test SHALL load both and match the library's Python predictions as it does for the other fixtures. |
| SKL-7 | `security/threat-model.md` SHALL list the skops file as an input of the build machine's converter, with the trusted-type list as its control and the unvalidated tree arrays as a remaining risk. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| SKL-1 | Test: a skops file holding an estimator wrapped in a type outside the list is refused, naming it. | 2026-11-23, macOS arm64: `test_a_type_outside_the_list_is_refused_before_anything_is_built` refuses a `Pipeline` of a `StandardScaler` and a random forest, naming both types, and writes no output. |
| SKL-2 | Test: a skops file of a supported type that is not a tree ensemble (a linear model, made trusted by the test's own list) is refused by class. | 2026-11-23: `test_an_estimator_that_is_not_a_tree_ensemble_is_refused_by_class` refuses a `LinearRegression` by class; `test_a_model_not_saved_with_skops_is_refused` refuses another suffix and a zip without a schema. |
| SKL-3 | Tests: each of the nine estimators converts within the tolerances. | 2026-11-23: `test_each_tree_ensemble_converts_with_parity`, 11 cases (the nine estimators, with binary and three-class variants of both boosting classifiers), on rows with 5% missing values except plain gradient boosting, which takes none; all within 1e-5 relative or 1e-6 absolute. |
| SKL-4 | Test reads the provenance fields. | 2026-11-23: `test_the_provenance_names_the_framework_and_the_types_used` reads `sklearn`, 1.9.1, skops 0.16.0, the estimator class and the types the file used, all within the trusted list. |
| SKL-5 | The existing pickle test, now also for `--framework sklearn`. | 2026-11-23: `test_pickles_are_refused_for_scikit_learn_too` refuses a `.joblib` pickle by name and a pickle named `.skops` by content; the TRE-9 pickle test still passes. `uv run --locked pytest`: 22 passed. |
| SKL-6 | `make_fixtures.py` run; `cargo test -p anet-trees`. | 2026-11-23: `make_fixtures.py` wrote `sklearn-random-forest-classifier` (three classes, largest difference 2.8e-17) and `sklearn-hist-gradient-boosting-regressor`, and rewrote the three specs/0081 fixtures byte for byte; `cargo test -p anet-trees` passed 13 of 13 with all five fixtures predicting what the library's Python package predicted. |
| SKL-7 | Review. | 2026-11-23: `security/threat-model.md`, the row "Code run on the build machine through a scikit-learn model file". |

## Design

**An explicit list, not the file's own list.** skops can report the untrusted types in a file, and a tool could trust whatever it reports. That would trust whatever the file asks for. The converter instead holds its own list, and a file needing anything else is refused.

**The tree arrays are trusted on purpose.** Every tree estimator holds `sklearn.tree._tree.Tree` or the histogram predictor, which skops no longer trusts by default because their state is not validated. Without them no tree model loads. They are on the list, the conversion runs on the build machine, never on a site, and the engine validates the `.trees` file it receives whole before any prediction (specs/0081 TRE-4).

**One version of scikit-learn.** A skops file loads with the scikit-learn version it was saved with. The tool pins one version, and a site whose models were saved with another converts them on a build machine with that version; the provenance records which.

## Risks and open questions

- **Unvalidated tree arrays on the build machine:** a crafted skops file could hand scikit-learn's compiled tree code inconsistent arrays. The converter runs on the build machine with the site's or vendor's own models; the resulting file is validated by the engine.
- **scikit-learn versions:** models saved with another scikit-learn version need a converter environment of that version.

## Status log

- 2026-11-23: Drafted and approved under Ibrahim Rayamah's instruction of that day.
- 2026-11-23: Implemented; every check run. The trusted list holds the types read from the nine estimators' files saved with scikit-learn 1.9.1 and skops 0.16.0, plus numpy's common scalar types.

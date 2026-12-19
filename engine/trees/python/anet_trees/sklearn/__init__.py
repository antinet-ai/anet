"""Model loader to ingest scikit-learn models into AnetTrees"""

from .exporter import export_model
from .importer import import_model


def import_model_with_model_builder(sklearn_model):
    """
    This function was removed in AnetTrees 4.0; please use :py:meth:`~anet_trees.sklearn.import_model`
    instead.
    """
    raise NotImplementedError(
        "anet_trees.sklearn.import_model_with_model_builder() was removed in AnetTrees 4.0. "
        "Please use anet_trees.sklearn.import_model() instead."
    )


__all__ = ["import_model", "export_model", "import_model_with_model_builder"]

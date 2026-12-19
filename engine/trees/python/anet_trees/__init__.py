"""AnetTrees module"""

import pathlib

from . import frontend, predictor, model_builder, sklearn
from .core import AnetTreesError
from .model import Model

VERSION_FILE = pathlib.Path(__file__).parent / "VERSION"
with open(VERSION_FILE, "r", encoding="UTF-8") as _f:
    __version__ = _f.read().strip()

__all__ = [
    "Model",
    "frontend",
    "predictor",
    "sklearn",
    "model_builder",
    "AnetTreesError",
    "__version__",
]

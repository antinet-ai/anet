# SPDX-License-Identifier: Apache-2.0

from typing import Literal

from torch import nn

from anet_rack_llm.config import ModelConfig, AnetRackLlmConfig
from anet_rack_llm.config.load import LoadConfig
from anet_rack_llm.logger import init_logger
from anet_rack_llm.model_executor.model_loader.base_loader import BaseModelLoader
from anet_rack_llm.model_executor.model_loader.default_loader import DefaultModelLoader
from anet_rack_llm.model_executor.model_loader.dummy_loader import DummyModelLoader
from anet_rack_llm.model_executor.model_loader.utils import (
    get_architecture_class_name,
    get_model_architecture,
    get_model_cls,
)

logger = init_logger(__name__)

# The verified model view holds safetensors only (specs/0110 RLR-4); "dummy"
# reads no file and fills weights with random values for the runtime's own
# profiling and sleep paths.
LoadFormats = Literal["safetensors", "dummy"]
_LOAD_FORMAT_TO_MODEL_LOADER: dict[str, type[BaseModelLoader]] = {
    "safetensors": DefaultModelLoader,
    "dummy": DummyModelLoader,
}


def get_model_loader(load_config: LoadConfig) -> BaseModelLoader:
    """Get a model loader based on the load format."""
    load_format = load_config.load_format
    if load_format not in _LOAD_FORMAT_TO_MODEL_LOADER:
        raise ValueError(f"Load format `{load_format}` is not supported")
    return _LOAD_FORMAT_TO_MODEL_LOADER[load_format](load_config)


def get_model(
    *,
    anet_rack_llm_config: AnetRackLlmConfig,
    model_config: ModelConfig | None = None,
    prefix: str = "",
    load_config: LoadConfig | None = None,
) -> nn.Module:
    loader = get_model_loader(load_config or anet_rack_llm_config.load_config)
    if model_config is None:
        model_config = anet_rack_llm_config.model_config
    return loader.load_model(
        anet_rack_llm_config=anet_rack_llm_config, model_config=model_config, prefix=prefix
    )


__all__ = [
    "get_model",
    "get_model_loader",
    "get_architecture_class_name",
    "get_model_architecture",
    "get_model_cls",
    "BaseModelLoader",
    "DefaultModelLoader",
    "DummyModelLoader",
]

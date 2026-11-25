# SPDX-License-Identifier: Apache-2.0
from anet_rack_llm.config import AnetRackLlmConfig
from anet_rack_llm.logger import init_logger

logger = init_logger(__name__)


def free_before_shutdown(anet_rack_llm_config: AnetRackLlmConfig) -> None:
    from anet_rack_llm.model_executor.layers.rotary_embedding import _ROPE_DICT
    from anet_rack_llm.v1.worker.workspace import reset_workspace_manager

    cache_config = anet_rack_llm_config.cache_config
    cache_config.num_gpu_blocks = None

    compilation_config = anet_rack_llm_config.compilation_config
    compilation_config.static_forward_context.clear()

    _ROPE_DICT.clear()
    reset_workspace_manager()

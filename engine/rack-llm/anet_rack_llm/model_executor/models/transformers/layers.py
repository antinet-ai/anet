# SPDX-License-Identifier: Apache-2.0
"""Layer resolution for the Transformers modeling backend.

Layers may come from the in-tree and the hw-agnostic path,
resolved via `anet_rack_llm.model_executor.hw_agnostic.resolve`.
"""

import anet_rack_llm.envs as envs
from anet_rack_llm.logger import init_logger
from anet_rack_llm.model_executor import hw_agnostic

logger = init_logger(__name__)

RMSNorm = hw_agnostic.resolve("layernorm", "RMSNorm")
GemmaRMSNorm = hw_agnostic.resolve("layernorm", "GemmaRMSNorm")


def get_act_and_mul_fn(act_fn_name: str):
    """Fused activation-and-mul op for `act_fn_name`, preferring hw-agnostic.

    Resolved per call because the op is name-parameterized: an activation with
    no hw-agnostic equivalent falls back to AnetRackLlm individually.
    """
    if envs.ANET_RACK_LLM_USE_HW_AGNOSTIC:
        try:
            from anet_rack_llm.model_executor.hw_agnostic.layers.activation import (
                get_act_and_mul_fn as hw_fn,
            )

            fn = hw_fn(act_fn_name)
            logger.info_once("Using hw-agnostic activation: %s", act_fn_name)
            return fn
        except (ImportError, KeyError):
            logger.warning_once(
                "hw-agnostic activation %s is not available; falling back to AnetRackLlm",
                act_fn_name,
            )
    from anet_rack_llm.model_executor.layers.activation import get_act_and_mul_fn as anet_rack_llm_fn

    return anet_rack_llm_fn(act_fn_name)

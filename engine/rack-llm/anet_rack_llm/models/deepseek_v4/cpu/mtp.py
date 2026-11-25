# SPDX-License-Identifier: Apache-2.0
"""CPU DeepSeek-V4 MTP (speculative decoding) — deferred, not implemented.

``DeepSeekV4MTP`` is only instantiated when
``anet_rack_llm/model_executor/models/registry.py``'s speculative-decoding registry
resolves it by name for a speculative-decoding config; a plain (non-spec)
DeepSeek-V4 CPU model never constructs this class. This stub exists solely
so ``anet_rack_llm.models.deepseek_v4.cpu`` is import-clean.
"""

from anet_rack_llm.config import AnetRackLlmConfig


class DeepSeekV4MTP:
    def __init__(self, *, anet_rack_llm_config: AnetRackLlmConfig, prefix: str = "") -> None:
        raise NotImplementedError(
            "DeepSeek-V4 speculative decoding (MTP) is not implemented on CPU."
        )

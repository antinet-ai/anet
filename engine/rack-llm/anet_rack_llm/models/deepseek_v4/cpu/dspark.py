# SPDX-License-Identifier: Apache-2.0
"""CPU DeepSeek-V4 DSpark (speculative decoding) — deferred, not implemented.

``DSparkDeepseekV4ForCausalLM`` is only instantiated when the speculative-
decoding registry resolves it by name for a DSpark speculative config; a
plain (non-spec) DeepSeek-V4 CPU model never constructs this class. This
stub exists solely so ``anet_rack_llm.models.deepseek_v4.cpu`` is import-clean.
"""

from anet_rack_llm.config import AnetRackLlmConfig


class DSparkDeepseekV4ForCausalLM:
    def __init__(self, *, anet_rack_llm_config: AnetRackLlmConfig, prefix: str = "") -> None:
        raise NotImplementedError(
            "DeepSeek-V4 speculative decoding (DSpark) is not implemented on CPU."
        )

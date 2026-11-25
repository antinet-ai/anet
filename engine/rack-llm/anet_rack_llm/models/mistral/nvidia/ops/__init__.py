# SPDX-License-Identifier: Apache-2.0
"""Hand-fused eager kernels for Mistral models.

`ANET_RACK_LLM_ML4_FUSIONS` selects them: a comma-separated subset of
`FUSIONS`, `all` (default) or `none`.
"""

import os

from anet_rack_llm.platforms import current_platform

FUSIONS = (
    "ssmax",
    "mla_rope_ssmax",
    "indexer_q",
    "indexer_k",
    "indexer_q_norm",
    "indexer_k_cache",
)


def fusion_enabled(name: str) -> bool:
    assert name in FUSIONS, name
    if not current_platform.is_cuda():
        return False
    value = os.environ.get("ANET_RACK_LLM_ML4_FUSIONS", "all").strip()
    if value == "all":
        return True
    return name in {v.strip() for v in value.split(",")}

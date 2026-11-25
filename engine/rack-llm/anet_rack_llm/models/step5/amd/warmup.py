# SPDX-License-Identifier: Apache-2.0
from typing import TYPE_CHECKING

from anet_rack_llm.model_executor.warmup.step5_dsa_warmup import (
    run_step5_scored_prefill_warmup,
)

from .model import Step5Attention

if TYPE_CHECKING:
    from anet_rack_llm.v1.worker.gpu_worker import Worker


def step5_csa_warmup(worker: "Worker") -> None:
    """JIT the CSA scored-prefill kernels before the first long prompt."""
    context = worker.anet_rack_llm_config.compilation_config.static_forward_context
    for layer in context.values():
        if isinstance(layer, Step5Attention) and layer.indexer is not None:
            run_step5_scored_prefill_warmup(worker, layer.indexer.topk)
            return

# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

from anet_rack_llm.logger import init_logger
from anet_rack_llm.v1.worker.gpu.warmup import run_mixed_prefill_decode_warmup

if TYPE_CHECKING:
    from anet_rack_llm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def mixed_batch_attention_warmup(worker: "Worker", num_tokens: int = 16) -> None:
    """Run a mixed prefill+decode batch to warm up both attention paths."""
    num_tokens = min(
        num_tokens,
        worker.scheduler_config.max_num_batched_tokens,
        worker.model_config.max_model_len,
    )
    if not run_mixed_prefill_decode_warmup(
        worker.model_runner,
        worker.execute_model,
        worker.sample_tokens,
        num_tokens,
    ):
        logger.info_once(
            "Skipping mixed prefill+decode attention warmup; attention kernels "
            "will be loaded on the first request."
        )

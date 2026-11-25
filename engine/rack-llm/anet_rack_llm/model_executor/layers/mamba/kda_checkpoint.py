# SPDX-License-Identifier: Apache-2.0

from anet_rack_llm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
)


def kda_prefill_checkpoint_alignment(backend: str) -> int | None:
    return 16 if backend == "flashkda" else None


class FlashKDAPrefillCheckpointExporter(MambaPrefillCheckpointExporter):
    """Store FlashKDA recurrent and convolution checkpoint states."""

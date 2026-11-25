# SPDX-License-Identifier: Apache-2.0
"""Concrete fusers for the Transformers modeling backend."""

from anet_rack_llm.model_executor.models.transformers.fusers.attention import AttentionFuser
from anet_rack_llm.model_executor.models.transformers.fusers.base import (
    BaseFuser,
    RewriteFuser,
    StackedFuser,
)
from anet_rack_llm.model_executor.models.transformers.fusers.glu import GLUFuser
from anet_rack_llm.model_executor.models.transformers.fusers.merged_column import (
    MergedColumnParallelFuser,
)
from anet_rack_llm.model_executor.models.transformers.fusers.mla import MLAFuser
from anet_rack_llm.model_executor.models.transformers.fusers.moe import MoEBlockFuser
from anet_rack_llm.model_executor.models.transformers.fusers.packed_qkv import PackedQKVFuser
from anet_rack_llm.model_executor.models.transformers.fusers.qkv import QKVFuser
from anet_rack_llm.model_executor.models.transformers.fusers.rms_norm import RMSNormFuser

__all__ = [
    "AttentionFuser",
    "BaseFuser",
    "RewriteFuser",
    "StackedFuser",
    "GLUFuser",
    "MergedColumnParallelFuser",
    "MLAFuser",
    "MoEBlockFuser",
    "PackedQKVFuser",
    "QKVFuser",
    "RMSNormFuser",
]

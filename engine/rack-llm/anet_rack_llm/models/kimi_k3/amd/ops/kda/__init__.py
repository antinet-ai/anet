# AMD/ROCm Kimi-K3 KDA Triton kernels, a per-vendor counterpart of
# anet_rack_llm/models/kimi_k3/nvidia/ops/kda so AMD can carry gfx950-specific kernel
# changes without touching the NVIDIA kernels. ROCm needs:
#   - AMD autotune configs (is_amd num_warps/num_stages branches),
#   - masked loads everywhere (all tl.load use mask=..., other=0); no
#     transpose_state_layout path.
# Validated on gfx950: no core-dump, gsm8k 94.1%.
#
# AMD-specific deltas vs the NVIDIA kernels:
#   - fused recurrent gated speculative-decode launch geometry is tuned for
#     gfx950.
# Keep the two in agreement outside documented platform tuning.

from .chunk import (
    chunk_kda,
    chunk_kda_fwd,
    chunk_kda_with_fused_gate,
    chunk_kda_with_fused_gate_fwd,
    fused_kda_gate,
    fused_kda_gate_chunk_cumsum,
)
from .fused_recurrent import (
    fused_recurrent_kda,
    fused_recurrent_kda_fwd,
    fused_recurrent_kda_packed_decode,
)

__all__ = [
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_with_fused_gate",
    "chunk_kda_with_fused_gate_fwd",
    "fused_kda_gate",
    "fused_kda_gate_chunk_cumsum",
    "fused_recurrent_kda",
    "fused_recurrent_kda_fwd",
    "fused_recurrent_kda_packed_decode",
]

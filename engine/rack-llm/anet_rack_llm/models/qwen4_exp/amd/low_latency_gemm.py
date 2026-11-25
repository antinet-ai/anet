# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp low-latency GEMM hook for AMD ROCm."""

import torch
from torch import nn


def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    """Keep the standard AnetRackLlm linear methods on AMD ROCm."""
    del module, dtype

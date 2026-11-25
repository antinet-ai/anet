# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from typing import Any

from anet_rack_llm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    activation_without_mul,
    apply_moe_activation,
)
from anet_rack_llm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from anet_rack_llm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from anet_rack_llm.model_executor.layers.fused_moe.layer import (
    FusedMoEFactory,
    fused_moe_make_expert_params_mapping,
)
from anet_rack_llm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
    FusedMoEPrepareAndFinalizeModular,
)
from anet_rack_llm.model_executor.layers.fused_moe.routed_experts import (
    FusedMoeWeightScaleSupported,
    RoutedExperts,
)
from anet_rack_llm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter,
)
from anet_rack_llm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from anet_rack_llm.model_executor.layers.fused_moe.runner.moe_runner import (
    MoERunner,
)
from anet_rack_llm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
)
from anet_rack_llm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from anet_rack_llm.triton_utils import HAS_TRITON

_config: dict[str, Any] | None = None


@contextmanager
def override_config(config):
    global _config
    old_config = _config
    _config = config
    yield
    _config = old_config


def get_config() -> dict[str, Any] | None:
    return _config


__all__ = [
    "ApplyMoEActivationConfig",
    "FusedMoEFactory",
    "FusedMoERouter",
    "FusedMoEConfig",
    "FusedMoEQuantConfig",
    "FusedMoEParallelConfig",
    "FusedMoEMethodBase",
    "MoEActivation",
    "UnquantizedFusedMoEMethod",
    "FusedMoeWeightScaleSupported",
    "FusedMoEExpertsModular",
    "FusedMoEActivationFormat",
    "FusedMoEPrepareAndFinalizeModular",
    "GateLinear",
    "MoERunner",
    "RoutingMethodType",
    "RoutedExperts",
    "SharedExperts",
    "activation_without_mul",
    "apply_moe_activation",
    "fused_moe_make_expert_params_mapping",
    "override_config",
    "get_config",
]

if HAS_TRITON:
    # import to register the custom ops
    from anet_rack_llm.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
        BatchedDeepGemmExperts,
    )
    from anet_rack_llm.model_executor.layers.fused_moe.experts.cutlass_moe import (
        CutlassBatchedExpertsFp8,
        CutlassExpertsFp8,
        CutlassExpertsW4A8Fp8,
    )
    from anet_rack_llm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmExperts,
    )
    from anet_rack_llm.model_executor.layers.fused_moe.experts.fused_batched_moe import (
        BatchedTritonExperts,
    )
    from anet_rack_llm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterFp8BlockExperts,
        AiterFp8ChannelExperts,
        AiterFp8TensorExperts,
        AiterMxfp4Experts,
        AiterUnquantizedExperts,
    )
    from anet_rack_llm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
        TritonOrDeepGemmExperts,
    )
    from anet_rack_llm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonExperts,
        TritonWNA16Experts,
    )
    from anet_rack_llm.model_executor.layers.fused_moe.experts.xpu_moe import (
        XPUExperts,
        XPUExpertsFp8,
        XPUExpertsMxFp4,
    )
    from anet_rack_llm.model_executor.layers.fused_moe.fused_moe import (
        fused_experts,
        get_config_file_name,
    )
    from anet_rack_llm.model_executor.layers.fused_moe.router.fused_topk_router import (
        fused_topk,
    )
    from anet_rack_llm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        GroupedTopk,
    )

    __all__ += [
        "AiterUnquantizedExperts",
        "AiterFp8BlockExperts",
        "AiterFp8TensorExperts",
        "AiterFp8ChannelExperts",
        "AiterMxfp4Experts",
        "fused_topk",
        "fused_experts",
        "get_config_file_name",
        "GroupedTopk",
        "CutlassExpertsFp8",
        "CutlassBatchedExpertsFp8",
        "CutlassExpertsW4A8Fp8",
        "TritonExperts",
        "TritonWNA16Experts",
        "BatchedTritonExperts",
        "DeepGemmExperts",
        "BatchedDeepGemmExperts",
        "TritonOrDeepGemmExperts",
        "XPUExperts",
        "XPUExpertsFp8",
        "XPUExpertsBlockFp8",
        "XPUExpertsMxFp8",
        "XPUExpertsMxFp4",
    ]
else:
    # Some model classes directly use the custom ops. Add placeholders
    # to avoid import errors.
    def _raise_exception(method: str):
        raise NotImplementedError(f"{method} is not implemented as lack of triton.")

    fused_topk = lambda *args, **kwargs: _raise_exception("fused_topk")
    fused_experts = lambda *args, **kwargs: _raise_exception("fused_experts")

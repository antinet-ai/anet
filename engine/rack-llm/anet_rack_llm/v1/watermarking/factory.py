# SPDX-License-Identifier: Apache-2.0

from anet_rack_llm.config.watermarking import WatermarkConfig
from anet_rack_llm.v1.watermarking.gumbel import (
    DualKeyGumbelWatermarker,
    GumbelWatermarker,
)
from anet_rack_llm.v1.watermarking.watermarker import Watermarker


def create_watermarker(config: WatermarkConfig) -> Watermarker:
    if config.algorithm == "gumbel":
        return GumbelWatermarker(config.key, config.context_width, config.prf)
    if config.algorithm == "dual_key_gumbel":
        return DualKeyGumbelWatermarker(
            config.key,
            config.context_width,
            config.prf,
            config.alpha,
        )
    raise ValueError(f"Unknown watermarking algorithm: {config.algorithm}")

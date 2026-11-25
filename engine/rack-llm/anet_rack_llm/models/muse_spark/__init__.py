# SPDX-License-Identifier: Apache-2.0
"""Muse Spark HF model entry point."""

from typing import TYPE_CHECKING

from anet_rack_llm.platforms import current_platform

if TYPE_CHECKING or not current_platform.is_rocm():
    from .nvidia.model import MuseSparkForCausalLM
    from .nvidia.multimodal import MuseSparkForConditionalGeneration
else:
    from .amd.model import MuseSparkForCausalLM  # type: ignore[assignment]
    from .amd.multimodal import (
        MuseSparkForConditionalGeneration,  # type: ignore[assignment]
    )

__all__ = ["MuseSparkForCausalLM", "MuseSparkForConditionalGeneration"]

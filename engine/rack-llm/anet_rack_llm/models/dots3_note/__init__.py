# SPDX-License-Identifier: Apache-2.0
"""Dots3Note model entry point."""

from .nvidia.mtp import Dots3NoteMTP
from .nvidia.multimodal import Dots3NoteForCausalLM

__all__ = ["Dots3NoteForCausalLM", "Dots3NoteMTP"]

# SPDX-License-Identifier: Apache-2.0

"""Compatibility entry point for the Muse Glimmer reasoning parser."""

from anet_rack_llm.reasoning.muse_reasoning_parser import MuseReasoningParser


class MuseGlimmerReasoningParser(MuseReasoningParser):
    _glimmer_compat = True

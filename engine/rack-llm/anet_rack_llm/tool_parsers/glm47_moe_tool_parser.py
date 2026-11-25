# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from anet_rack_llm.parser.engine.registered_adapters import Glm47MoeParserToolAdapter
from anet_rack_llm.tool_parsers.tool_strict_level import ToolStrictLevel


class Glm47MoeModelToolParser(Glm47MoeParserToolAdapter):  # type: ignore[valid-type, misc]
    supports_required_and_named = False
    structural_tag_model = "glm_4_7"
    # Constrain auto tool calls with the shallow tag by default.
    default_tool_strict_level = ToolStrictLevel.FUNCTION

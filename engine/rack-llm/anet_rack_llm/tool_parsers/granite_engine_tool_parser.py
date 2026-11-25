# SPDX-License-Identifier: Apache-2.0

from anet_rack_llm.parser.engine.registered_adapters import GraniteParserToolAdapter


class GraniteEngineToolParser(GraniteParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = None

from anet_rack_llm.parser.engine.registered_adapters import RippleParserToolAdapter


class RippleEngineToolParser(RippleParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = "hermes"

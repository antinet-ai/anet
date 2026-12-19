# ruff: noqa
# fmt: off
"""Response parsing: convert model-emitted text into the assistant-message
dict used by chat templates, driven by a declarative `response_template` spec."""

from .response_parser import ResponseParser, parse_response


__all__ = ["ResponseParser", "parse_response"]
# fmt: on

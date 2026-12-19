"""Antinet micro runtime compression module."""

# This __init__.py file exists to make compression features available as part
# of the anet_runtime_micro Python package.
#
# Usage example:
#   from anet_runtime_micro import compression
#   ...

from .compress import compress
from .spec import parse_yaml
from .spec_builder import SpecBuilder

__all__ = ["compress", "parse_yaml", "SpecBuilder"]

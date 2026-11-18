# Define a public API for the package by providing aliases for modules which
# are otherwise deeply nested in subpackages determined by their location in
# the anet_micro_runtime source tree. Directly using modules and subpackages not explicitly
# made part of the public API in code outside of the anet_micro_runtime source tree is
# unsupported.

from anet_runtime_micro.python.anet_runtime_micro import runtime

# Unambiguously identify the source used to build the package.
from anet_runtime_micro.python.anet_runtime_micro._version import __version__

# Provide a convenient alias for the compression module
from anet_runtime_micro.anet_framework.lite.micro import compression

# Provide a convenient alias for the model editor
from anet_runtime_micro.anet_framework.lite.micro.tools import model_editor

__all__ = ["runtime", "__version__", "compression", "model_editor"]

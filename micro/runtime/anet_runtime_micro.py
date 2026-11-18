import sys
import os
import types

# Shim to expose 'anet_runtime_micro' submodules pointing to the repo root directories.
# This allows legacy imports like 'from anet_runtime_micro.anet_framework...' to work in Bzlmod runfiles structure.

repo_root = os.path.dirname(os.path.abspath(__file__))


def create_namespace_module(name, relative_path):
  m = types.ModuleType(name)
  m.__path__ = [os.path.join(repo_root, relative_path)]
  return m


# Inject submodules for all top-level directories
for name in ["anet_framework", "python", "signal", "third_party"]:
  full_name = __name__ + "." + name
  if full_name not in sys.modules:
    sys.modules[full_name] = create_namespace_module(full_name, name)

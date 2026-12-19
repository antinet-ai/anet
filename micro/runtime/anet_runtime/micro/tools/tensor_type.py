"""Single source of truth for Antinet runtime TensorType mappings.

Tools that read tensor buffer bytes as numpy arrays need to know the element
type. Only the TensorTypes with a clean numpy equivalent are mapped; anything
else raises rather than silently guessing a type. Every TensorType has a name,
for reports and error messages.
"""

import numpy as np

from anet_runtime_micro.anet_framework.lite.micro.python import (
  schema_py_generated as anet_runtime,
)

# Antinet runtime buffers are little-endian, so the dtypes are pinned to little-endian
# byte order to keep np.frombuffer correct on any host.
_TO_NUMPY = {
  anet_runtime.TensorType.FLOAT16: np.dtype("<f2"),
  anet_runtime.TensorType.FLOAT32: np.dtype("<f4"),
  anet_runtime.TensorType.FLOAT64: np.dtype("<f8"),
  anet_runtime.TensorType.INT8: np.dtype("<i1"),
  anet_runtime.TensorType.INT16: np.dtype("<i2"),
  anet_runtime.TensorType.INT32: np.dtype("<i4"),
  anet_runtime.TensorType.INT64: np.dtype("<i8"),
  anet_runtime.TensorType.UINT8: np.dtype("<u1"),
  anet_runtime.TensorType.UINT16: np.dtype("<u2"),
  anet_runtime.TensorType.UINT32: np.dtype("<u4"),
  anet_runtime.TensorType.UINT64: np.dtype("<u8"),
}

# TensorType value -> enumerator name.
_NAMES = {
  value: name
  for name, value in vars(anet_runtime.TensorType).items()
  if not name.startswith("_")
}


def name(tensor_type: int) -> str:
  """Return the enumerator name of a Antinet runtime TensorType, e.g. "INT8".

  An unknown value comes back as its number in text.
  """
  return _NAMES.get(tensor_type, str(tensor_type))


def to_numpy(tensor_type: int) -> np.dtype:
  """Return the little-endian numpy dtype for a Antinet runtime TensorType.

  Raises:
    ValueError: if the type has no clean numpy equivalent (e.g. STRING,
        RESOURCE, VARIANT, BFLOAT16, or the sub-byte INT4/UINT4/INT2 types).
  """
  try:
    return _TO_NUMPY[tensor_type]
  except KeyError:
    raise ValueError(
      f"no numpy dtype for Antinet runtime TensorType {name(tensor_type)} "
      f"({tensor_type})"
    )

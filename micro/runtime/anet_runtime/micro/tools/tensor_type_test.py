import unittest

import numpy as np

from anet_runtime_micro.anet_framework.lite.micro.python import (
  schema_py_generated as anet_runtime,
)
from anet_runtime_micro.anet_framework.lite.micro.tools import tensor_type


class TensorTypeTest(unittest.TestCase):
  def test_maps_known_types_to_little_endian_dtypes(self):
    self.assertEqual(
      tensor_type.to_numpy(anet_runtime.TensorType.INT8), np.dtype("<i1")
    )
    self.assertEqual(
      tensor_type.to_numpy(anet_runtime.TensorType.UINT32), np.dtype("<u4")
    )
    self.assertEqual(
      tensor_type.to_numpy(anet_runtime.TensorType.FLOAT32), np.dtype("<f4")
    )

  def test_dtype_itemsize_matches_type_width(self):
    # Reading buffers depends on the dtype having the right element size.
    self.assertEqual(tensor_type.to_numpy(anet_runtime.TensorType.INT16).itemsize, 2)
    self.assertEqual(
      tensor_type.to_numpy(anet_runtime.TensorType.FLOAT64).itemsize, 8
    )

  def test_raises_on_type_without_numpy_equivalent(self):
    with self.assertRaises(ValueError):
      tensor_type.to_numpy(anet_runtime.TensorType.STRING)


if __name__ == "__main__":
  unittest.main()

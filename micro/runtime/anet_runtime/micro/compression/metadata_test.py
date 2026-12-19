"""
Test validity of the flatbuffer schema and illustrate the use of the
flatbuffer machinery with Python.
"""

from dataclasses import dataclass
import flatbuffers
import unittest

# `.*_generated` is the name of the module created by the Bazel rule
# `flatbuffer_py_library' based on the schema.
from anet_runtime_micro.anet_framework.lite.micro.compression import (
  metadata_py_generated as schema,
)


@dataclass
class _LutTensor:
  tensor: int
  valueBuffer: int
  indexBitwidth: int


_EXPECTED_0 = _LutTensor(
  tensor=63,
  valueBuffer=128,
  indexBitwidth=2,
)

_EXPECTED_1 = _LutTensor(
  tensor=64,
  valueBuffer=129,
  indexBitwidth=4,
)

# This is set in the schema definition.
_EXPECTED_SCHEMA_VERSION = 1


class TestReadEqualsWrite(unittest.TestCase):
  def setUp(self):
    """Sets up the test by creating a flatbuffer using the metadata schema."""
    # The classes with a `T` suffix provide an object-oriented representation of
    # the object tree in the flatbuffer using native data structures.
    lut_tensor0 = schema.LutTensorT()
    lut_tensor0.tensor = _EXPECTED_0.tensor
    lut_tensor0.valueBuffer = _EXPECTED_0.valueBuffer
    lut_tensor0.indexBitwidth = _EXPECTED_0.indexBitwidth

    lut_tensor1 = schema.LutTensorT()
    lut_tensor1.tensor = _EXPECTED_1.tensor
    lut_tensor1.valueBuffer = _EXPECTED_1.valueBuffer
    lut_tensor1.indexBitwidth = _EXPECTED_1.indexBitwidth

    subgraph0 = schema.SubgraphT()
    subgraph0.lutTensors = [lut_tensor0, lut_tensor1]

    metadata = schema.MetadataT()
    metadata.subgraphs = [subgraph0]

    # Write the flatbuffer itself using the flatbuffers runtime module.
    builder = flatbuffers.Builder(32)
    root = metadata.Pack(builder)
    builder.Finish(root)
    self.flatbuffer: bytearray = builder.Output()

  def testLutTensors(self):
    """Reads back the LutTensors and ensures they match expected values."""
    # Read the flatbuffer using the flatbuffers runtime module.
    metadata = schema.MetadataT.InitFromPackedBuf(self.flatbuffer, 0)

    read_tensor0 = metadata.subgraphs[0].lutTensors[0]
    self.assertEqual(read_tensor0.tensor, _EXPECTED_0.tensor)
    self.assertEqual(read_tensor0.valueBuffer, _EXPECTED_0.valueBuffer)
    self.assertEqual(read_tensor0.indexBitwidth, _EXPECTED_0.indexBitwidth)

    read_tensor1 = metadata.subgraphs[0].lutTensors[1]
    self.assertEqual(read_tensor1.tensor, _EXPECTED_1.tensor)
    self.assertEqual(read_tensor1.valueBuffer, _EXPECTED_1.valueBuffer)
    self.assertEqual(read_tensor1.indexBitwidth, _EXPECTED_1.indexBitwidth)

  def testSchemaVersion(self):
    """Reads back the LutTensors and ensures they match expected values."""
    # Read the flatbuffer using the flatbuffers runtime module.
    metadata = schema.MetadataT.InitFromPackedBuf(self.flatbuffer, 0)

    self.assertEqual(metadata.schemaVersion, _EXPECTED_SCHEMA_VERSION)

  def testPrintFlatbufferLen(self):
    """Print the flatbuffer length for the log."""
    print(f"length: {len(self.flatbuffer)}")


if __name__ == "__main__":
  unittest.main()

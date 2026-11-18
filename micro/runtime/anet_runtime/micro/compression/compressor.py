"""Compression plugin interface."""

from dataclasses import dataclass
from typing import Protocol

from anet_runtime_micro.anet_framework.lite.micro.compression import decode
from anet_runtime_micro.anet_framework.lite.micro.compression import spec
from anet_runtime_micro.anet_framework.lite.micro.tools import model_editor


class CompressionError(Exception):
  """Raised when compression fails for the reason documented in the message."""

  def __init__(self, message, wrapped_exception=None):
    if wrapped_exception:
      super().__init__(f"{message}: {str(wrapped_exception)}")
    else:
      super().__init__(message)
    self.original_exception = wrapped_exception


@dataclass
class CompressionResult:
  """Result of compressing a tensor.

  Attributes:
    encoded_data: The compressed tensor data (e.g., packed indices for LUT).
    ancillary_data: The complete ancillary data tensor bytes (DCM + type-specific
                    data). This is the full buffer contents for the ancillary
                    tensor.
  """

  encoded_data: bytes
  ancillary_data: bytes


class Compressor(Protocol):
  """Protocol that compression plugins must implement.

  Each compression method (LUT, Huffman, Pruning) provides a class implementing
  this protocol. The compress() function uses duck typing to call the plugin.
  """

  @property
  def decode_type(self) -> decode.DecodeType:
    """The DecodeType constant for this compression method."""
    ...

  def compress(
    self,
    tensor: model_editor.Tensor,
    method: spec.CompressionMethod,
  ) -> CompressionResult:
    """Compress a tensor according to the specified method.

    Args:
      tensor: The tensor to compress. Must have data (tensor.array is not None)
              and quantization parameters for axis inference.
      method: The compression method spec (e.g., LookUpTableCompression).

    Returns:
      CompressionResult with encoded tensor data and ancillary data bytes.

    Raises:
      CompressionError: If compression fails (e.g., too many unique values
                        for specified bitwidth, missing quantization, etc.).
    """
    ...

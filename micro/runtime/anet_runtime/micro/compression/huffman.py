"""Huffman compression plugin (stub).

This module provides a placeholder for Huffman compression using Xtensa-format
decode tables. The actual implementation is not yet available.

Supported tensor types (when implemented): INT8, INT16
"""

from anet_runtime_micro.anet_framework.lite.micro.compression import compressor
from anet_runtime_micro.anet_framework.lite.micro.compression import decode
from anet_runtime_micro.anet_framework.lite.micro.compression import spec
from anet_runtime_micro.anet_framework.lite.micro.tools import model_editor


class HuffmanCompressor(compressor.Compressor):
  """Huffman compression plugin (stub).

  This stub exists to validate the plugin architecture. The actual Huffman
  compression algorithm using Xtensa-format decode tables is not yet
  implemented.
  """

  @property
  def decode_type(self) -> decode.DecodeType:
    """Returns DecodeType.HUFFMAN."""
    return decode.DecodeType.HUFFMAN

  def compress(
    self,
    tensor: model_editor.Tensor,
    method: spec.CompressionMethod,
  ) -> compressor.CompressionResult:
    """Compress a tensor using Huffman encoding.

    Args:
      tensor: The tensor to compress.
      method: Must be a HuffmanCompression instance.

    Returns:
      CompressionResult (not implemented).

    Raises:
      CompressionError: Always, since this is a stub.
    """
    raise compressor.CompressionError(
      "Huffman compression not yet implemented. "
      "This stub exists to validate the plugin architecture."
    )

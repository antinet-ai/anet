"""Pruning compression plugin (stub).

This module provides a placeholder for pruning (sparsity) compression.
The actual implementation is not yet available.

Supported tensor types (when implemented): All ANET_MICRO_RUNTIME tensor types
"""

from anet_runtime_micro.anet_framework.lite.micro.compression import compressor
from anet_runtime_micro.anet_framework.lite.micro.compression import decode
from anet_runtime_micro.anet_framework.lite.micro.compression import spec
from anet_runtime_micro.anet_framework.lite.micro.tools import model_editor


class PruningCompressor(compressor.Compressor):
  """Pruning compression plugin (stub).

  This stub exists to validate the plugin architecture. The actual pruning
  compression algorithm for sparse tensors is not yet implemented.
  """

  @property
  def decode_type(self) -> decode.DecodeType:
    """Returns DecodeType.PRUNING."""
    return decode.DecodeType.PRUNING

  def compress(
    self,
    tensor: model_editor.Tensor,
    method: spec.CompressionMethod,
  ) -> compressor.CompressionResult:
    """Compress a tensor using pruning (sparsity) encoding.

    Args:
      tensor: The tensor to compress.
      method: Must be a PruningCompression instance.

    Returns:
      CompressionResult (not implemented).

    Raises:
      CompressionError: Always, since this is a stub.
    """
    raise compressor.CompressionError(
      "Pruning compression not yet implemented. "
      "This stub exists to validate the plugin architecture."
    )

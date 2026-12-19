"""Operator inputs that must stay constant.

Compression replaces a constant tensor with the output of a DECODE
operator. That output has no buffer in the model, so it lives in the
arena and holds no values until DECODE runs in Invoke. A kernel that
reads an input in Prepare checks it with IsConstantTensor and returns an
error when the input is not constant, and the model fails to prepare.

The table lists the inputs that the portable kernels check this way.
Each is a shape or parameter that the converter stores as a constant.
Some optimized kernels read more inputs in Prepare, weights among them,
and a few read weights without a check. The table leaves those out.
They apply to one target, and refusing them would block compression of
convolution filters on every other target.
"""

from dataclasses import dataclass

from anet_runtime_micro.anet_framework.lite.micro.python import (
  schema_py_generated as anet_runtime,
)
from anet_runtime_micro.anet_framework.lite.micro.tools import model_editor


# Input names, keyed by (builtin operator, input position).
_REQUIRED_INPUTS: dict[tuple[int, int], str] = {
  (anet_runtime.BuiltinOperator.PAD, 1): "paddings",
  (anet_runtime.BuiltinOperator.PADV2, 1): "paddings",
  (anet_runtime.BuiltinOperator.TRANSPOSE, 1): "perm",
  (anet_runtime.BuiltinOperator.STRIDED_SLICE, 1): "begin",
  (anet_runtime.BuiltinOperator.STRIDED_SLICE, 2): "end",
  (anet_runtime.BuiltinOperator.STRIDED_SLICE, 3): "strides",
  (anet_runtime.BuiltinOperator.EXPAND_DIMS, 1): "axis",
  (anet_runtime.BuiltinOperator.FILL, 0): "dims",
  (anet_runtime.BuiltinOperator.BROADCAST_TO, 1): "shape",
  (anet_runtime.BuiltinOperator.SPLIT, 0): "axis",
  (anet_runtime.BuiltinOperator.SPLIT_V, 2): "axis",
  (anet_runtime.BuiltinOperator.RESIZE_BILINEAR, 1): "size",
  (anet_runtime.BuiltinOperator.RESIZE_NEAREST_NEIGHBOR, 1): "size",
}


@dataclass(frozen=True)
class Use:
  """A tensor's use as an input that must stay constant.

  One Use covers every operator of the same type that reads the
  tensor at the same input position, e.g. all PAD operators that take
  it as paddings.

  Attributes:
    operators: Indices of the operators within their subgraph.
    operator_name: Display name of the operator, e.g. "PAD".
    position: The input position the tensor occupies.
    input_name: The input's name in the kernel, e.g. "paddings".
  """

  operators: tuple[int, ...]
  operator_name: str
  position: int
  input_name: str

  def describe(self) -> str:
    """Describes the use in one line for an error message."""
    where = model_editor.describe_operators(list(self.operators))
    return (
      f"{self.operator_name} rejects a non-constant "
      f"{self.input_name!r} at input {self.position} ({where})"
    )


def find_uses(
  subgraph: model_editor.Subgraph, tensor: model_editor.Tensor
) -> list[Use]:
  """Finds the operator inputs that need a tensor to stay constant.

  Args:
    subgraph: The subgraph holding the tensor.
    tensor: The tensor to examine.

  Returns:
    A Use for each operator type and input position whose kernel reads
    the tensor in Prepare. A non-empty list means the tensor cannot be
    compressed.
  """
  groups: dict[tuple[str, int], list[int]] = {}
  input_names: dict[tuple[str, int], str] = {}
  for operator in subgraph.operators:
    for position, operand in enumerate(operator.inputs):
      if operand is not tensor:
        continue
      input_name = _REQUIRED_INPUTS.get((operator.opcode, position))
      if input_name is None:
        continue
      key = (operator.opcode_name, position)
      groups.setdefault(key, []).append(operator.index)
      input_names[key] = input_name

  return [
    Use(
      operators=tuple(operators),
      operator_name=name,
      position=position,
      input_name=input_names[(name, position)],
    )
    for (name, position), operators in groups.items()
  ]

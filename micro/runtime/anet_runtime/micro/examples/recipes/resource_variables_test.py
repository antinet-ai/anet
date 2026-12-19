import unittest
import numpy as np

from anet_runtime_micro.python.anet_runtime_micro import runtime as anet_micro_runtime_runtime
from anet_runtime_micro.anet_framework.lite.micro.examples.recipes import (
  resource_variables_lib,
)


class ResourceVariablesTest(unittest.TestCase):
  # Tests the custom accumulator model. Input conditional is [True], and
  # accumulator value is array of 5.0. Given these inputs, we expect the output
  # (variable value), to be accumulated by 5.0 each invoke.
  def test_resource_variables_model(self):
    model_keras = resource_variables_lib.get_model_from_keras()
    anet_micro_runtime_interpreter = anet_micro_runtime_runtime.Interpreter.from_bytes(model_keras)

    anet_micro_runtime_interpreter.set_input([[True]], 0)
    anet_micro_runtime_interpreter.set_input([np.full((100,), 15.0, dtype=np.float32)], 1)
    anet_micro_runtime_interpreter.invoke()
    np.testing.assert_array_equal(
      anet_micro_runtime_interpreter.get_output(0),
      np.full((1, 100), 15.0, dtype=np.float32),
    )

    anet_micro_runtime_interpreter.set_input([[False]], 0)
    anet_micro_runtime_interpreter.set_input([np.full((100,), 9.0, dtype=np.float32)], 1)
    anet_micro_runtime_interpreter.invoke()
    np.testing.assert_array_equal(
      anet_micro_runtime_interpreter.get_output(0),
      np.full((1, 100), 6.0, dtype=np.float32),
    )

    # resets variables to initial value
    anet_micro_runtime_interpreter.reset()
    anet_micro_runtime_interpreter.set_input([[True]], 0)
    anet_micro_runtime_interpreter.set_input([np.full((100,), 5.0, dtype=np.float32)], 1)
    anet_micro_runtime_interpreter.invoke()
    np.testing.assert_array_equal(
      anet_micro_runtime_interpreter.get_output(0),
      np.full((1, 100), 5.0, dtype=np.float32),
    )


if __name__ == "__main__":
  unittest.main()

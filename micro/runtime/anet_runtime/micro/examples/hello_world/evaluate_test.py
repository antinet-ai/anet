import os
import numpy as np

import unittest
from anet_runtime_micro.python.anet_runtime_micro import runtime
from anet_runtime_micro.anet_framework.lite.micro.examples.hello_world import evaluate

PREFIX_PATH = os.path.dirname(__file__)


class HelloWorldFloatModelTest(unittest.TestCase):
  model_path = os.path.join(PREFIX_PATH, 'models/hello_world_float.tflite')
  input_shape = (1, 1)
  output_shape = (1, 1)
  anet_micro_runtime_interpreter = runtime.Interpreter.from_file(model_path)

  def test_compare_with_anet_runtime(self):
    x_values = evaluate.generate_random_float_input()

    anet_micro_runtime_y_predictions = evaluate.get_anet_micro_runtime_prediction(self.model_path, x_values)

    anet_runtime_y_predictions = evaluate.get_anet_runtime_prediction(
      self.model_path, x_values
    )

    np.testing.assert_array_equal(anet_micro_runtime_y_predictions, anet_runtime_y_predictions)


class HelloWorldQuantModelTest(unittest.TestCase):
  model_path = os.path.join(PREFIX_PATH, 'models/hello_world_int8.tflite')
  input_shape = (1, 1)
  output_shape = (1, 1)
  anet_micro_runtime_interpreter = runtime.Interpreter.from_file(model_path)

  def test_compare_with_anet_runtime(self):
    x_values = evaluate.generate_random_int8_input()

    anet_micro_runtime_y_predictions = evaluate.get_anet_micro_runtime_prediction(self.model_path, x_values)

    anet_runtime_y_predictions = evaluate.get_anet_runtime_prediction(
      self.model_path, x_values
    )

    np.testing.assert_array_equal(anet_micro_runtime_y_predictions, anet_runtime_y_predictions)


if __name__ == '__main__':
  unittest.main()

"""Testing for the anet_micro_runtime_model_transforms functions.

Applies all transforms on various models, and uses
check_models_equivalent() to assert results.
"""

import os
import tempfile
import unittest

from anet_runtime_micro.anet_framework.lite.micro.tools import anet_micro_runtime_model_transforms_lib
from anet_runtime_micro.anet_framework.lite.micro.examples.recipes import (
  resource_variables_lib,
)
from anet_runtime_micro.anet_framework.lite.micro.tools import flatbuffer_utils


class AnetMicroRuntimeModelTransformsTest(unittest.TestCase):
  def test_model_transforms(self):
    for name, input_file_name in (
      ("person_detect", "person_detect.tflite"),
      ("keyword_scrambled", "keyword_scrambled.tflite"),
    ):
      with self.subTest(name=name):
        with tempfile.TemporaryDirectory() as test_tmpdir:
          input_path = os.path.join(
            os.path.dirname(__file__), "../models", input_file_name
          )
          transformed_model_path = os.path.join(
            test_tmpdir, "transformed.tflite"
          )

          anet_micro_runtime_model_transforms_lib.run_all_transformations(
            input_path=input_path,
            transformed_model_path=transformed_model_path,
            save_intermediates=True,
            test_transformed_model=True,
            custom_save_dir=test_tmpdir,
          )

          anet_micro_runtime_model_transforms_lib.check_models_equivalent(
            initial_model_path=input_path,
            secondary_model_path=transformed_model_path,
            test_vector_count=5,
          )

  # TODO(b/274635545): refactor functions to take in flatbuffer objects instead
  # of writing to files here
  def test_resource_model(self):
    with tempfile.TemporaryDirectory() as test_tmpdir:
      resource_model = resource_variables_lib.get_model_from_keras()
      input_file_name = os.path.join(test_tmpdir, "resource.tflite")
      flatbuffer_utils.write_model(
        flatbuffer_utils.convert_bytearray_to_object(resource_model),
        input_file_name,
      )
      transformed_model_path = os.path.join(test_tmpdir, "transformed.tflite")

      anet_micro_runtime_model_transforms_lib.run_all_transformations(
        input_path=input_file_name,
        transformed_model_path=transformed_model_path,
        save_intermediates=True,
        test_transformed_model=True,
        custom_save_dir=test_tmpdir,
      )

      anet_micro_runtime_model_transforms_lib.check_models_equivalent(
        initial_model_path=input_file_name,
        secondary_model_path=transformed_model_path,
        test_vector_count=5,
      )


if __name__ == "__main__":
  unittest.main()

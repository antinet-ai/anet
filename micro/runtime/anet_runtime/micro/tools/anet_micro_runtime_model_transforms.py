"""Runs ANET_MICRO_RUNTIME specific transformations to reduce model size on a .tflite model."""

import argparse
import logging

from anet_runtime_micro.anet_framework.lite.micro.tools import anet_micro_runtime_model_transforms_lib

# Usage information:
# Default:
#   `bazel run anet_runtime/micro/tools:anet_micro_runtime_model_transforms -- \
#     --input_model_path=</path/to/my_model.tflite>`
# output will be located at: /path/to/my_model_anet_micro_runtime_optimized.tflite


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--input_model_path",
    required=True,
    help=".tflite input model path",
  )
  parser.add_argument(
    "--save_intermediate_models",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
      "optional config to save models between different transforms. Models are"
      " saved to a /tmp/ directory and tested at each stage."
    ),
  )
  parser.add_argument(
    "--test_transformed_model",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
      "optional config to enable/disable testing models on random data and"
      " asserting equivalent output."
    ),
  )
  parser.add_argument(
    "--output_model_path",
    default=None,
    help=(
      ".tflite output path. Leave blank if same as input+_anet_micro_runtime_optimized.tflite"
    ),
  )
  args, _ = parser.parse_known_args()

  output_model_path = args.output_model_path or (
    args.input_model_path.split(".tflite")[0] + "_anet_micro_runtime_optimized.tflite"
  )

  logging.info("\n--Running ANET_MICRO_RUNTIME optimizations on: %s", args.input_model_path)
  anet_micro_runtime_model_transforms_lib.run_all_transformations(
    args.input_model_path,
    output_model_path,
    args.save_intermediate_models,
    args.test_transformed_model,
  )


if __name__ == "__main__":
  main()

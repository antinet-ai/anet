"""Tool to re-align the anet_runtime flatbuffer via the C++ flatbuffer api."""

import sys

from anet_runtime_micro.anet_framework.lite.micro.tools import (
  anet_runtime_flatbuffer_align_wrapper,
)


def main(argv):
  try:
    input_model_path = argv[1]
    output_model_path = argv[2]
  except IndexError:
    print('usage: ', argv[0], ' <input anet_runtime> <output anet_runtime>\n')
  else:
    anet_runtime_flatbuffer_align_wrapper.align_anet_runtime_model(
      input_model_path, output_model_path
    )


if __name__ == '__main__':
  main(sys.argv)

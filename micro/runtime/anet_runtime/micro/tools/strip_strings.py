r"""Strips all nonessential strings from a Antinet runtime file."""

import argparse

from anet_runtime_micro.anet_framework.lite.micro.tools import flatbuffer_utils


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument(
    '--input_anet_runtime_file',
    required=True,
    help='Full path name to the input Antinet runtime file.',
  )
  parser.add_argument(
    '--output_anet_runtime_file',
    required=True,
    help='Full path name to the output stripped Antinet runtime file.',
  )
  args, _ = parser.parse_known_args()

  model = flatbuffer_utils.read_model(args.input_anet_runtime_file)
  flatbuffer_utils.strip_strings(model)
  flatbuffer_utils.write_model(model, args.output_anet_runtime_file)


if __name__ == '__main__':
  main()

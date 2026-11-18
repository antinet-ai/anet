#!/usr/bin/env python3

"""
A filter that expands Bazel workspace stamp variables.

For example, the input steam:

    This build was compiled at {BUILD_DATE}.

is expanded into the output stream:

    This build was compiled at 2023-02-10T14:15.

Stamp variable key-value pairs are read from all files passed as positional
arguments. These files are typically bazel-out/stable-status.txt and
bazel-out/volatile-status.txt. See the Bazel documentation for the option
--workspace_status_command.
"""

import os
import sys


def read_stamps(file):
  """Return a dictionary of key-value pairs read from a stamp file.

  These files are typically bazel-out/stable-status.txt and
  bazel-out/volatile-status.txt. See the Bazel documentation for the option
  --workspace_status_command."""

  stamps = {}
  for line in file:
    try:
      key, value = line.split(" ", maxsplit=1)
      stamps[key] = value.strip()
    except ValueError:
      pass  # Skip blank lines, etc.

  return stamps


def expand(istream, ostream, stamps):
  """Write istream to ostream, expanding placeholders like {KEY}."""
  for line in istream:
    for key, value in stamps.items():
      line = line.replace(f"{{{key}}}", value)
    ostream.write(line)


def _main():
  """Stamp variables are read from all files passed as positional arguments."""
  stamps = {}
  for name in sys.argv[1:]:
    if os.path.exists(name):
      with open(name) as f:
        stamps.update(read_stamps(f))

  expand(sys.stdin, sys.stdout, stamps)

  sys.exit(0)


if __name__ == "__main__":
  _main()

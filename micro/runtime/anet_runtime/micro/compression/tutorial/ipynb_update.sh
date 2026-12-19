#!/bin/sh

# Copy the notebook generated from the tutorial's markdown source into the
# source tree as the saved notebook. Build actions cannot write to the source
# tree, but executables started by `bazel run` can, so run this via the bazel
# target ":ipynb.update":
#
#   bazel run //anet_runtime/micro/compression/tutorial:ipynb.update
#
# See the bazel target ":ipynb".

set -e

generated="$1"
saved="$BUILD_WORKSPACE_DIRECTORY/anet_runtime/micro/compression/tutorial/mnist_compression_tutorial.ipynb"

cp "$generated" "$saved"
# Bazel outputs are read-only, and cp keeps the mode.
chmod 664 "$saved"

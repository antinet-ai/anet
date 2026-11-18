#!/bin/sh

# Ensure the consistency between the tutorial's markdown source and the
# notebook generated from it that has been saved to git. Regenerate the
# notebook and compare it to the saved version. Fail the test (return 1) if
# they are not identical. See the bazel target ":ipynb".

set -e

saved="$1"
generated="$2"

if diff -q "$saved" "$generated"
then
    exit 0
else
    cat <<HERE
    FAILURE: "$(basename "$saved")" in the source tree does not match the
    notebook generated from the current "mnist_compression_tutorial.md". Run

        bazel run //anet_runtime/micro/compression/tutorial:ipynb.update

    to update "$(basename "$saved")", and commit the changes to git. See the
    target ":ipynb" for more detail.
HERE
    exit 1
fi

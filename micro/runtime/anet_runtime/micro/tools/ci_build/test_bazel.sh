#!/usr/bin/env bash
set -ex
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR=${SCRIPT_DIR}/../../../../..
cd "${ROOT_DIR}"

BAZEL_CONFIG=${1:-ci}
TARGETS=${2:-//...}

bazel test --config=${BAZEL_CONFIG} -- ${TARGETS}
BAZEL_CONFIG=${BAZEL_CONFIG} "${SCRIPT_DIR}/test_generated_files.sh"

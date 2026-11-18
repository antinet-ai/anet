#!/usr/bin/env bash
set -ex
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR=${SCRIPT_DIR}/../../../../..
cd "${ROOT_DIR}"

bazel test //... \
  --//:with_compression \
  --config=ci \
  --config=msan \
  --build_tag_filters=-nomsan \
  --test_tag_filters=-nomsan

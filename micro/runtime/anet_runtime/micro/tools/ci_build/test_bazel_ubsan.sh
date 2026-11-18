#!/usr/bin/env bash
set -ex
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR=${SCRIPT_DIR}/../../../../..
cd "${ROOT_DIR}"

bazel test //... \
  --config=ci \
  --config=ubsan \
  --build_tag_filters=-noubsan \
  --test_tag_filters=-noubsan

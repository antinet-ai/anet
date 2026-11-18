#!/usr/bin/env bash
# On-demand schema sync script for standalone ANET_MICRO_RUNTIME.
# Downloads the canonical schema.fbs and regenerates schema_generated.h and schema_py_generated.py.
# See header comments in builtin_op_data.h and flatbuffer_conversions.h for syncing C++ files.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${SCRIPT_DIR}/../../../.."
cd "${ROOT_DIR}"

SCHEMA_URL="removed-link"
TARGET_FBS="anet_runtime/micro/schema/schema.fbs"

echo "Downloading schema.fbs from ${SCHEMA_URL}..."
curl -fsSL "${SCHEMA_URL}" -o "${TARGET_FBS}"

echo "Generating C++ and Python FlatBuffers bindings..."
bazel build //anet_runtime/micro/schema:schema_fbs_srcs //anet_runtime/micro/python:schema_py

if [ -f "bazel-bin/anet_runtime/micro/schema/schema_generated.h" ]; then
  cp -f bazel-bin/anet_runtime/micro/schema/schema_generated.h anet_runtime/micro/schema/schema_generated.h
  echo "Updated anet_runtime/micro/schema/schema_generated.h"
fi

if [ -f "bazel-bin/anet_runtime/micro/python/schema_py_generated.py" ]; then
  cp -f bazel-bin/anet_runtime/micro/python/schema_py_generated.py anet_runtime/micro/python/schema_py_generated.py
  echo "Updated anet_runtime/micro/python/schema_py_generated.py"
fi

echo "Schema sync completed successfully."

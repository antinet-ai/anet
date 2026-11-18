#!/usr/bin/env bash
set -ex

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR=${SCRIPT_DIR}/../../../../..
cd "${ROOT_DIR}"

BAZEL_BIN=${BAZEL:-$(command -v bazel 2>/dev/null || echo "bazel")}

BAZEL_FLAGS="--config=_ci_base"

# Ensure Bazel server shuts down cleanly when run inside ephemeral containers
trap '${BAZEL_BIN} shutdown >/dev/null 2>&1 || true' EXIT

# Run Hexagon DSP (v66) smoke test, core smoke tests, and operator kernel suite in a unified invocation
${BAZEL_BIN} test ${BAZEL_FLAGS} --config=hexagon-env \
  //anet_runtime/micro/tools/toolchains/hexagon:smoke_test_hexagon \
  //anet_runtime/micro:core_hexagon_smoke_tests \
  //anet_runtime/micro/kernels:kernel_hexagon_tests

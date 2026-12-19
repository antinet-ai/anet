#!/usr/bin/env bash
set -ex

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR=${SCRIPT_DIR}/../../../../..
cd "${ROOT_DIR}"

# Ensure FVP binary is on PATH if running in Corstone-300 docker container
if [ -d "/opt/arm/fvp/models/Linux64_GCC-9.3" ]; then
  export PATH="/opt/arm/fvp/models/Linux64_GCC-9.3:${PATH}"
fi

BAZEL_BIN=${BAZEL:-$(command -v bazel 2>/dev/null || echo "bazel")}

BAZEL_FLAGS="--config=_ci_base"

# Ensure Bazel server shuts down cleanly when run inside ephemeral containers
trap '${BAZEL_BIN} shutdown >/dev/null 2>&1 || true' EXIT

# Run Corstone-300 + Ethos-U55 smoke test, core tests, operator kernels, and end-to-end vision model in a single unified invocation
${BAZEL_BIN} test ${BAZEL_FLAGS} --config=corstone-env \
  //anet_runtime/micro/tools/toolchains/arm/corstonefvp:smoke_test_corstone300 \
  //anet_runtime/micro/tools/toolchains/arm/corstonefvp:corstone_exit_code_test \
  //anet_runtime/micro:core_corstone300_smoke_tests \
  //anet_runtime/micro/kernels:kernel_corstone300_tests \
  //anet_runtime/micro/examples/person_detection:person_detection_test_corstone300


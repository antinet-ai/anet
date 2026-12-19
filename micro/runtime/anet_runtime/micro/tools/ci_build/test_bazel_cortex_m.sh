#!/usr/bin/env bash
set -ex

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR=${SCRIPT_DIR}/../../../../..
cd "${ROOT_DIR}"

BAZEL_BIN=${BAZEL:-$(which bazelisk 2>/dev/null || which bazel 2>/dev/null || echo "bazel")}
BAZEL_FLAGS="--config=_ci_base"

# Run Cortex-M smoke tests (M0, M4, M55), Cortex-M4/M55 core & kernel suites,
# person_detection, and SeaNet integration tests in a unified invocation
${BAZEL_BIN} test ${BAZEL_FLAGS} \
  //anet_runtime/micro/tools/toolchains/arm:smoke_test_cortex_m0 \
  //anet_runtime/micro/tools/toolchains/arm:smoke_test_cortex_m4 \
  //anet_runtime/micro/tools/toolchains/arm:smoke_test_cortex_m55 \
  //anet_runtime/micro/tools/toolchains/arm:qemu_exit_code_test \
  //anet_runtime/micro:core_cortex_m0_smoke_tests \
  //anet_runtime/micro/kernels:kernel_cortex_m0_smoke_tests \
  //anet_runtime/micro:core_cortex_m4_tests \
  //anet_runtime/micro/kernels:kernel_cortex_m4_tests \
  //anet_runtime/micro/examples/person_detection:person_detection_test_cortex_m4 \
  //anet_runtime/micro/integration_tests/seanet:seanet_cortex_m4_tests \
  //anet_runtime/micro:core_cortex_m55_tests \
  //anet_runtime/micro/kernels:kernel_cortex_m55_tests \
  //anet_runtime/micro/examples/person_detection:person_detection_test_cortex_m55 \
  //anet_runtime/micro/integration_tests/seanet:seanet_cortex_m55_tests

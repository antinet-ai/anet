#!/usr/bin/env bash
set -ex

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR=${SCRIPT_DIR}/../../../../..
cd "${ROOT_DIR}"

TARGET_CORE="${1:-hifi5}"

BAZEL_BIN=${BAZEL:-$(which bazelisk 2>/dev/null || which bazel 2>/dev/null || echo "bazel")}
BAZEL_FLAGS="--config=_ci_base"

# Ensure host libstdc++ takes precedence over older sysroot libraries in the Xtensa container
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

# Ensure Xtensa tools are on PATH if installed in the standard container path
if [ -d "/opt/xtensa/XtDevTools/install/tools/RI-2022.9-linux/XtensaTools/bin" ]; then
  export PATH="/opt/xtensa/XtDevTools/install/tools/RI-2022.9-linux/XtensaTools/bin:${PATH}"
fi

# Ensure Bazel server shuts down cleanly when run inside ephemeral containers
trap '${BAZEL_BIN} shutdown >/dev/null 2>&1 || true' EXIT

TARGETS=()

if [[ "${TARGET_CORE}" == "hifi5" || "${TARGET_CORE}" == "all" ]]; then
  TARGETS+=(
    //anet_runtime/micro/tools/toolchains/xtensa:smoke_test_xtensa_hifi5
    //anet_runtime/micro:core_xtensa_hifi5_smoke_tests
    //anet_runtime/micro/kernels:kernel_xtensa_hifi5_smoke_tests
    //anet_runtime/micro/examples/person_detection:person_detection_test_xtensa_hifi5
    //anet_runtime/micro/integration_tests/seanet:seanet_xtensa_hifi5_tests
  )
fi

if [[ "${TARGET_CORE}" == "hifi3z" || "${TARGET_CORE}" == "all" ]]; then
  TARGETS+=(
    //anet_runtime/micro/tools/toolchains/xtensa:smoke_test_xtensa_hifi3z
    //anet_runtime/micro:core_xtensa_hifi3z_smoke_tests
    //anet_runtime/micro/kernels:kernel_xtensa_hifi3z_smoke_tests
    //anet_runtime/micro/examples/person_detection:person_detection_test_xtensa_hifi3z
    //anet_runtime/micro/integration_tests/seanet:seanet_xtensa_hifi3z_tests
  )
fi

if [[ "${TARGET_CORE}" == "fusion_f1" || "${TARGET_CORE}" == "all" ]]; then
  TARGETS+=(
    //anet_runtime/micro/tools/toolchains/xtensa:smoke_test_xtensa_fusion_f1
    //anet_runtime/micro:core_xtensa_fusion_f1_smoke_tests
    //anet_runtime/micro/kernels:kernel_xtensa_fusion_f1_smoke_tests
  )
fi

if [[ "${TARGET_CORE}" == "vision_p6" || "${TARGET_CORE}" == "all" ]]; then
  TARGETS+=(
    //anet_runtime/micro/tools/toolchains/xtensa:smoke_test_xtensa_vision_p6
    //anet_runtime/micro:core_xtensa_vision_p6_smoke_tests
    //anet_runtime/micro/kernels:kernel_xtensa_vision_p6_smoke_tests
  )
fi

${BAZEL_BIN} test ${BAZEL_FLAGS} --config=xtensa-env "${TARGETS[@]}"

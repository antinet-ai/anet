#!/usr/bin/env bash
set -ex

ANET_FRAMEWORK_ROOT=${1}
EXTERNAL_DIR=${2}

ROOT_DIR="$(pwd)/${ANET_FRAMEWORK_ROOT}"

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

EXAMPLES="-e hello_world -e micro_speech -e person_detection"

MAKEFILE=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/Makefile
make -f ${MAKEFILE} config_info ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT}
make -f ${MAKEFILE} clean clean_downloads ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT}

TEST_OUTPUT_DIR_CMSIS="$(mktemp -d)"

readable_run \
  python3 ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/project_generation/create_anet_micro_runtime_tree.py \
  --makefile_options="TARGET=cortex_m_generic OPTIMIZED_KERNEL_DIR=cmsis_nn TARGET_ARCH=project_generation ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}" \
  "${TEST_OUTPUT_DIR_CMSIS}" \
  ${EXAMPLES}

readable_run \
  cp ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/project_generation/Makefile "${TEST_OUTPUT_DIR_CMSIS}"

pushd "${TEST_OUTPUT_DIR_CMSIS}" >/dev/null

PATH="${PATH}:${ROOT_DIR}anet_runtime/micro/tools/make/downloads/gcc_embedded/bin" \
  readable_run \
  make $(get_parallel_jobs) BUILD_TYPE=cmsis_nn ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT}

popd >/dev/null

rm -rf "${TEST_OUTPUT_DIR_CMSIS}"

# Test that anet_micro_runtime tree creation works even from inside ANET_FRAMEWORK_ROOT directory.
pushd "${ROOT_DIR}" >/dev/null
TEST_OUTPUT_DIR="$(mktemp -d)"
readable_run \
  python3 anet_runtime/micro/tools/project_generation/create_anet_micro_runtime_tree.py \
  --makefile_options="TARGET=cortex_m_generic OPTIMIZED_KERNEL_DIR=cmsis_nn TARGET_ARCH=cortex-m4" \
  "${TEST_OUTPUT_DIR}"
rm -rf "${TEST_OUTPUT_DIR}"
popd >/dev/null

#!/usr/bin/env bash
# CI test with compression enabled for hifi5

set -ex
set -x
pwd

if [[ "${1:-}" == "EXTERNAL" || "${1:-}" == "INTERNAL" ]]; then
  TEST_MODE="${1}"
  ANET_FRAMEWORK_ROOT="${2:-}"
  EXTERNAL_DIR="${3:-}"
else
  ANET_FRAMEWORK_ROOT="${1:-}"
  TEST_MODE="${2:-EXTERNAL}"
  EXTERNAL_DIR="${3:-}"
fi
MAKEFILE=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/Makefile

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

TARGET=xtensa
TARGET_ARCH=hifi5
OPTIMIZED_KERNEL_DIR=xtensa
XTENSA_CORE=PRD_H5_RDO_07_01_2022

COMMON_ARGS="ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR} TARGET=${TARGET} TARGET_ARCH=${TARGET_ARCH} OPTIMIZED_KERNEL_DIR=${OPTIMIZED_KERNEL_DIR} XTENSA_CORE=${XTENSA_CORE}"

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} USE_ANET_MICRO_RUNTIME_COMPRESSION=yes config_info

readable_run make -f ${MAKEFILE} $(get_parallel_jobs) ${COMMON_ARGS} USE_ANET_MICRO_RUNTIME_COMPRESSION=yes microlite
readable_run make -f ${MAKEFILE} $(get_parallel_jobs) ${COMMON_ARGS} USE_ANET_MICRO_RUNTIME_COMPRESSION=yes \
  test_kernel_conv_test \
  test_kernel_depthwise_conv_test \
  test_kernel_fully_connected_test \
  test_kernel_transpose_conv_test \
  test_kernel_concatenation_test \
  test_kernel_decompress_test \
  test_micro_interpreter_test \
  test_recording_micro_allocator_test \
  test_micro_resource_variable_test

readable_run make -f ${MAKEFILE} \
  $(get_parallel_jobs) \
  ${COMMON_ARGS} \
  GENERIC_BENCHMARK_MODEL_PATH=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/models/person_detect.tflite \
  USE_ANET_MICRO_RUNTIME_COMPRESSION=yes \
  run_anet_micro_runtime_benchmark

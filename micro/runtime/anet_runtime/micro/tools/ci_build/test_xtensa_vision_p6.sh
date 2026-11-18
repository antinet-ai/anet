#!/usr/bin/env bash
set -ex
pwd

if [[ "${1:-}" == "RUN_TESTS" || "${1:-}" == "RUN_NO_TESTS" ]]; then
  TEST_MODE="${1}"
  ANET_FRAMEWORK_ROOT="${2:-}"
  EXTERNAL_DIR="${3:-}"
else
  ANET_FRAMEWORK_ROOT="${1:-}"
  TEST_MODE="${2:-RUN_TESTS}"
  EXTERNAL_DIR="${3:-}"
fi

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

MAKEFILE=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/Makefile
COMMON_ARGS="TARGET=xtensa TARGET_ARCH=vision_p6 OPTIMIZED_KERNEL_DIR=xtensa XTENSA_CORE=P29A_VP6 ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}"
if [[ ${TEST_MODE} == "RUN_TESTS" ]]; then
  COMMON_ARGS="${COMMON_ARGS} GENERIC_BENCHMARK_MODEL_PATH=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/models/person_detect.tflite"
fi

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} config_info

if [[ ${TEST_MODE} == "RUN_TESTS" ]]; then
  readable_run make -f ${MAKEFILE} ${COMMON_ARGS} $(get_parallel_jobs) test

  # run generic benchmark
  readable_run make -f ${MAKEFILE} ${COMMON_ARGS} $(get_parallel_jobs) run_anet_micro_runtime_benchmark
else
  readable_run make -f ${MAKEFILE} ${COMMON_ARGS} $(get_parallel_jobs) build
fi

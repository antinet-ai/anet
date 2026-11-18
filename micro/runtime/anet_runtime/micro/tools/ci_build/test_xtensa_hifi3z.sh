#!/usr/bin/env bash
set -ex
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

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

MAKEFILE=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/Makefile
COMMON_ARGS="TARGET=xtensa TARGET_ARCH=hifi3 OPTIMIZED_KERNEL_DIR=xtensa XTENSA_CORE=P29A_HiFi3z ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}"

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} config_info

# optional command line parameter "INTERNAL" uses internal test code
if [[ ${TEST_MODE} == "INTERNAL" ]]; then
  readable_run make -f ${MAKEFILE} ${COMMON_ARGS} $(get_parallel_jobs) test

  readable_run make -f ${MAKEFILE} \
    ${COMMON_ARGS} \
    $(get_parallel_jobs) test_integration_tests_seanet_conv_test

  readable_run make -f ${MAKEFILE} \
    ${COMMON_ARGS} \
    $(get_parallel_jobs) test_integration_tests_seanet_add_test

  readable_run make -f ${MAKEFILE} \
    ${COMMON_ARGS} \
    $(get_parallel_jobs) test_integration_tests_seanet_leaky_relu_test
else
  BENCHMARK_ARGS="${COMMON_ARGS} GENERIC_BENCHMARK_MODEL_PATH=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/models/person_detect.tflite"
  readable_run make -f ${MAKEFILE} ${BENCHMARK_ARGS} $(get_parallel_jobs) test

  # run generic benchmark
  readable_run make -f ${MAKEFILE} ${BENCHMARK_ARGS} $(get_parallel_jobs) run_anet_micro_runtime_benchmark
fi

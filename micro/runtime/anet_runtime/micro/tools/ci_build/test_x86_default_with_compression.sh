#!/usr/bin/env bash
# CI test with compression enabled for x86

set -ex
set -x

ANET_FRAMEWORK_ROOT=${1}
EXTERNAL_DIR=${2}
MAKEFILE=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/Makefile

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

COMMON_ARGS="ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}"

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} USE_ANET_MICRO_RUNTIME_COMPRESSION=yes config_info

readable_run make -f ${MAKEFILE} $(get_parallel_jobs) ${COMMON_ARGS} USE_ANET_MICRO_RUNTIME_COMPRESSION=yes build
readable_run make -f ${MAKEFILE} $(get_parallel_jobs) ${COMMON_ARGS} USE_ANET_MICRO_RUNTIME_COMPRESSION=yes test
readable_run make -f ${MAKEFILE} $(get_parallel_jobs) ${COMMON_ARGS} USE_ANET_MICRO_RUNTIME_COMPRESSION=yes integration_tests

readable_run make -f ${MAKEFILE} \
  $(get_parallel_jobs) \
  ${COMMON_ARGS} \
  GENERIC_BENCHMARK_MODEL_PATH=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/models/person_detect.tflite \
  USE_ANET_MICRO_RUNTIME_COMPRESSION=yes \
  run_anet_micro_runtime_benchmark

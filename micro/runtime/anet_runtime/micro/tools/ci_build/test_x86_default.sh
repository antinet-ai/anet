#!/usr/bin/env bash
set -ex

ANET_FRAMEWORK_ROOT=${1}
EXTERNAL_DIR=${2}

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

MAKEFILE=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/Makefile
COMMON_ARGS="ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}"

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} config_info

# Build w/o release so that we can run the tests and get additional
# debugging info on failures.
readable_run make -f ${MAKEFILE} clean ${COMMON_ARGS}
readable_run make -s $(get_parallel_jobs) -f ${MAKEFILE} build ${COMMON_ARGS}
readable_run make -s $(get_parallel_jobs) -f ${MAKEFILE} test ${COMMON_ARGS}
readable_run make -s $(get_parallel_jobs) -f ${MAKEFILE} integration_tests ${COMMON_ARGS}

# run generic benchmark
readable_run make $(get_parallel_jobs) -f ${MAKEFILE} \
  ${COMMON_ARGS} \
  EXTERNAL_DIR=${EXTERNAL_DIR} \
  GENERIC_BENCHMARK_MODEL_PATH=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/models/person_detect.tflite \
  run_anet_micro_runtime_benchmark

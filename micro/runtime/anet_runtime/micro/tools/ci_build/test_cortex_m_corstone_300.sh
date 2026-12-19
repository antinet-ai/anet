#!/usr/bin/env bash
set -ex

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR=${SCRIPT_DIR}/../../../../..
cd "${ROOT_DIR}"

source anet_runtime/micro/tools/ci_build/helper_functions.sh

TOOLCHAIN=gcc
TARGET=cortex_m_corstone_300
TARGET_ARCH=cortex-m55
OPTIMIZED_KERNEL_DIR=cmsis_nn

MAKEFILE=anet_runtime/micro/tools/make/Makefile
COMMON_ARGS="CO_PROCESSOR=ethos_u OPTIMIZED_KERNEL_DIR=${OPTIMIZED_KERNEL_DIR} TARGET=${TARGET} TARGET_ARCH=${TARGET_ARCH} TOOLCHAIN=${TOOLCHAIN}"

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} config_info

# Avoid running tests in parallel.
readable_run make -f ${MAKEFILE} clean
readable_run make $(get_parallel_jobs) -f ${MAKEFILE} ${COMMON_ARGS} build_tests
readable_run make -f ${MAKEFILE} ${COMMON_ARGS} test

readable_run make $(get_parallel_jobs) -f ${MAKEFILE} \
  ${COMMON_ARGS} \
  GENERIC_BENCHMARK_MODEL_PATH=anet_runtime/micro/models/person_detect_vela.tflite \
  GENERIC_BENCHMARK_ARENA_SIZE=$(expr 150 \* 1024) \
  run_anet_micro_runtime_benchmark

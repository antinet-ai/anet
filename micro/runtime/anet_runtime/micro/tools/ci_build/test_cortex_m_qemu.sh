#!/usr/bin/env bash
set -ex
pwd

ANET_FRAMEWORK_ROOT=${1}
EXTERNAL_DIR=${2}
TARGET=cortex_m_qemu
TARGET_ARCH=${3:-cortex-m3}
OPTIMIZED_KERNEL_DIR=cmsis_nn

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

MAKEFILE=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/Makefile
COMMON_ARGS="TARGET=${TARGET} TARGET_ARCH=${TARGET_ARCH} OPTIMIZED_KERNEL_DIR=${OPTIMIZED_KERNEL_DIR} ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}"

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} config_info

readable_run make -f ${MAKEFILE} ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR} clean

readable_run make $(get_parallel_jobs) -f ${MAKEFILE} ${COMMON_ARGS} build
readable_run make $(get_parallel_jobs) -f ${MAKEFILE} ${COMMON_ARGS} test

#!/usr/bin/env bash
set -ex

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR=${SCRIPT_DIR}/../../../../..
cd "${ROOT_DIR}"

TARGET_ARCH=arc
TARGET=arc_custom
OPTIMIZED_KERNEL_DIR=arc_mli

source anet_runtime/micro/tools/ci_build/helper_functions.sh

MAKEFILE=anet_runtime/micro/tools/make/Makefile
COMMON_ARGS="TARGET=${TARGET} TARGET_ARCH=${TARGET_ARCH} OPTIMIZED_KERNEL_DIR=${OPTIMIZED_KERNEL_DIR}"

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} config_info

readable_run make -f ${MAKEFILE} clean

readable_run make $(get_parallel_jobs) -f ${MAKEFILE} ${COMMON_ARGS} build
readable_run make $(get_parallel_jobs) -f ${MAKEFILE} ${COMMON_ARGS} test

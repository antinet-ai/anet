#!/usr/bin/env bash
set -ex

# Default prebulit core library on docker
HEXAGON_ANET_MICRO_RUNTIME_LIB=/root/Qualcomm/hexagon_anet_micro_runtime_core.a

ANET_FRAMEWORK_ROOT=${1}
EXTERNAL_DIR=${2}

if [[ $# -ge 3 ]]; then
  HEXAGON_ANET_MICRO_RUNTIME_LIB=$3
fi

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

MAKEFILE=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/Makefile
COMMON_ARGS="TARGET=hexagon OPTIMIZED_KERNEL_DIR=hexagon HEXAGON_ANET_MICRO_RUNTIME_LIB=${HEXAGON_ANET_MICRO_RUNTIME_LIB} ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}"

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} config_info

readable_run make -f ${MAKEFILE} clean ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} $(get_parallel_jobs) build
readable_run make -f ${MAKEFILE} ${COMMON_ARGS} $(get_parallel_jobs) test

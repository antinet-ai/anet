#!/usr/bin/env bash
set -ex

ANET_FRAMEWORK_ROOT=${1}
EXTERNAL_DIR=${2}

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

MAKEFILE=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/Makefile
COMMON_ARGS="ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}"

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} config_info

readable_run make -f ${MAKEFILE} clean ${COMMON_ARGS}

# Test the hello_world as an example outside of the github repo.
readable_run make -f ${MAKEFILE} clean ${COMMON_ARGS}
cp -r ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/examples/hello_world ./
sed -i 's/anet_framework\/lite\/micro\/examples\///g' hello_world/Makefile.inc
sed -i 's/$(ANET_FRAMEWORK_ROOT)//g' hello_world/Makefile.inc
mv hello_world/Makefile.inc hello_world/Makefile_internal.inc
sed -i 's/anet_framework\/lite\/micro\/examples\///g' hello_world/hello_world_test.cc
readable_run make -s $(get_parallel_jobs) -f ${MAKEFILE} test_hello_world_test ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=hello_world/
readable_run make -f ${MAKEFILE} clean ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=hello_world/
rm -rf hello_world

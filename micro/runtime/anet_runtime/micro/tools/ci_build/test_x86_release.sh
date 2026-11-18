#!/usr/bin/env bash
set -ex

ANET_FRAMEWORK_ROOT=${1}
EXTERNAL_DIR=${2}

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

MAKEFILE=${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/Makefile

COMMON_ARGS="ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}"

readable_run make -f ${MAKEFILE} ${COMMON_ARGS} config_info

readable_run make -f ${MAKEFILE} clean ${COMMON_ARGS}

# Build with release and logs so that we can run the tests and get
# additional debugging info on failures.
readable_run make -f ${MAKEFILE} clean ${COMMON_ARGS}
readable_run make -s $(get_parallel_jobs) -f ${MAKEFILE} BUILD_TYPE=release_with_logs build ${COMMON_ARGS}
readable_run make -s $(get_parallel_jobs) -f ${MAKEFILE} BUILD_TYPE=release_with_logs test ${COMMON_ARGS}
readable_run make -s $(get_parallel_jobs) -f ${MAKEFILE} BUILD_TYPE=release_with_logs integration_tests ${COMMON_ARGS}

# Next, make sure that the release build of library, examples, and benchmarks succeeds.
readable_run make $(get_parallel_jobs) -f ${MAKEFILE} BUILD_TYPE=release anet_micro_runtime build_examples build_benchmarks ${COMMON_ARGS}

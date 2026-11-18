#!/usr/bin/env bash
set -ex

ANET_FRAMEWORK_ROOT=${1}
EXTERNAL_DIR=${2}

ROOT_DIR="$(pwd)/${ANET_FRAMEWORK_ROOT}"

source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/ci_build/helper_functions.sh

# Test that create_anet_micro_runtime_tree can be used to build example binaries. We
# perform this test with a Makefile (instead of bazel) because make is more
# commonly understood and because we use make for cross-compilation.
EXAMPLES="-e hello_world -e micro_speech -e person_detection"

TEST_OUTPUT_DIR="$(mktemp -d)"

readable_run \
  python3 ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/project_generation/create_anet_micro_runtime_tree.py \
  --makefile_options="ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}" \
  "${TEST_OUTPUT_DIR}" \
  ${EXAMPLES}

# Confirm that print_src_files and print_dest_files output valid paths (and
# nothing else).
set +x
FILES="$(python3 ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/project_generation/create_anet_micro_runtime_tree.py \
  --makefile_options="ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}" \
  ${TEST_OUTPUT_DIR} \
  --print_src_files --print_dest_files --no_copy)"

readable_run ls ${FILES} >/dev/null

# Next, make sure that the output tree has all the files needed build the
# examples.
readable_run cp ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/project_generation/Makefile "${TEST_OUTPUT_DIR}"
pushd "${TEST_OUTPUT_DIR}" >/dev/null
readable_run make $(get_parallel_jobs) examples ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT}
readable_run make clean
readable_run make $(get_parallel_jobs) examples CXX=g++ CC=gcc DISABLE_EXCEPTIONS=false ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT}
popd >/dev/null

rm -rf "${TEST_OUTPUT_DIR}"

# Test that C++ files are renamed to .cpp
TEST_OUTPUT_DIR_RENAME_CC="$(mktemp -d)"

readable_run \
  python3 ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/project_generation/create_anet_micro_runtime_tree.py \
  --rename_cc_to_cpp \
  --makefile_options="ANET_FRAMEWORK_ROOT=${ANET_FRAMEWORK_ROOT} EXTERNAL_DIR=${EXTERNAL_DIR}" \
  "${TEST_OUTPUT_DIR_RENAME_CC}"

CC_FILES="$(find ${TEST_OUTPUT_DIR_RENAME_CC} -name "*.cc" | head)"
CPP_FILES="$(find ${TEST_OUTPUT_DIR_RENAME_CC} -name "*.cpp" | head)"

if test -n "${CC_FILES}"; then
  echo "Expected no .cc file to exist"
  echo "${CC_FILES}"
  exit 1
fi

if test -z "${CPP_FILES}"; then
  echo "Expected a .cpp file to exist"
  echo "${CPP_FILES}"
  exit 1
fi

rm -rf "${TEST_OUTPUT_DIR_RENAME_CC}"

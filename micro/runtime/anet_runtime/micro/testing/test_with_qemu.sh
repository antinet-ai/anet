#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANET_MICRO_RUNTIME_ROOT_DIR=${SCRIPT_DIR}/../../../../

TEST_TMPDIR=/tmp/test_${5}
MICRO_LOG_PATH=${TEST_TMPDIR}/${3}
MICRO_LOG_FILENAME=${MICRO_LOG_PATH}/logs.txt

mkdir -p ${MICRO_LOG_PATH}
qemu-${1} -cpu ${2} ${3} 2>&1 | tee ${MICRO_LOG_FILENAME}
if [[ ${4} != "non_test_binary" ]]
then
  if grep -q "${4}" ${MICRO_LOG_FILENAME}
  then
    echo "Pass"
    exit 0
  else
    echo "Fail"
    exit 1
  fi
fi

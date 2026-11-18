#!/usr/bin/env bash
set -e

declare -r TEST_TMPDIR=/tmp/test_hexagon_binary/
declare -r MICRO_LOG_PATH=${TEST_TMPDIR}/$1
declare -r MICRO_LOG_FILENAME=${MICRO_LOG_PATH}/logs.txt
mkdir -p ${MICRO_LOG_PATH}

hexagon-sim $1 2>&1 | tee ${MICRO_LOG_FILENAME}

if [[ ${2} != "non_test_binary" ]]
then
  if grep -q "$2" ${MICRO_LOG_FILENAME}
  then
    echo "$1: PASS"
    exit 0
  else
    echo "$1: FAIL - '$2' not found in logs."
    exit 1
  fi
fi

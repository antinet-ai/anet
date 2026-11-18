#!/usr/bin/env bash
set -e

TEST_BINARY=${1}
TCF_FILE=${2}
PASS_STRING=${3}

# Running test using MDB. If "non_test_binary" is passed as PASS_STRING, skip check. Otherwise, check if test passed.
mdb -run -tcf=${TCF_FILE} ${TEST_BINARY} 2>&1 | tee /dev/stderr | grep "${PASS_STRING}" &>/dev/null || [[ "${PASS_STRING}" == "non_test_binary" ]]

if [ $? == 0 ]; then
  exit 0
else
  exit 1
fi

set +e


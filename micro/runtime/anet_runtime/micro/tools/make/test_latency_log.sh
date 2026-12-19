#!/usr/bin/env bash
set -e

ARGS=("${@}")
TEST_FILE_NAME=$1
TEST_SCRIPT=$2
shift 2

if [[ ! -x "$TEST_SCRIPT" && ! -f "$TEST_SCRIPT" ]]; then
  echo "ERROR: Test script '$TEST_SCRIPT' not found or not executable."
  exit 1
fi

# FD 3 -> Original Stdout
# FD 4 -> Original Stderr
exec 3>&1 4>&2

# We turn off 'set -e' temporarily so we can capture the exit code manually.
set +e

time_log=$( { 
  TIMEFORMAT="%R"
  # Run the test. 
  # - Output goes to FD3/4 (screen).
  # - 'time' output goes to 2>&1 (captured into variable).
  time "${TEST_SCRIPT}" "$@" 1>&3 2>&4
} 2>&1 )

EXIT_CODE=$?

# Turn 'set -e' back on
set -e

# Close File Descriptors
exec 3>&- 4>&-

if [ $EXIT_CODE -ne 0 ]; then
  echo "--------------------------------------------------------"
  echo "ERROR: ${TEST_FILE_NAME} failed with exit code ${EXIT_CODE}"
  echo "DEBUG INFO: The test script attempted was: ${TEST_SCRIPT}"
  echo "--------------------------------------------------------"
  exit $EXIT_CODE
fi

echo "Running ${TEST_FILE_NAME} took ${time_log} seconds"

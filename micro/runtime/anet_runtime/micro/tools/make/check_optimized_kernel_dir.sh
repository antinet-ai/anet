#!/usr/bin/env bash
set -e

OPTIMIZED_KERNEL_PATH=${1}
if [ ! -d ${OPTIMIZED_KERNEL_PATH} ]; then
  echo "The optimized kernel directory: ${OPTIMIZED_KERNEL_PATH} does not exist."
  exit 1
fi

echo "SUCCESS"

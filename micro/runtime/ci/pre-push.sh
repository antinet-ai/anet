#!/bin/sh
DOCKER_FLAG=""
if [ "${ANET_MICRO_RUNTIME_PRE_PUSH_DOCKER:-0}" = "1" ] || [ "${USE_DOCKER:-0}" = "1" ]; then
  DOCKER_FLAG="--docker"
fi

anet_runtime/micro/tools/ci_build/test_code_style.sh ${DOCKER_FLAG}

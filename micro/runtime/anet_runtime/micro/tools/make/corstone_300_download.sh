#!/usr/bin/env bash
set -e

ANET_FRAMEWORK_ROOT=${2}
source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/bash_helpers.sh

DOWNLOADS_DIR=${1}
if [ ! -d ${DOWNLOADS_DIR} ]; then
  echo "The top-level downloads directory: ${DOWNLOADS_DIR} does not exist."
  exit 1
fi

DOWNLOADED_CORSTONE_PATH=${DOWNLOADS_DIR}/corstone300

if [ -d ${DOWNLOADED_CORSTONE_PATH} ] || command -v FVP_Corstone_SSE-300_Ethos-U55 >/dev/null 2>&1; then
  echo >&2 "Corstone-300 FVP already available, skipping the download."
  echo "SUCCESS"
  exit 0
fi
  UNAME_S=$(uname -s)
  UNAME_M=$(uname -m)
  if [ ${UNAME_S} == Linux ]; then
    if [ ${UNAME_M} == x86_64 ]; then
      CORSTONE_URL=https://developer.arm.com/-/media/Arm%20Developer%20Community/Downloads/OSS/FVP/Corstone-300/FVP_Corstone_SSE-300_11.24_13_Linux64.tgz
      EXPECTED_MD5=42500e49a4b9e8e0f633d1bad9b7c052
    elif [ ${UNAME_M} == aarch64 ]; then
      CORSTONE_URL=https://developer.arm.com/-/media/Arm%20Developer%20Community/Downloads/OSS/FVP/Corstone-300/FVP_Corstone_SSE-300_11.24_13_Linux64_armv8l.tgz
      EXPECTED_MD5=89904e875c863235635e1570c4f6459e
    else
          echo "Cpu type ${UNAME_M} with OS type ${UNAME_S} not supported."
          exit 1
    fi
  else
    echo "OS type ${UNAME_S} not supported."
    exit 1
  fi

  TEMPFILE=$(mktemp -d)/temp_file
  wget ${CORSTONE_URL} -O ${TEMPFILE} >&2
  check_md5 ${TEMPFILE} ${EXPECTED_MD5}

  TEMPDIR=$(mktemp -d)
  tar -C ${TEMPDIR} -xvzf ${TEMPFILE} >&2
  mkdir ${DOWNLOADED_CORSTONE_PATH}
  ${TEMPDIR}/FVP_Corstone_SSE-300.sh --i-agree-to-the-contained-eula --no-interactive -d ${DOWNLOADED_CORSTONE_PATH} >&2

echo "SUCCESS"

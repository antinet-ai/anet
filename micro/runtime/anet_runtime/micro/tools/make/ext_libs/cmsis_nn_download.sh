#!/usr/bin/env bash
set -e

ANET_FRAMEWORK_ROOT=${2}
source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/bash_helpers.sh

DOWNLOADS_DIR=${1}
DOWNLOADED_CMSIS_NN_PATH=${DOWNLOADS_DIR}/cmsis_nn

ZIP_PREFIX_NN="ece8aa0df4bee4fc928c294e18059071649c88bb"
CMSIS_NN_URL="https://github.com/ARM-software/CMSIS-NN/archive/${ZIP_PREFIX_NN}.zip"
CMSIS_NN_MD5="05b6e15db6ea31bc842b3f54cdf428ab"

should_download=$(check_should_download ${DOWNLOADS_DIR})

if [[ ${should_download} == "no" ]]; then
  show_download_url_md5 ${CMSIS_NN_URL} ${CMSIS_NN_MD5}
elif [ ! -d ${DOWNLOADS_DIR} ]; then
  echo "The top-level downloads directory: ${DOWNLOADS_DIR} does not exist."
  exit 1
elif [ -d ${DOWNLOADED_CMSIS_NN_PATH} ]; then
  echo >&2 "${DOWNLOADED_CMSIS_NN_PATH} already exists, skipping the download."
else

  # Create a temporary directory with the unique name for better isolation
  TEMP_DIR=$(mktemp -d /tmp/$(basename $0 .sh).XXXXXX)

  # Set up cleanup trap for all exit conditions
  trap 'rm -rf "${TEMP_DIR}"' EXIT INT TERM

  # wget is much faster than git clone of the entire repo. So we wget a specific
  # version and can then apply a patch, as needed.
  wget ${CMSIS_NN_URL} -O ${TEMP_DIR}/${ZIP_PREFIX_NN}.zip >&2
  check_md5 ${TEMP_DIR}/${ZIP_PREFIX_NN}.zip ${CMSIS_NN_MD5}

  unzip -qo ${TEMP_DIR}/${ZIP_PREFIX_NN}.zip -d ${TEMP_DIR} >&2
  mv ${TEMP_DIR}/CMSIS-NN-${ZIP_PREFIX_NN} ${DOWNLOADED_CMSIS_NN_PATH}
fi

echo "SUCCESS"

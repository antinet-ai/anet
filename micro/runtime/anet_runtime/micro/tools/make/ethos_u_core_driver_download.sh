#!/usr/bin/env bash
set -e

ANET_FRAMEWORK_ROOT=${2}
source ${ANET_FRAMEWORK_ROOT}anet_runtime/micro/tools/make/bash_helpers.sh

DOWNLOADS_DIR=${1}
if [ ! -d ${DOWNLOADS_DIR} ]; then
  echo "The top-level downloads directory: ${DOWNLOADS_DIR} does not exist."
  exit 1
fi

DOWNLOADED_ETHOS_U_CORE_DRIVER_PATH=${DOWNLOADS_DIR}/ethos_u_core_driver

if [ -d ${DOWNLOADED_ETHOS_U_CORE_DRIVER_PATH} ]; then
  echo >&2 "${DOWNLOADED_ETHOS_U_CORE_DRIVER_PATH} already exists, skipping the download."
else
  UNAME_S=`uname -s`
  if [ ${UNAME_S} != Linux ]; then
    echo "OS type ${UNAME_S} not supported."
    exit 1
  fi

  git clone "https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-core-driver" \
      ${DOWNLOADED_ETHOS_U_CORE_DRIVER_PATH} >&2
  pushd ${DOWNLOADED_ETHOS_U_CORE_DRIVER_PATH} > /dev/null
  git -c advice.detachedHead=false checkout 9622608a5cc318c0933bcce720b59737d03bfb6f
  rm -rf .git
  create_git_repo ./
  popd > /dev/null

fi

echo "SUCCESS"

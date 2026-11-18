#!/usr/bin/env bash
set -e

source ${3}anet_runtime/micro/tools/make/bash_helpers.sh

DOWNLOADS_DIR=${1}
PATCH=""

if [[ ${2} == "hifi3" ]]; then
  LIBRARY_URL="https://github.com/foss-xtensa/nnlib-hifi4/raw/master/archive/xa_nnlib_hifi4_09_03_2026.zip"
  LIBRARY_DIRNAME="xa_nnlib_hifi4"
  LIBRARY_MD5="69537cd86952b02aa6ed566d4a6f0c08"
elif [[ ${2} == "hifi4" ]]; then
  LIBRARY_URL="https://github.com/foss-xtensa/nnlib-hifi4/raw/master/archive/xa_nnlib_hifi4_09_03_2026.zip"
  LIBRARY_DIRNAME="xa_nnlib_hifi4"
  LIBRARY_MD5="69537cd86952b02aa6ed566d4a6f0c08"
elif [[ ${2} == "hifi5" ]]; then
  LIBRARY_URL="https://github.com/foss-xtensa/nnlib-hifi5/raw/master/archive/xa_nnlib_hifi5_09_03_2026.zip"
  LIBRARY_DIRNAME="xa_nnlib_hifi5"
  LIBRARY_MD5="2fbe7a4459609f257b43fb1d2cdc2339"
elif [[ ${2} == "vision_p6" ]]; then
  LIBRARY_URL="removed-link"
  LIBRARY_DIRNAME="xi_anet_micro_runtimelib_vision_p6"
  LIBRARY_MD5="fea3720d76fdb3a5a337ace7b6081b56"
  PATCH="../../ext_libs/xi_anet_micro_runtimelib_vision_p6.patch"
else
  echo "Attempting to download an unsupported xtensa variant: ${2}"
  exit 1
fi

LIBRARY_INSTALL_PATH=${DOWNLOADS_DIR}/${LIBRARY_DIRNAME}

should_download=$(check_should_download ${DOWNLOADS_DIR})

if [[ ${should_download} == "no" ]]; then
  show_download_url_md5 ${LIBRARY_URL} ${LIBRARY_MD5}
elif [ ! -d ${DOWNLOADS_DIR} ]; then
  echo "The top-level downloads directory: ${DOWNLOADS_DIR} does not exist."
  exit 1
elif [ -d ${LIBRARY_INSTALL_PATH} ]; then
  echo >&2 "${LIBRARY_INSTALL_PATH} already exists, skipping the download."
else
  TEMPDIR="$(mktemp -d)"
  TEMPFILE="${TEMPDIR}/${LIBRARY_DIRNAME}.zip"
  wget ${LIBRARY_URL} -O "$TEMPFILE" >&2
  check_md5 "${TEMPFILE}" ${LIBRARY_MD5}

  unzip -qo "$TEMPFILE" -d ${DOWNLOADS_DIR} >&2

  rm -rf "${TEMPDIR}"

  pushd "${LIBRARY_INSTALL_PATH}" > /dev/null
  chmod -R +w ./
  if [ "${PATCH}" ]; then
    create_git_repo ./
    apply_patch_to_folder ./ ${PATCH} "ANET_MICRO_RUNTIME patch"
  fi
fi

echo "SUCCESS"

#!/bin/bash
set -e

readonly UPLOAD_BIN="/usr/bin/anet_accel_usb_loader"
readonly UPLOAD_MODE="rfs-upload"
readonly LOCK_DIR="/run/lock/anet_accel"

if [[ ! -x "${UPLOAD_BIN}" ]]; then
    logger -t anet_accel-usb -p user.err "anet_accel_usb_loader not found or not executable: ${UPLOAD_BIN}"
    exit 1
fi

mkdir -p -m 777 "${LOCK_DIR}" || true

logger -t anet_accel-usb -p user.info "Starting image upload in mode: ${UPLOAD_MODE}"
if ! "${UPLOAD_BIN}" "${UPLOAD_MODE}"; then
    logger -t anet_accel-usb -p user.err "Failed to upload image in mode: ${UPLOAD_MODE}"
    exit 1
fi
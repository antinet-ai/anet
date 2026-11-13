#!/bin/bash
set -e

# System boot entry script - called by systemd anet_vision.service to start services
# Relies on systemd After=network-online.target for network readiness.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# shellcheck source=common.sh
. "${SCRIPT_DIR}/common.sh"

anet_vision_log "BOOT" "Preparing startup environment..."
ensure_runtime_dirs

anet_vision_log "BOOT" "Starting AnetVision services..."

cd "$SCRIPT_DIR" || exit 1
exec "$SCRIPT_DIR/start.sh" start

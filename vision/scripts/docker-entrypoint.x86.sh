#!/usr/bin/env bash
set -euo pipefail

export INSTALLPATH="${INSTALLPATH:-/opt/anet/vision}"
export ANET_VISION_PLATFORM_TYPE="${ANET_VISION_PLATFORM_TYPE:-x86_64}"

mkdir -p /data/anet/vision/log/logs
mkdir -p /data/anet/vision/tmp/nginx_body
mkdir -p /data/anet/vision/tmp/nginx_proxy
mkdir -p /data/anet/vision/tmp/nginx_fastcgi
mkdir -p /data/anet/vision/tmp/nginx_uwsgi
mkdir -p /data/anet/vision/tmp/nginx_scgi
mkdir -p /data/anet/vision/upgrade
mkdir -p /appfs/antinet/tools
mkdir -p /etc/netplan

# Copy the release package to the host-mounted directory
if [ -d "/anet-vision-packages" ] && [ -d "/build_output" ]; then
    echo "Copying release packages to /build_output..."
    cp -f /anet-vision-packages/* /build_output/ 2>/dev/null || true
    ls -lh /build_output/
fi

if [ ! -x "${INSTALLPATH}/scripts/run_start.sh" ]; then
    echo "Missing runtime script: ${INSTALLPATH}/scripts/run_start.sh" >&2
    exit 1
fi

exec "${INSTALLPATH}/scripts/run_start.sh" start /data/anet/vision/log/logs/INTE_RUN_container.log

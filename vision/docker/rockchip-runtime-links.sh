#!/bin/bash
# Puts the Rockchip accelerator and media runtimes where the build expects them (specs/0030 R5).
#
# The imported build reads them from /opt, because its builder image baked them in. Here they are
# pinned in third-party.lock and fetched into vendor/vision/rockchip, so this links /opt at the
# names the builder lock records and copies that lock to the path the build compares against.
# Run it inside the build container before scripts/build_rockchip_package.sh.
set -euo pipefail

vendor_root="${ANET_VISION_VENDOR_ROOT:-/vendor/vision}/rockchip"
vision_root="${ANET_VISION_SOURCE_ROOT:-/workspace}"

for item in rknn rkllm; do
    test -d "${vendor_root}/${item}"
    rm -rf "/opt/${item}"
    ln -s "${vendor_root}/${item}" "/opt/${item}"
done
test -d "${vendor_root}/media"
rm -rf /opt/rockchip-media
ln -s "${vendor_root}/media" /opt/rockchip-media

mkdir -p /opt/anet_vision
cp -f "${vision_root}/config/rockchip-build/builder-lock.json" /opt/anet_vision/rockchip-builder-lock.json
cp -a "${vision_root}/config/rknn/platforms" /opt/anet_vision/config-platforms-tmp 2>/dev/null || true
mkdir -p /opt/anet_vision/config/rknn
rm -rf /opt/anet_vision/config/rknn/platforms
if [ -d /opt/anet_vision/config-platforms-tmp ]; then
    mv /opt/anet_vision/config-platforms-tmp /opt/anet_vision/config/rknn/platforms
fi
cp -a "${vision_root}/config/rockchip-media" /opt/anet_vision/config/rockchip-media 2>/dev/null || true

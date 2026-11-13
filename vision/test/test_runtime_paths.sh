#!/bin/bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd -P)"
root="$(mktemp -d)"
trap 'rm -rf -- "$root"' EXIT
unset ANET_VISION_DATA_DIR ANET_VISION_APP_DATA_DIR ANET_VISION_PACKAGE_DATA_DIR ANET_VISION_PACKAGE_APP_DATA_DIR

make_runtime_defaults() {
    local install_root="$1" data_dir="$2"
    mkdir -p "${install_root}/share/anet_vision"
    cat >"${install_root}/share/anet_vision/runtime-paths.env" <<EOF
ANET_VISION_PACKAGE_DATA_DIR=${data_dir}
ANET_VISION_PACKAGE_APP_DATA_DIR=/opt/anet/vision
EOF
}

rk_install="${root}/rk-install"
sophon_install="${root}/sophon-install"
make_runtime_defaults "$rk_install" /userdata/anet/vision
make_runtime_defaults "$sophon_install" /data/anet/vision

resolve_paths() {
    local install_root="$1"
    (
        ANET_VISION_INSTALL_DIR="$install_root"
        # shellcheck source=../scripts/common.sh
        . "${repo}/scripts/common.sh"
        printf '%s\n%s\n' "$ANET_VISION_DATA_DIR" "$ANET_VISION_APP_DATA_DIR"
    )
}

rk_paths=()
while IFS= read -r resolved_path; do
    rk_paths[${#rk_paths[@]}]="$resolved_path"
done < <(resolve_paths "$rk_install")
test "${rk_paths[0]}" = /userdata/anet/vision
test "${rk_paths[1]}" = /opt/anet/vision

sophon_paths=()
while IFS= read -r resolved_path; do
    sophon_paths[${#sophon_paths[@]}]="$resolved_path"
done < <(resolve_paths "$sophon_install")
test "${sophon_paths[0]}" = /data/anet/vision
test "${sophon_paths[1]}" = /opt/anet/vision

override_paths=()
while IFS= read -r resolved_path; do
    override_paths[${#override_paths[@]}]="$resolved_path"
done < <(
    ANET_VISION_DATA_DIR=/mnt/anet-vision-data \
        ANET_VISION_APP_DATA_DIR=/opt/anet-vision-app \
        resolve_paths "$rk_install"
)
test "${override_paths[0]}" = /mnt/anet-vision-data
test "${override_paths[1]}" = /opt/anet-vision-app

assert_generated_defaults() {
    local chip="$1" expected_data_dir="$2" output_dir
    output_dir="${root}/generated-${chip}"
    cmake \
        -DTEST_TARGET_CHIP="$chip" \
        -DTEST_OUTPUT_DIR="$output_dir" \
        -P "${repo}/test/test_runtime_paths.cmake"
    grep -Fxq "ANET_VISION_PACKAGE_DATA_DIR=${expected_data_dir}" "${output_dir}/runtime-paths.env"
    grep -Fxq "ANET_VISION_PACKAGE_APP_DATA_DIR=/opt/anet/vision" \
        "${output_dir}/runtime-paths.env"
    grep -Fq "\"${expected_data_dir}\"" "${output_dir}/RuntimePathsConfig.h"
    grep -Fq '"/opt/anet/vision"' "${output_dir}/RuntimePathsConfig.h"
}

assert_generated_defaults bm1688 /data/anet/vision
assert_generated_defaults cv186x /data/anet/vision
assert_generated_defaults x86 /data/anet/vision
assert_generated_defaults rk3576 /userdata/anet/vision
assert_generated_defaults rv1126b /userdata/anet/vision

render_install="${root}/render-install"
mkdir -p "${render_install}/bin/nginx_conf" "${render_install}/bin/srs_conf"
cp -R "${repo}/nginx/conf" "${render_install}/bin/nginx_conf/"
cp "${repo}/cmake/srs.conf.in" "${render_install}/bin/srs_conf/srs.conf"

render_data_dir="${root}/userdata/anet/vision"
(
    unset ANET_VISION_PACKAGE_DATA_DIR ANET_VISION_PACKAGE_APP_DATA_DIR
    # shellcheck disable=SC2034  # consumed by sourced common.sh
    ANET_VISION_INSTALL_DIR="$render_install"
    ANET_VISION_DATA_DIR="$render_data_dir"
    # shellcheck source=../scripts/common.sh
    . "${repo}/scripts/common.sh"
    render_runtime_configs

    test "$ANET_VISION_RUNTIME_NGINX_PREFIX" = "${render_data_dir}/runtime/nginx_conf"
    test "$ANET_VISION_RUNTIME_SRS_CONF" = "${render_data_dir}/runtime/srs.conf"
    grep -Fq "error_log  ${render_data_dir}/log/logs/nginx_error.log warn;" \
        "$ANET_VISION_RUNTIME_NGINX_CONF"
    grep -Fq "alias ${render_data_dir}/event;" "$ANET_VISION_RUNTIME_NGINX_UPSTREAM_CONF"
    grep -Fq "pid                 ${render_data_dir}/log/logs/srs.pid;" \
        "$ANET_VISION_RUNTIME_SRS_CONF"
    if grep -R -Fq '@ANET_VISION_DATA_DIR@' "$ANET_VISION_RUNTIME_NGINX_PREFIX" "$ANET_VISION_RUNTIME_SRS_CONF"; then
        exit 1
    fi
    if grep -R -Fq '/data/anet/vision' "$ANET_VISION_RUNTIME_NGINX_PREFIX" "$ANET_VISION_RUNTIME_SRS_CONF"; then
        exit 1
    fi
    grep -Fq 'enabled off;' "$ANET_VISION_RUNTIME_SRS_CONF"
    grep -Fq 'daemon              off;' "$ANET_VISION_RUNTIME_SRS_CONF"
    grep -Fq 'srs_log_tank        console;' "$ANET_VISION_RUNTIME_SRS_CONF"
    grep -Fq 'srs_log_level       warn;' "$ANET_VISION_RUNTIME_SRS_CONF"
    grep -Fq 'listen 9001;' "$ANET_VISION_RUNTIME_SRS_CONF"
    grep -Fq 'listen 5060;' "$ANET_VISION_RUNTIME_SRS_CONF"
    grep -Fq 'candidate *;' "$ANET_VISION_RUNTIME_SRS_CONF"
    if grep -Fq '@ANET_VISION_GB28181_' "$ANET_VISION_RUNTIME_SRS_CONF"; then
        exit 1
    fi
)

gb_data_dir="${root}/gb28181/visionuserdata"
(
    unset ANET_VISION_PACKAGE_DATA_DIR ANET_VISION_PACKAGE_APP_DATA_DIR
    ANET_VISION_INSTALL_DIR="$render_install"
    ANET_VISION_DATA_DIR="$gb_data_dir"
    ANET_VISION_GB28181_ENABLED=on
    ANET_VISION_GB28181_CANDIDATE=192.0.2.20
    ANET_VISION_GB28181_SIP_PORT=15060
    ANET_VISION_GB28181_MEDIA_PORT=19000
    # shellcheck source=../scripts/common.sh
    . "${repo}/scripts/common.sh"
    render_runtime_configs

    grep -Fq 'enabled on;' "$ANET_VISION_RUNTIME_SRS_CONF"
    grep -Fq 'listen 19000;' "$ANET_VISION_RUNTIME_SRS_CONF"
    grep -Fq 'listen 15060;' "$ANET_VISION_RUNTIME_SRS_CONF"
    grep -Fq 'candidate 192.0.2.20;' "$ANET_VISION_RUNTIME_SRS_CONF"
)

if (
    unset ANET_VISION_PACKAGE_DATA_DIR ANET_VISION_PACKAGE_APP_DATA_DIR
    ANET_VISION_INSTALL_DIR="$render_install"
    ANET_VISION_DATA_DIR="${root}/invalid-gb28181"
    ANET_VISION_GB28181_ENABLED=on
    ANET_VISION_GB28181_CANDIDATE='192.0.2.20; daemon on'
    # shellcheck source=../scripts/common.sh
    . "${repo}/scripts/common.sh"
    render_runtime_configs >/dev/null 2>&1
); then
    echo 'invalid GB28181 candidate was accepted' >&2
    exit 1
fi

if (
    unset ANET_VISION_PACKAGE_DATA_DIR ANET_VISION_PACKAGE_APP_DATA_DIR
    ANET_VISION_INSTALL_DIR="$render_install"
    ANET_VISION_DATA_DIR="${root}/conflicting-gb28181"
    ANET_VISION_GB28181_ENABLED=off
    ANET_VISION_GB28181_MEDIA_PORT=9000
    # shellcheck source=../scripts/common.sh
    . "${repo}/scripts/common.sh"
    render_runtime_configs >/dev/null 2>&1
); then
    echo 'GB28181 media port conflict was accepted' >&2
    exit 1
fi

echo "runtime path resolution tests passed"

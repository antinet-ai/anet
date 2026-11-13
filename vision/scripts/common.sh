#!/bin/bash
# Common configuration and utility functions for AnetVision startup scripts
# Sourced by: inte_run_start.sh, start.sh, run_start.sh, install.sh

# ── Path constants ──
ANET_VISION_INSTALL_DIR="${ANET_VISION_INSTALL_DIR:-/opt/anet/vision}"
ANET_VISION_RUNTIME_PATHS_FILE="${ANET_VISION_RUNTIME_PATHS_FILE:-${ANET_VISION_INSTALL_DIR}/share/anet_vision/runtime-paths.env}"
if [ -f "${ANET_VISION_RUNTIME_PATHS_FILE}" ]; then
    # Generated from the package target chip. It provides defaults only;
    # deployment-specific ANET_VISION_* overrides remain authoritative.
    # shellcheck disable=SC1090
    . "${ANET_VISION_RUNTIME_PATHS_FILE}"
fi
ANET_VISION_DATA_DIR="${ANET_VISION_DATA_DIR:-${ANET_VISION_PACKAGE_DATA_DIR:-/data/anet/vision}}"
ANET_VISION_APP_DATA_DIR="${ANET_VISION_APP_DATA_DIR:-${ANET_VISION_PACKAGE_APP_DATA_DIR:-${ANET_VISION_INSTALL_DIR}}}"
ANET_VISION_LOG_DIR="${ANET_VISION_DATA_DIR}/log/logs"
ANET_VISION_UPGRADE_DIR="${ANET_VISION_DATA_DIR}/upgrade"
ANET_VISION_NGINX_TMP_DIR="${ANET_VISION_DATA_DIR}/tmp"
ANET_VISION_GB28181_ENABLED="${ANET_VISION_GB28181_ENABLED:-off}"
ANET_VISION_GB28181_CANDIDATE="${ANET_VISION_GB28181_CANDIDATE:-*}"
ANET_VISION_GB28181_SIP_PORT="${ANET_VISION_GB28181_SIP_PORT:-5060}"
ANET_VISION_GB28181_MEDIA_PORT="${ANET_VISION_GB28181_MEDIA_PORT:-9001}"


# Upgrade signal files
ANET_VISION_UPGRADE_SIGN="${ANET_VISION_DATA_DIR}/mqttUpgradeApp"

validate_runtime_root() {
    local root="$1" label="$2"
    case "$root" in
        /*) ;;
        *) echo "${label} must be an absolute path: ${root}" >&2; return 1 ;;
    esac
    if [ "$root" = / ] || [[ "$root" == *$'\n'* ]] || [[ "$root" == *$'\r'* ]]; then
        echo "${label} is not a safe runtime root: ${root}" >&2
        return 1
    fi
}
validate_gb28181_config() {
    case "$ANET_VISION_GB28181_ENABLED" in
        on|off) ;;
        *)
            echo "ANET_VISION_GB28181_ENABLED must be on or off: ${ANET_VISION_GB28181_ENABLED}" >&2
            return 1
            ;;
    esac

    local port label
    for port in "$ANET_VISION_GB28181_SIP_PORT" "$ANET_VISION_GB28181_MEDIA_PORT"; do
        if [ "$port" = "$ANET_VISION_GB28181_SIP_PORT" ]; then
            label=ANET_VISION_GB28181_SIP_PORT
        else
            label=ANET_VISION_GB28181_MEDIA_PORT
        fi
        if [[ ! "$port" =~ ^[0-9]+$ ]] || [ "${#port}" -gt 5 ]; then
            echo "${label} must be a port from 1 to 65535: ${port}" >&2
            return 1
        fi
        if ((10#$port < 1 || 10#$port > 65535)); then
            echo "${label} must be a port from 1 to 65535: ${port}" >&2
            return 1
        fi
    done

    # Managed SIP is controlled by the application; its media caster is always
    # available for local allocation, even when the legacy SIP flag is off.
    if true; then
        local reserved_port
        if [ "$ANET_VISION_GB28181_SIP_PORT" = "$ANET_VISION_GB28181_MEDIA_PORT" ]; then
            echo "ANET_VISION_GB28181_SIP_PORT and ANET_VISION_GB28181_MEDIA_PORT must differ" >&2
            return 1
        fi
        for port in "$ANET_VISION_GB28181_SIP_PORT" "$ANET_VISION_GB28181_MEDIA_PORT"; do
            for reserved_port in 1936 1985 18088 "${ANET_VISION_HTTP_PORT:-8000}" \
                "${ANET_VISION_WEBSOCKET_PORT:-9000}"; do
                if [ "$port" = "$reserved_port" ]; then
                    echo "GB28181 port ${port} conflicts with a AnetVision runtime port" >&2
                    return 1
                fi
            done
        done
    fi

    if [ "$ANET_VISION_GB28181_CANDIDATE" != "*" ]; then
        if [[ ! "$ANET_VISION_GB28181_CANDIDATE" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]; then
            echo "ANET_VISION_GB28181_CANDIDATE must be * or an IPv4 address" >&2
            return 1
        fi
        local octet
        local -a octets
        IFS=. read -r -a octets <<<"$ANET_VISION_GB28181_CANDIDATE"
        for octet in "${octets[@]}"; do
            if ((10#$octet > 255)); then
                echo "ANET_VISION_GB28181_CANDIDATE must be * or an IPv4 address" >&2
                return 1
            fi
        done
    fi
}


render_runtime_template() {
    local source_file="$1" output_file="$2" output_tmp line
    output_tmp="${output_file}.tmp.$$"
    [ -f "$source_file" ] || {
        echo "Runtime configuration template is missing: ${source_file}" >&2
        return 1
    }
    : >"$output_tmp"
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%$'\r'}"
        line="${line//@ANET_VISION_DATA_DIR@/${ANET_VISION_DATA_DIR}}"
        line="${line//@ANET_VISION_APP_DATA_DIR@/${ANET_VISION_APP_DATA_DIR}}"
        line="${line//@ANET_VISION_GB28181_ENABLED@/${ANET_VISION_GB28181_ENABLED}}"
        line="${line//@ANET_VISION_GB28181_CANDIDATE@/${ANET_VISION_GB28181_CANDIDATE}}"
        line="${line//@ANET_VISION_GB28181_SIP_PORT@/${ANET_VISION_GB28181_SIP_PORT}}"
        line="${line//@ANET_VISION_GB28181_MEDIA_PORT@/${ANET_VISION_GB28181_MEDIA_PORT}}"
        printf '%s\n' "$line" >>"$output_tmp"
    done <"$source_file"
    mv -f -- "$output_tmp" "$output_file"
}

# Render package templates into the mutable data tree. Nginx and SRS do not
# expand arbitrary environment variables in path directives themselves.
render_runtime_configs() {
    validate_runtime_root "$ANET_VISION_DATA_DIR" ANET_VISION_DATA_DIR
    validate_gb28181_config || return 1
    validate_runtime_root "$ANET_VISION_APP_DATA_DIR" ANET_VISION_APP_DATA_DIR

    local runtime_root="${ANET_VISION_DATA_DIR}/runtime"
    local nginx_template_prefix="${ANET_VISION_INSTALL_DIR}/bin/nginx_conf"
    local srs_template="${ANET_VISION_INSTALL_DIR}/bin/srs_conf/srs.conf"

    ANET_VISION_RUNTIME_NGINX_PREFIX="${runtime_root}/nginx_conf"
    ANET_VISION_RUNTIME_NGINX_CONF="${ANET_VISION_RUNTIME_NGINX_PREFIX}/conf/nginx.conf"
    ANET_VISION_RUNTIME_NGINX_UPSTREAM_CONF="${ANET_VISION_RUNTIME_NGINX_PREFIX}/conf/conf.d/default.conf"
    ANET_VISION_RUNTIME_SRS_CONF="${runtime_root}/srs.conf"

    [ -d "$nginx_template_prefix" ] || {
        echo "Nginx configuration template directory is missing: ${nginx_template_prefix}" >&2
        return 1
    }

    mkdir -p "$runtime_root"
    rm -rf -- "$ANET_VISION_RUNTIME_NGINX_PREFIX"
    mkdir -p "$ANET_VISION_RUNTIME_NGINX_PREFIX"
    cp -a -- "${nginx_template_prefix}/." "${ANET_VISION_RUNTIME_NGINX_PREFIX}/"
    render_runtime_template \
        "${nginx_template_prefix}/conf/nginx.conf" \
        "$ANET_VISION_RUNTIME_NGINX_CONF"
    render_runtime_template \
        "${nginx_template_prefix}/conf/conf.d/default.conf" \
        "$ANET_VISION_RUNTIME_NGINX_UPSTREAM_CONF"
    render_runtime_template "$srs_template" "$ANET_VISION_RUNTIME_SRS_CONF"
}

# ── Log helpers ──
# Rotate launcher/script logs independently from the application's internal
# rotating logger. This protects redirected stdout/stderr and early-start logs.
# Usage: rotate_external_log <logFile>
rotate_external_log() {
    local file="$1"
    local max_bytes="${ANET_VISION_SCRIPT_LOG_MAX_BYTES:-20971520}"
    local keep_files="${ANET_VISION_SCRIPT_LOG_KEEP_FILES:-5}"
    local current_bytes index

    [ -n "$file" ] || return 0
    [ -f "$file" ] || return 0

    case "$max_bytes" in
        ''|*[!0-9]*) max_bytes=20971520 ;;
    esac
    case "$keep_files" in
        ''|*[!0-9]*) keep_files=5 ;;
    esac
    if [ "$max_bytes" -lt 1 ]; then
        max_bytes=20971520
    fi
    if [ "$keep_files" -lt 1 ]; then
        keep_files=5
    fi

    current_bytes="$(wc -c < "$file" 2>/dev/null | tr -d '[:space:]' || echo 0)"
    case "$current_bytes" in
        ''|*[!0-9]*) current_bytes=0 ;;
    esac
    if [ "$current_bytes" -lt "$max_bytes" ]; then
        return 0
    fi

    index=$((keep_files - 1))
    while [ "$index" -ge 1 ]; do
        if [ -e "${file}.${index}" ]; then
            mv -f "${file}.${index}" "${file}.$((index + 1))"
        fi
        index=$((index - 1))
    done
    mv -f "$file" "${file}.1"
}

# Usage: anet_vision_log <TAG> <message> [logFile]
anet_vision_log() {
    local tag="$1" msg="$2" file="${3:-}"
    local line="[${tag}] $(date '+%Y-%m-%d %H:%M:%S') ${msg}"
    echo "$line"
    if [ -n "$file" ]; then
        rotate_external_log "$file"
        echo "$line" >> "$file"
    fi
}

# The device-tree compatible property is a NUL-separated list. Match one whole
# token so another Rockchip chip or a board-name substring cannot enable this
# hardware-specific policy. The optional path is useful for callers inspecting
# a saved device-tree property; production startup always uses the live path.
anet_vision_is_rk3576() {
    local compatible_file="${1:-/proc/device-tree/compatible}" compatible
    [ -r "$compatible_file" ] || return 1
    while IFS= read -r -d '' compatible; do
        [ "$compatible" = rockchip,rk3576 ] && return 0
    done <"$compatible_file"
    return 1
}

# Apply defaults only at engine startup, never merely by sourcing common.sh.
# Explicit core modes (including auto, split, and an empty value) remain intact.
configure_rk3576_runtime() {
    local log_file="${1:-}" core_source=environment performance_output
    local performance_script="${ANET_VISION_INSTALL_DIR}/scripts/rk3576-performance.sh"
    anet_vision_is_rk3576 || return 0

    if [ "${ANET_VISION_RKNN_CORE_MODE+x}" != x ]; then
        ANET_VISION_RKNN_CORE_MODE=dual
        core_source=package-default
    fi
    export ANET_VISION_RKNN_CORE_MODE
    anet_vision_log RK3576 "Core mode=${ANET_VISION_RKNN_CORE_MODE} (${core_source})" "$log_file"

    if [ "${ANET_VISION_RK3576_PERFORMANCE:-1}" = 0 ]; then
        anet_vision_log RK3576 "Performance profile skipped (ANET_VISION_RK3576_PERFORMANCE=0)" "$log_file"
        return 0
    fi
    if [ ! -x "$performance_script" ]; then
        anet_vision_log RK3576 "WARNING: performance script is unavailable: ${performance_script}; continuing startup" "$log_file"
        return 0
    fi
    if performance_output="$("$performance_script" 2>&1)"; then
        anet_vision_log RK3576 "Performance profile: ${performance_script}${performance_output:+; ${performance_output}}" "$log_file"
    else
        anet_vision_log RK3576 "WARNING: performance profile was not fully applied: ${performance_script}${performance_output:+; ${performance_output}}; continuing startup" "$log_file"
    fi
    return 0
}

# ── Network contract helpers ──
is_valid_tcp_port() {
    local port="$1"
    case "$port" in
        ''|*[!0-9]*) return 1 ;;
    esac
    [ "$port" -ge 1 ] && [ "$port" -le 65535 ]
}

nginx_upstream_port() {
    local config_file="$1" upstream_name="$2"
    awk -v target="$upstream_name" '
        $1 == "upstream" && $2 == target { in_target = 1; next }
        in_target && $1 == "server" {
            endpoint = $2
            sub(/;$/, "", endpoint)
            sub(/^.*:/, "", endpoint)
            print endpoint
            exit
        }
        in_target && /}/ { in_target = 0 }
    ' "$config_file"
}

# Refuse startup before stopping the current service when the engine ports and
# packaged Nginx upstreams drift apart.
# Usage: verify_nginx_engine_port_contract <default.conf> <httpPort> <websocketPort>
verify_nginx_engine_port_contract() {
    local config_file="$1" http_port="$2" websocket_port="$3"
    local nginx_http_port nginx_websocket_port

    if [ ! -f "$config_file" ]; then
        echo "Nginx upstream config is missing: ${config_file}" >&2
        return 1
    fi
    if ! is_valid_tcp_port "$http_port"; then
        echo "Invalid ANET_VISION_HTTP_PORT: ${http_port}" >&2
        return 1
    fi
    if ! is_valid_tcp_port "$websocket_port"; then
        echo "Invalid ANET_VISION_WEBSOCKET_PORT: ${websocket_port}" >&2
        return 1
    fi

    nginx_http_port="$(nginx_upstream_port "$config_file" mvit)"
    nginx_websocket_port="$(nginx_upstream_port "$config_file" mvws)"
    if ! is_valid_tcp_port "$nginx_http_port"; then
        echo "Nginx upstream mvit has no valid TCP port in ${config_file}" >&2
        return 1
    fi
    if ! is_valid_tcp_port "$nginx_websocket_port"; then
        echo "Nginx upstream mvws has no valid TCP port in ${config_file}" >&2
        return 1
    fi
    if [ "$nginx_http_port" != "$http_port" ]; then
        echo "HTTP port mismatch: engine=${http_port}, nginx mvit=${nginx_http_port}" >&2
        return 1
    fi
    if [ "$nginx_websocket_port" != "$websocket_port" ]; then
        echo "WebSocket port mismatch: engine=${websocket_port}, nginx mvws=${nginx_websocket_port}" >&2
        return 1
    fi

    echo "HTTP=${http_port}, WebSocket=${websocket_port}"
}

# ── Directory setup ──
# Create all runtime directories needed before services start
ensure_runtime_dirs() {
    mkdir -p "${ANET_VISION_DATA_DIR}"
    mkdir -p "${ANET_VISION_LOG_DIR}"
    mkdir -p "${ANET_VISION_NGINX_TMP_DIR}/nginx_body"
    mkdir -p "${ANET_VISION_NGINX_TMP_DIR}/nginx_proxy"
    mkdir -p "${ANET_VISION_NGINX_TMP_DIR}/nginx_fastcgi"
    mkdir -p "${ANET_VISION_NGINX_TMP_DIR}/nginx_uwsgi"
    mkdir -p "${ANET_VISION_NGINX_TMP_DIR}/nginx_scgi"
    mkdir -p "${ANET_VISION_UPGRADE_DIR}"

    if [ -d "${ANET_VISION_INSTALL_DIR}/bin/nginx_conf" ]; then
        mkdir -p "${ANET_VISION_INSTALL_DIR}/bin/nginx_conf/logs"
    fi
}

# ── Process helpers ──
# Wait until a TCP port is no longer in LISTEN state (max timeout seconds)
# Usage: wait_for_port_free <port> [timeout_seconds]
wait_for_port_free() {
    local port="$1" timeout="${2:-10}" elapsed=0
    while ss -tlnp 2>/dev/null | grep -q ":${port} " && [ "$elapsed" -lt "$timeout" ]; do
        sleep 1
        elapsed=$((elapsed + 1))
    done
}

# ── Iptables helpers ──
# Add iptables rule only if it does not already exist
# Usage: iptables_ensure <rule arguments...>
iptables_ensure() {
    if ! iptables -C "$@" 2>/dev/null; then
        iptables -A "$@"
    fi
}

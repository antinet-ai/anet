#!/bin/bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd -P)"
root="$(mktemp -d)"
trap 'rm -rf -- "$root"' EXIT
export ANET_VISION_INSTALL_DIR="$root/install"
unset ANET_VISION_RKNN_CORE_MODE ANET_VISION_RK3576_PERFORMANCE
. "$repo/scripts/common.sh"
. "$repo/scripts/rk3576-performance.sh"

printf 'vendor,board\0rockchip,rk3576\0' >"$root/compatible"
anet_vision_is_rk3576 "$root/compatible"
for token in rockchip,rk3588 rockchip,rv1126b vendor,rk3576-board rockchip,rk35760; do
    printf '%s\0' "$token" >"$root/other"
    if anet_vision_is_rk3576 "$root/other"; then
        echo "Wrong chip accepted: $token" >&2
        exit 1
    fi
done
printf 'rockchip,rk3576' >"$root/truncated"
! anet_vision_is_rk3576 "$root/truncated"
! anet_vision_is_rk3576 "$root/missing"

mkdir -p "$ANET_VISION_INSTALL_DIR/scripts"
export ANET_VISION_TEST_CALLS="$root/calls"
cat >"$ANET_VISION_INSTALL_DIR/scripts/rk3576-performance.sh" <<'EOF'
#!/bin/bash
printf 'called\n' >>"$ANET_VISION_TEST_CALLS"
exit "${ANET_VISION_TEST_STATUS:-0}"
EOF
chmod +x "$ANET_VISION_INSTALL_DIR/scripts/rk3576-performance.sh"

# These overrides isolate hardware access without adding test-only production
# environment variables. No test executes a command against real sysfs.
anet_vision_is_rk3576() { return 1; }
configure_rk3576_runtime
test "${ANET_VISION_RKNN_CORE_MODE+x}" != x
test ! -e "$ANET_VISION_TEST_CALLS"
anet_vision_is_rk3576() { return 0; }
configure_rk3576_runtime >"$root/default.log"
test "$ANET_VISION_RKNN_CORE_MODE" = dual
test "$(bash -c 'printf "%s" "$ANET_VISION_RKNN_CORE_MODE"')" = dual
grep -Fq 'package-default' "$root/default.log"
test "$(wc -l <"$ANET_VISION_TEST_CALLS" | tr -d ' ')" = 1
for mode in auto core0 split ''; do
    ANET_VISION_RKNN_CORE_MODE="$mode"
    configure_rk3576_runtime >/dev/null
    test "$ANET_VISION_RKNN_CORE_MODE" = "$mode"
done

rm "$ANET_VISION_TEST_CALLS"
unset ANET_VISION_RKNN_CORE_MODE
ANET_VISION_RK3576_PERFORMANCE=0
configure_rk3576_runtime >/dev/null
test "$ANET_VISION_RKNN_CORE_MODE" = dual
test ! -e "$ANET_VISION_TEST_CALLS"
unset ANET_VISION_RK3576_PERFORMANCE
export ANET_VISION_TEST_STATUS=1
configure_rk3576_runtime >"$root/failure.log"
grep -Fq 'WARNING: performance profile was not fully applied' "$root/failure.log"
rm "$ANET_VISION_INSTALL_DIR/scripts/rk3576-performance.sh"
configure_rk3576_runtime >"$root/missing.log"
grep -Fq 'WARNING: performance script is unavailable' "$root/missing.log"

# Verify real write/readback handling against a private regular file.
printf 'schedutil\n' >"$root/governor"
anet_vision_set_governor "$root/governor" performance >/dev/null
grep -Fxq performance "$root/governor"
! anet_vision_set_governor "$root/absent" performance 2>"$root/write-error"
grep -Fq 'governor path is missing' "$root/write-error"
(
    cat() { printf 'schedutil\n'; }
    ! anet_vision_set_governor "$root/governor" performance 2>"$root/readback-error"
    grep -Fq 'governor readback mismatch' "$root/readback-error"
)
(
    anet_vision_set_governor() { echo 'Unexpected hardware write' >&2; exit 1; }
    anet_vision_is_rk3576() { return 1; }
    anet_vision_apply_rk3576_performance >/dev/null
    anet_vision_is_rk3576() { return 0; }
    ANET_VISION_RK3576_PERFORMANCE=0
    anet_vision_apply_rk3576_performance >/dev/null
)

echo 'RK3576 startup default tests passed'

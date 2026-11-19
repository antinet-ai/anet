#!/usr/bin/env bash
# The vision release checks of specs/0036, run as root inside the container
# the Dockerfile beside this file describes, booted with systemd and given a
# signed release that carries the vision tier at /releases/7 (from
# engine/scripts/release.sh --vision). Every check prints its requirement
# and stops the run when it fails.
set -euo pipefail

PASSWORD="factory floor seven lamps"
fail() { echo "FAIL $*" >&2; exit 1; }
pass() { echo "PASS $*"; }

[ -f /releases/7/anet-vision.tar ] || fail "release 7 carries no vision archive"

# VRL-6: the install unpacks the archive under root with its modes and links.
printf '%s\n%s\n' "$PASSWORD" "$PASSWORD" | /releases/7/anet service install --admin site-admin --memory-mib 1024 --threads 2 >/dev/null
vision=/opt/anet/releases/7/vision
[ "$(stat -c '%U %a' "$vision")" = "root 755" ] || fail "VRL-6 the vision folder is $(stat -c '%U %a' "$vision")"
[ "$(stat -c '%U %a' "$vision/bin/anet-vision")" = "root 755" ] || fail "VRL-6 the worker is $(stat -c '%U %a' "$vision/bin/anet-vision")"
not_root="$(find "$vision" ! -user root -print -quit)"
[ -z "$not_root" ] || fail "VRL-6 $not_root is not root's"
links="$(find "$vision" -type l | wc -l)"
[ "$links" -gt 0 ] || fail "VRL-6 the unpacked tree has no links"
outside="$(find "$vision" -type l -exec readlink -f {} \; | grep -v "^$vision/" | head -1 || true)"
[ -z "$outside" ] || fail "VRL-6 a link leaves the tree: $outside"
writable="$(find "$vision" -perm /022 ! -type l -print -quit)"
[ -z "$writable" ] || fail "VRL-6 $writable is writable by others than root"
pass "VRL-6 the vision tier is unpacked root-owned, $(find "$vision" -type f | wc -l) files and $links links inside the tree, nothing writable by others"
systemctl is-active --quiet anet || fail "VRL-7 the service did not start from the release"
/opt/anet/current/anet version | grep -q "^release 7 " || fail "VRL-7 anet version: $(/opt/anet/current/anet version)"
pass "VRL-7 the service starts from release 7 and anet version checks its vision tree"

# VRL-8: from an installed release, --vision names only the release's own worker.
mkdir -p /tmp/foreign/bin && cp "$vision/bin/anet-vision" /tmp/foreign/bin/anet-vision
serve_with() {
    /opt/anet/current/anet serve --store /tmp/s --access /tmp/a --log-dir /tmp/l --site-key-file /tmp/k \
        --socket /tmp/vision-check.sock --vision "$1" --vision-install "$2" --vision-data /tmp/d \
        --vision-memory 268435456 --vision-cpus 1 --vision-cgroup /sys/fs/cgroup --vision-chip rv1126b
}
if serve_with /tmp/foreign/bin/anet-vision "$vision" 2>/tmp/refused; then fail "VRL-8 a foreign worker was taken"; fi
grep -q -- "--vision must name $vision/bin/anet-vision" /tmp/refused || fail "VRL-8 reason: $(cat /tmp/refused)"
if serve_with "$vision/bin/anet-vision" /tmp/foreign 2>/tmp/refused; then fail "VRL-8 a foreign install was taken"; fi
grep -q -- "--vision-install must name $vision" /tmp/refused || fail "VRL-8 reason: $(cat /tmp/refused)"
pass "VRL-8 a worker or install outside the release is refused by name"

# VRL-7: a planted file, a changed library and a changed mode each stop the start.
library="$(find "$vision/lib" -maxdepth 1 -type f -name '*.so*' | head -1)"
check_refused() {
    local what="$1"
    if /opt/anet/current/anet version >/dev/null 2>/tmp/refused; then fail "VRL-7 $what was not found"; fi
    grep -q "The vision tree differs from its archive" /tmp/refused || fail "VRL-7 $what reason: $(cat /tmp/refused)"
    systemctl reset-failed anet
    if systemctl restart anet 2>/dev/null && sleep 3 && systemctl is-active --quiet anet; then fail "VRL-7 the service started with $what"; fi
    journalctl -u anet --no-pager -o cat | grep -q "The vision tree differs from its archive" || fail "VRL-7 the journal does not name $what"
    pass "VRL-7 $what stops the start: $(grep -o 'differs from its archive at [^:]*' /tmp/refused)"
}
printf 'planted' >"$vision/lib/libplanted.so"
check_refused "a planted library"
rm "$vision/lib/libplanted.so"
cp "$library" /tmp/library-copy
printf 'x' >>"$library"
check_refused "a changed library"
cp /tmp/library-copy "$library"
mode="$(stat -c %a "$library")"
if [ "$mode" = 755 ]; then chmod 0644 "$library"; else chmod 0755 "$library"; fi
check_refused "a changed mode"
chmod "$mode" "$library"
systemctl reset-failed anet
systemctl restart anet
sleep 3
systemctl is-active --quiet anet || fail "VRL-7 the restored tree does not start"
pass "VRL-7 the restored tree starts again"
echo "ALL VISION RELEASE CHECKS PASSED"

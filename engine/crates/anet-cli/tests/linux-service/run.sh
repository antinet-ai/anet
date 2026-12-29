#!/usr/bin/env bash
# The service and release checks of specs/0053, 0054, 0060, 0061, 0193 and 0194, run as root
# inside the container the Dockerfile beside this file describes, booted
# with systemd and given three signed releases at /releases/1, /releases/2
# (both from engine/scripts/release.sh) and /releases/3 (release 2 with an
# anet that exits at once), and the vendor program client.cpp at
# /client.cpp. Every check prints its requirement and stops the run when it
# fails.
set -euo pipefail

PASSWORD="factory floor seven lamps"
ADMIN="site-admin"
fail() { echo "FAIL $*" >&2; exit 1; }
pass() { echo "PASS $*"; }
journal() { journalctl -u anet --no-pager -o cat "$@"; }
main_pid() { systemctl show anet -p MainPID --value; }
current() { basename "$(readlink /opt/anet/current)"; }
status_as() { su "$1" -s /bin/sh -c "printf '%s\n' '$PASSWORD' | anet status --as $ADMIN --socket /run/anet/anet.sock"; }

for number in 1 2 3; do [ -f "/releases/$number/bundle.dsse.json" ] || fail "release $number is missing"; done
useradd --create-home --shell /bin/sh vendor
useradd --create-home --shell /bin/sh outsider

# SVC-1: refused as another account, and from outside a signed release.
if su vendor -s /bin/sh -c "/releases/1/anet service install" 2>/tmp/refused; then fail "SVC-1 non-root install ran"; fi
grep -q "must run as root" /tmp/refused || fail "SVC-1 non-root reason: $(cat /tmp/refused)"
mkdir -p /tmp/loose && cp /releases/1/anet /tmp/loose/anet
if /tmp/loose/anet service install 2>/tmp/refused; then fail "SVC-1 loose binary installed"; fi
grep -q "does not run from a signed release folder" /tmp/refused || fail "SVC-1 loose reason: $(cat /tmp/refused)"
pass "SVC-1 non-root and unsigned installs are refused"

# SBC-3: a file that is not anet's own link stops the install before it changes anything.
mkdir -p /usr/local/include && printf '/* someone else */\n' >/usr/local/include/anet_client.h
if printf 'x\nx\n' | /releases/1/anet service install --admin "$ADMIN" 2>/tmp/refused; then fail "SBC-3 install took a foreign file"; fi
grep -q "/usr/local/include/anet_client.h exists and is not anet's link" /tmp/refused || fail "SBC-3 reason: $(cat /tmp/refused)"
[ ! -e /etc/systemd/system/anet.service ] && [ ! -e /opt/anet ] && ! getent passwd anet >/dev/null || fail "SBC-3 the refused install changed the machine"
grep -q "someone else" /usr/local/include/anet_client.h || fail "SBC-3 the foreign file was touched"
rm /usr/local/include/anet_client.h
pass "SBC-3 a foreign file at an install link is refused by name, and nothing was changed"

# SVC-2, SVC-3, SVC-7: one command installs, sets up and starts.
printf '%s\n%s\n' "$PASSWORD" "$PASSWORD" | /releases/1/anet service install --admin "$ADMIN" --memory-mib 1024 --threads 2 >/tmp/keys
[ "$(wc -l </tmp/keys)" -eq 2 ] || fail "SVC-3 printed $(wc -l </tmp/keys) key lines"
IFS=: read -r _ _ uid gid _ home shell < <(getent passwd anet)
[ "$uid" -lt 1000 ] && [ "$home" = /var/lib/anet ] && [ "$shell" = /usr/sbin/nologin ] || fail "SVC-2 account $uid $home $shell"
pass "SVC-2 system account anet (uid $uid) with home /var/lib/anet and no login"
[ "$(stat -c '%U %a' /var/lib/anet)" = "anet 700" ] || fail "SVC-3 home $(stat -c '%U %a' /var/lib/anet)"
for entry in log access models records site.key; do
    [ "$(stat -c %U /var/lib/anet/$entry)" = anet ] || fail "SVC-3 $entry owner"
done
pass "SVC-3 the site is set up in /var/lib/anet, owned by anet, and both keys were printed"
[ "$(current)" = 1 ] || fail "REL-4 current is $(current)"
[ "$(stat -c '%U %a' /opt/anet/releases/1/anet)" = "root 755" ] || fail "REL-4 modes"
[ "$(stat -c '%U %a' /opt/anet/releases/1/sbom.cdx.json)" = "root 644" ] || fail "REL-4 modes"
pass "REL-4 release 1 is installed root-owned with its modes"
for file in libanet_client.so anet_client.h anet_client.hpp; do
    [ "$(stat -c '%U %a' /opt/anet/releases/1/$file)" = "root 644" ] || fail "RLC-3 $file $(stat -c '%U %a' /opt/anet/releases/1/$file)"
    [ -f "/opt/anet/current/$file" ] || fail "RLC-3 $file is not reached through /opt/anet/current"
done
grep -q '"name": *"anet-client-c"' /opt/anet/releases/1/sbom.cdx.json || fail "RLC-1 the SBOM does not list anet-client-c"
for link in /usr/local/bin/anet /usr/local/lib/libanet_client.so /usr/local/include/anet_client.h /usr/local/include/anet_client.hpp; do
    case "$(readlink "$link")" in /opt/anet/current/*) ;; *) fail "SBC-2 $link points at $(readlink "$link")" ;; esac
done
readelf -d /opt/anet/current/libanet_client.so | grep -q 'Library soname: \[libanet_client.so\]' || fail "SBC-1 soname: $(readelf -d /opt/anet/current/libanet_client.so | grep -i soname)"
ldconfig -p | grep -q 'libanet_client.so ' || fail "SBC-2 the loader cache does not hold the library"
pass "SBC-1 the library names itself libanet_client.so; SBC-2 the command, library and headers are linked into /usr/local through /opt/anet/current and the loader knows the library"
pass "RLC-1, RLC-3 the C library and its headers are in the release at 0644, reached through /opt/anet/current, and in the SBOM"

# SVC-4: the unit as written, and a restart after SIGKILL.
show() { systemctl show anet -p "$1" --value; }
[ "$(show User)" = anet ] && [ "$(show Group)" = anet ] && [ "$(show Type)" = notify ] && [ "$(show Restart)" = on-failure ] || fail "SVC-4 unit"
[ "$(stat -c '%U %G %a' /run/anet)" = "anet anet 710" ] || fail "SVC-4 runtime directory $(stat -c '%U %G %a' /run/anet)"
[ "$(stat -c '%U %G %a' /run/anet/anet.sock)" = "anet anet 660" ] || fail "SVC-9 socket $(stat -c '%U %G %a' /run/anet/anet.sock)"
if journal | grep -q "leaves no core free"; then fail "OCS-8 the log claims that no core stays free with 2 threads"; fi
pass "SVC-4 user, group, type, restart and directories; SVC-9 socket anet:anet 0660 in a 0710 folder"
killed="$(main_pid)"
kill -KILL "$killed"
for _ in $(seq 1 50); do
    pid="$(main_pid)"
    if [ "$pid" != 0 ] && [ "$pid" != "$killed" ] && [ -S /run/anet/anet.sock ]; then break; fi
    sleep 0.1
done
[ "$(main_pid)" != "$killed" ] && [ "$(main_pid)" != 0 ] || fail "SVC-4 not restarted within 5 s"
pass "SVC-4 restarted within 5 s after SIGKILL"

# SVC-5: the sandbox, scored by systemd, and no network but loopback.
score="$(systemd-analyze security anet.service --no-pager | sed -n 's/.*Overall exposure level for anet.service: \([0-9.]*\).*/\1/p')"
awk -v score="$score" 'BEGIN { exit !(score <= 2.0) }' || fail "SVC-5 exposure $score"
# A new network namespace may hold the kernel's tunnel fallback devices,
# always down and without addresses; only loopback may be up or addressed.
interfaces="$(nsenter -t "$(main_pid)" -n ip -o link show up | awk -F': ' '{print $2}' | tr '\n' ' ')"
addressed="$(nsenter -t "$(main_pid)" -n ip -o address | awk '{print $2}' | sort -u | tr '\n' ' ')"
[ "$interfaces" = "lo " ] && [ "$addressed" = "lo " ] || fail "SVC-5 interfaces up: $interfaces; addressed: $addressed"
[ "$(show RestrictAddressFamilies)" = AF_UNIX ] || fail "SVC-5 address families $(show RestrictAddressFamilies)"
pass "SVC-5 exposure $score, only loopback up or addressed in the service's network namespace, AF_UNIX only"

# SVC-6: the caps from the install's budget.
[ "$(show MemoryMax)" = "$(( (1024 + 512) * 1024 * 1024 ))" ] || fail "SVC-6 MemoryMax $(show MemoryMax)"
[ "$(show MemorySwapMax)" = 0 ] || fail "SVC-6 MemorySwapMax"
[ "$(show CPUQuotaPerSecUSec)" = 3s ] || fail "SVC-6 CPUQuota $(show CPUQuotaPerSecUSec)"
[ "$(show CPUWeight)" = idle ] || fail "SVC-6 CPUWeight $(show CPUWeight)"
grep -q -- "--memory-mib 1024 --threads 2" /etc/systemd/system/anet.service || fail "SVC-6 budget"
[ "$(show Slice)" = "-.slice" ] || fail "OCS-10 slice $(show Slice)"
pass "SVC-6 MemoryMax 1536M, no swap, CPUQuota 300 % for 2 threads, CPUWeight idle; OCS-10 beside the slices"

# SVC-7 and SVC-9: a member of the group reaches the service; others cannot.
usermod -aG anet vendor
status_as vendor >/tmp/status || fail "SVC-7 status as a member: $(cat /tmp/status)"
grep -q "^service: .* up " /tmp/status || fail "SVC-7 status output"
if status_as outsider >/tmp/status 2>&1; then fail "SVC-9 an outsider reached the socket"; fi
grep -q "Permission denied" /tmp/status || fail "SVC-9 outsider reason: $(cat /tmp/status)"
pass "SVC-7 the service answers a member of anet; SVC-9 an outsider is stopped by the file system"

# RLC-4: a vendor account builds its program against the installed release
# and reaches the service through the library.
cp /client.cpp /home/vendor/client.cpp
chown vendor /home/vendor/client.cpp
su vendor -s /bin/sh -c "cd /home/vendor && g++ -Wall -Wextra -Werror client.cpp -lanet_client -o client" || fail "SBC-2 the vendor program does not build with the short command"
client_runs() { su vendor -s /bin/sh -c "/home/vendor/client '$ADMIN' '$PASSWORD'" >/tmp/client-status && grep -q '"uptime_seconds"' /tmp/client-status; }
client_runs || fail "RLC-4 the vendor program: $(cat /tmp/client-status)"
pass "RLC-4, SBC-2 g++ client.cpp -lanet_client builds a program that logs the administrator in and reads the status through libanet_client"

# SVC-15: the memory of the idle service's control group.
peak="$(cat /sys/fs/cgroup$(show ControlGroup)/memory.peak)"
echo "MEASURE SVC-15 memory.peak of the idle service: $(( peak / 1024 / 1024 )) MiB"

# REL-9: the service records the release it runs.
started_release() { journal | grep 'event="serve_started"' | tail -1 | grep -o '"release": Number([0-9]*)' | grep -o '[0-9]*'; }
[ "$(started_release)" = 1 ] || fail "REL-9 release in serve_started: $(journal | grep serve_started | tail -1)"
pass "REL-9 serve_started records release 1"

# REL-6: update to release 2.
anet update /releases/2
[ "$(current)" = 2 ] || fail "REL-6 current is $(current)"
[ "$(started_release)" = 2 ] || fail "REL-6 serve_started records $(started_release)"
status_as vendor >/dev/null || fail "REL-6 release 2 does not answer"
client_runs || fail "SBC-2 the vendor program after the update: $(cat /tmp/client-status)"
pass "REL-6 update to release 2; it answers and records release 2"

# REL-5: an update is checked by the installed engine, never by the new one.
if /releases/1/anet update /releases/2 2>/tmp/refused; then fail "REL-6 a stranger engine updated"; fi
grep -q "must be run by the installed engine" /tmp/refused || fail "REL-6 reason: $(cat /tmp/refused)"
pass "REL-6 only the installed engine may update"

# REL-7: release 3 does not start, and the update undoes itself.
if anet update /releases/3 2>/tmp/refused; then fail "REL-7 release 3 was kept"; fi
grep -q "Release 3 did not start" /tmp/refused && grep -q "returned to release 2" /tmp/refused || fail "REL-7 reason: $(cat /tmp/refused)"
[ "$(current)" = 2 ] || fail "REL-7 current is $(current)"
status_as vendor >/dev/null || fail "REL-7 release 2 does not answer after the revert"
pass "REL-7 release 3 failed to start and the service runs release 2 again"

# REL-8: rollback to the release below, which stays refused as an update.
anet update rollback
[ "$(current)" = 1 ] || fail "REL-8 current is $(current)"
status_as vendor >/dev/null || fail "REL-8 release 1 does not answer"
if anet update /releases/1 2>/tmp/refused; then fail "REL-5 release 1 installed again"; fi
grep -q "older than release 2" /tmp/refused || fail "REL-5 reason: $(cat /tmp/refused)"
client_runs || fail "SBC-2 the vendor program after the rollback: $(cat /tmp/client-status)"
pass "REL-8 rollback to release 1; REL-5 release 1 is still refused as an update"

# SVC-11: a stop is clean.
systemctl stop anet
[ ! -e /run/anet/anet.sock ] || fail "SVC-11 socket left"
journal | grep ' event="' | tail -1 | grep -q 'event="serve_stopped"' || fail "SVC-11 last event $(journal | grep ' event="' | tail -1)"
pass "SVC-11 systemctl stop removes the socket and records serve_stopped last"

# SVC-8: uninstall keeps the site, whose log still verifies.
anet service uninstall
[ ! -e /etc/systemd/system/anet.service ] && [ ! -e /opt/anet ] || fail "SVC-8 left files"
for link in /usr/local/bin/anet /usr/local/lib/libanet_client.so /usr/local/include/anet_client.h /usr/local/include/anet_client.hpp; do
    [ ! -e "$link" ] && [ ! -L "$link" ] || fail "SBC-4 $link was left"
done
[ -d /var/lib/anet/log ] || fail "SVC-8 removed the site"
cp /releases/1/anet-audit /tmp/anet-audit
chmod 755 /tmp/anet-audit
sed -n '1s/^[^:]*: //p' /tmp/keys >/tmp/log-key
chmod 644 /tmp/log-key
# Asked for more than it holds, the log names how many records it stores.
if refusal="$(runuser -u anet -- /tmp/anet-audit export /var/lib/anet/log --from 1 --to 1000000000 --out /tmp/export.jsonl 2>&1)"; then
    fail "SVC-8 an export beyond the log's records was accepted"
fi
stored="$(printf '%s\n' "$refusal" | sed -n 's/.*only \([0-9]*\) of them are stored.*/\1/p')"
[ -n "$stored" ] || fail "SVC-8 the log's record count"
runuser -u anet -- /tmp/anet-audit export /var/lib/anet/log --from 1 --to "$stored" --out /tmp/export.jsonl
/tmp/anet-audit verify /tmp/export.jsonl --key-file /tmp/log-key >/dev/null || fail "SVC-8 the log does not verify"
pass "SBC-4 uninstall removes the four links"
pass "SVC-8 uninstall removes the program and keeps a site whose security log verifies ($(wc -l </tmp/export.jsonl) records)"

# CGM-6 and OCS-11: without an amount the budget is half of what a service
# beside the slices may use, whatever limits system.slice and the installing
# shell have, and the service keeps it under its own lower MemoryMax.
usable_mib=$(($(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1024))
limit="$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)"
if [ "$limit" != max ] && [ $((limit >> 20)) -lt "$usable_mib" ]; then usable_mib=$((limit >> 20)); fi
systemctl set-property --runtime system.slice MemoryMax=2G
systemd-run --quiet --scope -p MemoryMax=1G /releases/1/anet service install --admin "$ADMIN" --threads 2 </dev/null >/dev/null
grep -q -- "--memory-mib $((usable_mib / 2)) --threads 2" /etc/systemd/system/anet.service || fail "OCS-11 expected $((usable_mib / 2)): $(grep ExecStart /etc/systemd/system/anet.service)"
status_as vendor >/tmp/status || fail "CGM-6 status: $(cat /tmp/status)"
grep -q "of $(awk "BEGIN {printf \"%.1f\", $((usable_mib / 2)) / 1024}" | sed 's/\.0$//') GB reserved" /tmp/status || fail "CGM-6 $(grep -i reserved /tmp/status)"
anet service uninstall
pass "CGM-6, OCS-11 half of the $usable_mib MiB beside the slices, not of system.slice's 2 GB or the shell's 1 GB, and the service keeps it"

# OCS-3 and OCS-8: with one core and no --threads the service takes the
# core and says so.
systemctl set-property --runtime system.slice MemoryMax=infinity
systemd-run --quiet --scope -p AllowedCPUs=0 /releases/1/anet service install --admin "$ADMIN" </dev/null >/dev/null
grep -q -- "--threads 1\( \|$\)" /etc/systemd/system/anet.service || fail "OCS-3 $(grep ExecStart /etc/systemd/system/anet.service)"
systemctl set-property --runtime anet AllowedCPUs=0
systemctl restart anet
status_as vendor >/tmp/status || fail "OCS-3 status: $(cat /tmp/status)"
journal | grep "leaves no core free" | grep "cores=1" | grep -q "compute_priority=Idle" || fail "OCS-8 $(journal | tail -5)"
anet service uninstall
pass "OCS-3, OCS-8 the service runs on one core with one thread, and its log says that no core stays free"
echo "ALL CHECKS PASSED"

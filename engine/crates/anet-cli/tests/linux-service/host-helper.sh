#!/usr/bin/env bash
# The host helper checks of specs/0039 (HHL-1, HHL-3, HHL-7), run as root inside
# the container the Dockerfile beside this file describes, booted with systemd
# and given a signed release at /releases/1 that carries anet-host-helper.
set -euo pipefail

PASSWORD="factory floor seven lamps"
fail() { echo "FAIL $*" >&2; exit 1; }
pass() { echo "PASS $*"; }

[ -f /releases/1/anet-host-helper ] || fail "HHL-7 the release carries no anet-host-helper"
useradd --create-home --shell /bin/sh vendor

# The refused choice changes nothing.
if printf '%s\n%s\n' "$PASSWORD" "$PASSWORD" | /releases/1/anet service install --admin site-admin \
    --with-host-helper --host-network ifupdown --host-interface eth0 2>/tmp/refused; then
    fail "HHL-7 an unknown network kind was installed"
fi
grep -q "nmcli or netplan" /tmp/refused || fail "HHL-7 reason: $(cat /tmp/refused)"
[ ! -e /etc/systemd/system/anet.service ] && [ ! -e /etc/anet/host-helper.json ] || fail "HHL-7 the refused install changed the machine"
pass "HHL-7 a choice the helper would refuse stops the install before anything is written"

printf '%s\n%s\n' "$PASSWORD" "$PASSWORD" | /releases/1/anet service install --admin site-admin \
    --memory-mib 1024 --threads 2 --with-host-helper --host-output 17 >/tmp/keys 2>/tmp/install
grep -q -- "--host-helper /run/anet-host-helper/socket" /tmp/install || fail "HHL-7 the flag is not named: $(cat /tmp/install)"
for unit in anet anet-host-helper; do
    [ "$(systemctl is-active "$unit")" = active ] || fail "HHL-7 $unit is $(systemctl is-active "$unit")"
done
[ "$(systemctl show anet-host-helper -p User --value)" = "" ] || fail "HHL-1 the helper does not run as root"
pass "HHL-7 one install starts the engine and the helper, which runs as root"

[ "$(stat -c '%U %a' /etc/anet/host-helper.json)" = "root 644" ] || fail "HHL-3 config $(stat -c '%U %a' /etc/anet/host-helper.json)"
config="$(tr -d ' \n' </etc/anet/host-helper.json)"
for field in '"network":"none"' '"interfaces":[]' '"time":false' '"reboot":false' '"outputs":[17]' '"engine_user":"anet"'; do
    case "$config" in *"$field"*) ;; *) fail "HHL-7 the configuration lacks $field: $config" ;; esac
done
pass "HHL-7 the configuration holds only the named output; network, time and reboot are off"

[ "$(stat -c '%U %G %a' /run/anet-host-helper)" = "root anet 750" ] || fail "HHL-1 folder $(stat -c '%U %G %a' /run/anet-host-helper)"
[ "$(stat -c '%U %G %a' /run/anet-host-helper/socket)" = "root anet 660" ] || fail "HHL-1 socket $(stat -c '%U %G %a' /run/anet-host-helper/socket)"
pass "HHL-1 the socket is root:anet 0660 in a root:anet 0750 folder"

cat >/tmp/ask.c <<'EOF'
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
int main(int argc, char** argv) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un address = {.sun_family = AF_UNIX};
    strcpy(address.sun_path, "/run/anet-host-helper/socket");
    if (connect(fd, (struct sockaddr*)&address, sizeof(address))) { perror("connect"); return 2; }
    write(fd, argv[1], strlen(argv[1]));
    shutdown(fd, SHUT_WR);
    char answer[4096];
    ssize_t size, total = 0;
    while ((size = read(fd, answer + total, sizeof(answer) - 1 - total)) > 0) total += size;
    answer[total] = 0;
    printf("%s", answer);
    return 0;
}
EOF
gcc -o /tmp/ask /tmp/ask.c
chmod 755 /tmp/ask
ask() { runuser -u "$1" -- /tmp/ask "$2"; }

if runuser -u vendor -- /tmp/ask '{"change":"reboot","reason":"x"}' 2>/tmp/refused; then fail "HHL-1 an account outside the group reached the socket"; fi
grep -q "Permission denied" /tmp/refused || fail "HHL-1 outsider reason: $(cat /tmp/refused)"
usermod -a -G anet vendor
[ -z "$(ask vendor '{"change":"reboot","reason":"x"}')" ] || fail "HHL-1 a peer of the engine's group but not its account was answered"
pass "HHL-1 an account outside the group cannot connect, and one inside the group is closed unanswered"

answer="$(ask anet '{"change":"reboot","reason":"nightly"}')"
case "$answer" in *'"ok":false'*reboot*) ;; *) fail "HHL-3 reboot answer: $answer" ;; esac
answer="$(ask anet '{"change":"output","pin":4,"high":true}')"
case "$answer" in *'"ok":false'*4*) ;; *) fail "HHL-3 pin 4 answer: $answer" ;; esac
answer="$(ask anet '{"change":"reboot","reason":"x","extra":1}')"
case "$answer" in *'"ok":false'*) ;; *) fail "HHL-2 unknown field answer: $answer" ;; esac
answer="$(ask anet '{"change":"output","pin":17,"high":true}')"
case "$answer" in *'"ok":false'*gpio17*) ;; *) fail "HHL-4 pin 17 answer: $answer" ;; esac
journalctl -u anet-host-helper --no-pager -o cat | grep -q "reboot" || fail "HHL-4 the journal does not hold the requests"
pass "HHL-3 changes the file does not allow are refused with the reason; the allowed pin reaches its gpio file (absent here); HHL-4 the journal holds each request"

anet service uninstall
[ ! -e /etc/systemd/system/anet-host-helper.service ] && [ ! -e /etc/anet/host-helper.json ] || fail "HHL-7 uninstall left the helper"
[ "$(systemctl is-active anet-host-helper)" != active ] || fail "HHL-7 the helper still runs"
pass "HHL-7 uninstall stops and removes the helper with the engine"
echo "ALL CHECKS PASSED"

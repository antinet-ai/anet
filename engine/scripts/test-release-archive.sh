#!/usr/bin/env bash
# Checks release-archive.sh (specs/0079 PUB-3): the archive unpacks to the
# release folder under its public name with every byte and mode kept, its
# checksum file passes, and a second run or a changed archive is refused.
# A tool folder (specs/0086 PSM-8) packs without a release signature.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }
check_sha256() {
    if command -v sha256sum >/dev/null; then sha256sum -c "$1"; else shasum -a 256 -c "$1"; fi
}
mode_of() {
    if stat -c '%a' "$1" >/dev/null 2>&1; then stat -c '%a' "$1"; else stat -f '%Lp' "$1"; fi
}

release="$work/build-output-7"
mkdir "$release"
printf '#!/bin/sh\necho anet\n' >"$release/anet"
printf 'library bytes' >"$release/libanet_client.so"
printf '{"bomFormat":"CycloneDX"}' >"$release/sbom.cdx.json"
printf '{"payloadType":"test"}' >"$release/bundle.dsse.json"
chmod 0755 "$release/anet"
chmod 0644 "$release/libanet_client.so" "$release/sbom.cdx.json" "$release/bundle.dsse.json"

name="anet-7-linux-x86_64"
"$here/release-archive.sh" "$release" "$name" "$work/out"

(cd "$work/out" && check_sha256 "$name.tar.gz.sha256" >/dev/null) || fail "the checksum file does not pass"
[ "$(cut -d' ' -f3 "$work/out/$name.tar.gz.sha256")" = "$name.tar.gz" ] || fail "the checksum file names another file"

mkdir "$work/unpacked"
tar -C "$work/unpacked" -xzf "$work/out/$name.tar.gz"
[ "$(ls "$work/unpacked")" = "$name" ] || fail "the archive holds $(ls "$work/unpacked"), not $name/"
for file in anet libanet_client.so sbom.cdx.json bundle.dsse.json; do
    cmp -s "$release/$file" "$work/unpacked/$name/$file" || fail "$file changed in the archive"
    [ "$(mode_of "$release/$file")" = "$(mode_of "$work/unpacked/$name/$file")" ] || fail "$file lost its mode"
done
[ "$(ls "$work/unpacked/$name" | wc -l | tr -d ' ')" = 4 ] || fail "the archive holds files the release does not"

if "$here/release-archive.sh" "$release" "$name" "$work/out" 2>/dev/null; then
    fail "a second run overwrote the archive"
fi
printf 'x' >>"$work/out/$name.tar.gz"
if (cd "$work/out" && check_sha256 "$name.tar.gz.sha256" >/dev/null 2>&1); then
    fail "a changed archive passed its checksum"
fi
rm "$release/bundle.dsse.json"
if "$here/release-archive.sh" "$release" other "$work/out" 2>/dev/null; then
    fail "an unsigned folder was packed"
fi
tool="$work/tool"
mkdir "$tool"
printf '#!/bin/sh\necho sign\n' >"$tool/anet-sign"
chmod 0755 "$tool/anet-sign"
"$here/release-archive.sh" "$tool" anet-sign-7-linux-x86_64 "$work/out" tool
mkdir "$work/tool-unpacked"
tar -C "$work/tool-unpacked" -xzf "$work/out/anet-sign-7-linux-x86_64.tar.gz"
cmp -s "$tool/anet-sign" "$work/tool-unpacked/anet-sign-7-linux-x86_64/anet-sign" || fail "the tool changed in its archive"
[ "$(mode_of "$work/tool-unpacked/anet-sign-7-linux-x86_64/anet-sign")" = 755 ] || fail "the tool lost its mode"
if "$here/release-archive.sh" "$tool" other "$work/out" unknown 2>/dev/null; then
    fail "an unknown kind was packed"
fi
echo "release archive: ALL CHECKS PASSED"

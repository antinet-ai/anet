#!/usr/bin/env bash
# Checks install.sh (specs/0079 PUB-7, PUB-12, PUB-17; specs/0147 TWI-9; specs/0181 OPR-8)
# against a real signed release archive for this machine, in a throwaway
# home folder, with a throwaway installer signing key:
#
#   release/public/test-install.sh <anet-<n>-<platform>.tar.gz> [<anet-<m>-<platform>.tar.gz>]
#
# The archive's .sha256 must lie beside it. The provenance itself needs a
# release signed by the workflow, so this checks its refusals only. A second,
# newer archive is installed over the first, as an update for the account.
set -euo pipefail

[ $# -eq 1 ] || [ $# -eq 2 ] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
here="$(cd "$(dirname "$0")" && pwd)"
source_archive="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
name="$(basename "$source_archive" .tar.gz)"
number="$(printf '%s' "$name" | cut -d- -f2)"

work="$(mktemp -d)"
trap 'chmod -R u+w "$work" 2>/dev/null; rm -rf "$work"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

mkdir "$work/carried"
cp "$source_archive" "$source_archive.sha256" "$work/carried/"
archive="$work/carried/$name.tar.gz"
ssh-keygen -q -t ed25519 -N "" -C "" -f "$work/installer-key"
installer_key="$(cut -d' ' -f1,2 "$work/installer-key.pub")"
sign() { rm -f "$1.sig" && ssh-keygen -q -Y sign -f "$work/installer-key" -n anet-release "$1"; }
sign "$archive"

release_key="$(mkdir "$work/peek" && tar -C "$work/peek" -xzf "$archive" && "$work/peek/$name/anet" version | sed -n 's/^release key //p')"
[ -n "$release_key" ] || fail "the archive's engine prints no release key"

"$here/stamp-install.sh" "$here/install.sh" "$release_key" "$installer_key" "$work/install.sh"
other_key="ed25519:$(printf '0%.0s' $(seq 64)) ml-dsa-65:$(printf '0%.0s' $(seq 64))"
"$here/stamp-install.sh" "$here/install.sh" "$other_key" "$installer_key" "$work/install-other-key.sh"

run() {
    local home="$1"
    shift
    HOME="$home" bash "$@"
}
refused() {
    local reason="$1"
    shift
    if run "$work/home-refused" "$@" >"$work/out" 2>&1; then
        cat "$work/out" >&2
        fail "$reason was installed"
    fi
    [ ! -e "$work/home-refused/.local/share/anet" ] || fail "$reason left an install behind"
}
mkdir "$work/home-refused"

# An unstamped copy refuses before anything else.
refused "an install from an unstamped script" "$here/install.sh" --archive "$archive" --no-provenance
grep -q "carries no release keys" "$work/out" || fail "the unstamped refusal does not say why"

# Another platform and a variant are refused before any download, naming the
# platform there is a release for.
mkdir "$work/bin"
printf '#!/bin/sh\ntouch "%s"\nexit 1\n' "$work/downloaded" >"$work/bin/curl"
printf '#!/bin/sh\n[ "$1" = -s ] && echo "$TEST_SYSTEM" || echo "$TEST_MACHINE"\n' >"$work/bin/uname"
chmod 755 "$work/bin/curl" "$work/bin/uname"
refused_before_download() {
    local system="$1" machine="$2"
    shift 2
    TEST_SYSTEM="$system" TEST_MACHINE="$machine" PATH="$work/bin:$PATH" \
        refused "an install for $system $machine $*" "$work/install.sh" "$@"
    [ ! -e "$work/downloaded" ] || fail "the install for $system $machine $* tried a download"
    grep -q "there is one for Linux x86-64" "$work/out" || fail "the refusal for $system $machine $* names no platform"
}
refused_before_download Linux aarch64
refused_before_download Darwin arm64
refused_before_download Linux x86_64 --variant cuda
refused_before_download Linux aarch64 --variant cuda-jetpack6

# An enterprise install offline needs the Sigstore bundle and the root.
refused "an offline enterprise install without its bundle" "$work/install.sh" --archive "$archive" --enterprise
grep -q -- "--bundle\|cosign" "$work/out" || fail "the missing bundle is not named"

# An archive that is not the one the release workflow signed is refused,
# whatever its checksum says.
cp "$archive" "$work/carried/signed.tar.gz"
printf 'x' >>"$archive"
(cd "$work/carried" && if command -v sha256sum >/dev/null; then sha256sum "$name.tar.gz"; else shasum -a 256 "$name.tar.gz"; fi >"$name.tar.gz.sha256")
refused "an archive the workflow did not sign" "$work/install.sh" --archive "$archive"
grep -q "was not signed by Antinet's release workflow" "$work/out" || fail "the signature refusal does not say why"
cp "$work/carried/signed.tar.gz" "$archive"
cp "$source_archive.sha256" "$archive.sha256"

# A Sigstore bundle that does not belong to the archive is refused.
if command -v cosign >/dev/null; then
    printf '{"mediaType":"application/vnd.dev.sigstore.bundle.v0.3+json"}' >"$work/carried/not-a-bundle.json"
    printf '{}' >"$work/carried/trusted-root.jsonl"
    refused "an archive with a foreign provenance bundle" "$work/install.sh" --archive "$archive" \
        --bundle "$work/carried/not-a-bundle.json" --trusted-root "$work/carried/trusted-root.jsonl"
    grep -q "was not signed by" "$work/out" || fail "the signature refusal does not say why"
fi

# A changed archive fails its checksum.
cp "$archive" "$work/carried/changed.tar.gz"
printf 'x' >>"$archive"
refused "a changed archive" "$work/install.sh" --archive "$archive" --no-provenance
grep -q "does not match its SHA-256" "$work/out" || fail "the checksum refusal does not say why"
cp "$work/carried/changed.tar.gz" "$archive"

# A release whose engine carries another key than the pinned one is refused.
refused "a release with another key" "$work/install-other-key.sh" --archive "$archive" --no-provenance
grep -q "another release key" "$work/out" || fail "the key refusal does not say why"

# An archive holding a path outside its folder is refused before unpacking.
mkdir -p "$work/evil/$name"
printf 'x' >"$work/evil/escape"
(cd "$work/evil" && tar -czf "$work/carried/evil.tar.gz" "$name" escape)
cp "$work/carried/evil.tar.gz" "$archive"
(cd "$work/carried" && if command -v sha256sum >/dev/null; then sha256sum "$name.tar.gz"; else shasum -a 256 "$name.tar.gz"; fi >"$name.tar.gz.sha256")
sign "$archive"
refused "an archive with a second top-level entry" "$work/install.sh" --archive "$archive"
grep -q "does not hold only" "$work/out" || { cat "$work/out" >&2; fail "the layout refusal does not say why"; }
cp "$source_archive" "$archive"
cp "$source_archive.sha256" "$archive.sha256"
sign "$archive"

# The default install checks the signature and installs for the account,
# with no administrator rights, on Linux and macOS alike.
mkdir "$work/home"
run "$work/home" "$work/install.sh" --archive "$archive" >"$work/out" 2>&1 ||
    { cat "$work/out" >&2; fail "the install failed"; }
grep -q "carries the release workflow's signature" "$work/out" || fail "the install does not say the signature was checked"
printed="$("$work/home/.local/bin/anet" version)"
printf '%s\n' "$printed" | grep -qx "release $number (.*)" || fail "the linked anet is not release $number"
[ "$(readlink "$work/home/.local/share/anet/current")" = "$work/home/.local/share/anet/releases/$number" ] ||
    fail "current does not point at release $number"
run "$work/home" "$work/install.sh" --archive "$archive" >"$work/out" 2>&1 ||
    { cat "$work/out" >&2; fail "a second install of the same release failed"; }

# An installed folder that no longer verifies is refused and stays current.
mv "$work/home/.local/share/anet/releases/$number/anet" "$work/anet-aside"
printf '#!/bin/sh\necho changed\n' >"$work/home/.local/share/anet/releases/$number/anet"
chmod 755 "$work/home/.local/share/anet/releases/$number/anet"
run "$work/home" "$work/install.sh" --archive "$archive" >"$work/out" 2>&1 &&
    fail "an installed folder that was changed was made current"
grep -q "is not the release in" "$work/out" || fail "the changed folder's refusal does not say why"
mv "$work/anet-aside" "$work/home/.local/share/anet/releases/$number/anet"

# A newer release installed over the first becomes current, and the first
# stays a release that verifies, to go back to.
if [ $# -eq 2 ]; then
    newer_source="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
    newer_name="$(basename "$newer_source" .tar.gz)"
    newer_number="$(printf '%s' "$newer_name" | cut -d- -f2)"
    cp "$newer_source" "$newer_source.sha256" "$work/carried/"
    sign "$work/carried/$newer_name.tar.gz"
    run "$work/home" "$work/install.sh" --archive "$work/carried/$newer_name.tar.gz" >"$work/out" 2>&1 ||
        { cat "$work/out" >&2; fail "the update to release $newer_number failed"; }
    printed="$("$work/home/.local/bin/anet" version)"
    printf '%s\n' "$printed" | grep -qx "release $newer_number (.*)" ||
        fail "the linked anet is not release $newer_number after the update"
    [ "$(readlink "$work/home/.local/share/anet/current")" = "$work/home/.local/share/anet/releases/$newer_number" ] ||
        fail "current does not point at release $newer_number after the update"
    "$work/home/.local/share/anet/releases/$number/anet" version >"$work/out" 2>&1 ||
        { cat "$work/out" >&2; fail "release $number no longer verifies after the update"; }
    run "$work/home" "$work/install.sh" --archive "$archive" >"$work/out" 2>&1 ||
        { cat "$work/out" >&2; fail "going back to release $number failed"; }
    printed="$("$work/home/.local/bin/anet" version)"
    printf '%s\n' "$printed" | grep -qx "release $number (.*)" ||
        fail "the linked anet is not release $number after going back"
    "$work/home/.local/share/anet/releases/$newer_number/anet" version >"$work/out" 2>&1 ||
        { cat "$work/out" >&2; fail "release $newer_number no longer verifies after going back"; }
fi
echo "install.sh: ALL CHECKS PASSED"

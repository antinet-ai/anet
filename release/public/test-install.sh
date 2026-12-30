#!/usr/bin/env bash
# Checks install.sh (specs/0079 PUB-7, PUB-12, PUB-17; specs/0147 TWI-9; specs/0181 OPR-13,
# OPR-14; specs/0187)
# against a real signed release archive for this machine, in a throwaway
# home folder, with a throwaway installer signing key:
#
#   release/public/test-install.sh <anet-<n>-<platform>.tar.gz> [<anet-<m>-<platform>.tar.gz>]
#
# The archive's .sha256 must lie beside it. The provenance itself needs a
# release signed by the workflow, so this checks its refusals only. A second,
# newer archive is installed over the first, as an update for the account.
# What a person sees in a terminal is checked by test-install-terminal.py.
set -euo pipefail

[ $# -eq 1 ] || [ $# -eq 2 ] || { sed -n '2,/^set /p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' >&2; exit 2; }
[ "$(id -u)" != 0 ] || { echo "test-install.sh: run this as an ordinary account; root can write a file without write permission" >&2; exit 2; }
here="$(cd "$(dirname "$0")" && pwd)"
source_archive="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
name="$(basename "$source_archive" .tar.gz)"
number="$(printf '%s' "$name" | cut -d- -f2)"

case "$(uname -s)" in
    # The file bash reads in a new terminal.
    Darwin) is_mac=yes start_up_name=.bash_profile ;;
    *) is_mac=no start_up_name=.bashrc ;;
esac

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
    env -u ZDOTDIR -u XDG_CONFIG_HOME HOME="$home" SHELL="${test_shell-/bin/bash}" bash "$@"
}
refused() {
    local reason="$1"
    shift
    if run "$work/home-refused" "$@" >"$work/out" 2>&1; then
        cat "$work/out" >&2
        fail "$reason was installed"
    fi
    [ ! -e "$work/home-refused/.local/share/anet" ] || fail "$reason left an install behind"
    [ ! -e "$work/home-refused/$start_up_name" ] || fail "$reason changed a start-up file"
}
mkdir "$work/home-refused"

# An unstamped copy refuses before anything else.
refused "an install from an unstamped script" "$here/install.sh" --archive "$archive" --no-provenance
grep -q "carries no release keys" "$work/out" || fail "the unstamped refusal does not say why"

# Another platform, a variant, an older macOS and an enterprise install on a
# Mac are refused before any download, saying what there is.
mkdir "$work/bin"
printf '#!/bin/sh\ntouch "%s"\nexit 1\n' "$work/downloaded" >"$work/bin/curl"
printf '#!/bin/sh\n[ "$1" = -s ] && echo "$TEST_SYSTEM" || echo "$TEST_MACHINE"\n' >"$work/bin/uname"
printf '#!/bin/sh\necho "$TEST_MACOS"\n' >"$work/bin/sw_vers"
chmod 755 "$work/bin/curl" "$work/bin/uname" "$work/bin/sw_vers"
refused_before_download() {
    local reason="$1" system="$2" machine="$3"
    shift 3
    TEST_MACOS="${test_macos-15.6}" TEST_SYSTEM="$system" TEST_MACHINE="$machine" PATH="$work/bin:$PATH" \
        refused "an install for $system $machine $*" "$work/install.sh" "$@"
    [ ! -e "$work/downloaded" ] || fail "the install for $system $machine $* tried a download"
    grep -q "$reason" "$work/out" || fail "the refusal for $system $machine $* does not say why"
}
platforms="there is one for Linux x86-64 and one for Macs with Apple chips"
refused_before_download "$platforms" Linux aarch64
refused_before_download "$platforms" Darwin x86_64
refused_before_download "$platforms" Linux x86_64 --variant cuda
refused_before_download "$platforms" Darwin arm64 --variant cuda
refused_before_download "$platforms" Linux aarch64 --variant cuda-jetpack6
test_macos=14.8.1 refused_before_download "need macOS 15 or later" Darwin arm64
refused_before_download "exists on Linux only" Darwin arm64 --enterprise

# An enterprise install offline needs the Sigstore bundle and the root.
if [ "$is_mac" = no ]; then
    refused "an offline enterprise install without its bundle" "$work/install.sh" --archive "$archive" --enterprise
    grep -q -- "--bundle\|cosign" "$work/out" || fail "the missing bundle is not named"
fi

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

# So is one whose path leaves its folder by "..", however long the list after
# it: a check that stops reading at the first match must not count as passed.
python3 - "$name" "$archive" <<'ARCHIVE'
import sys, tarfile
folder, archive = sys.argv[1:]
with tarfile.open(archive, "w:gz") as made:
    made.addfile(tarfile.TarInfo(f"{folder}/../../escape"))
    for number in range(20000):
        made.addfile(tarfile.TarInfo(f"{folder}/a-file-with-a-long-name-{number}"))
ARCHIVE
(cd "$work/carried" && if command -v sha256sum >/dev/null; then sha256sum "$name.tar.gz"; else shasum -a 256 "$name.tar.gz"; fi >"$name.tar.gz.sha256")
sign "$archive"
refused "an archive with a path that leaves its folder" "$work/install.sh" --archive "$archive"
grep -q "holds a path outside its folder" "$work/out" || fail "the refusal of a path outside the folder does not say why"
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

# How `anet` is found afterwards (specs/0187). Each case is an install into a
# home folder of its own, and all of them run side by side.
path_line='export PATH="$HOME/.local/bin:$PATH"'
start_up_line='case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac'
begin_case() {
    local case_name="$1"
    shift
    { run "$work/case-$case_name" "$work/install.sh" --archive "$archive" "$@" >"$work/case-$case_name.out" 2>&1 &&
        touch "$work/case-$case_name.passed"; } &
}
limit_cases="limit-own limit-parent"
[ "$is_mac" = no ] || limit_cases=""
for case_name in content no-newline link read-only empty-shell dash missing-shell option memory-16 memory-24 $limit_cases; do
    mkdir "$work/case-$case_name"
done
printf 'alias ll="ls -l"\n' >"$work/case-content/$start_up_name"
printf 'alias ll="ls -l"' >"$work/case-no-newline/$start_up_name"
printf 'alias ll="ls -l"\n' >"$work/case-link/kept-elsewhere"
ln -s kept-elsewhere "$work/case-link/$start_up_name"
printf 'alias ll="ls -l"\n' >"$work/case-read-only/$start_up_name"
chmod 444 "$work/case-read-only/$start_up_name"

# Reports the memory of a machine sold with 16 or 24 GB, less what its
# firmware keeps.
mkdir "$work/bin-memory"
printf '#!/bin/sh\n[ "$1" = _PHYS_PAGES ] && echo "$TEST_PAGES" || exec "%s" "$@"\n' "$(command -v getconf)" >"$work/bin-memory/getconf"
printf '#!/bin/sh\n[ "$2" = hw.memsize ] && echo $((TEST_PAGES * TEST_PAGE_BYTES)) || exec "%s" "$@"\n' "$(command -v sysctl || echo false)" >"$work/bin-memory/sysctl"
chmod 755 "$work/bin-memory/getconf" "$work/bin-memory/sysctl"
# Reports the limits of a made-up cgroup, never those of the machine that
# runs this test: $TEST_OWN_LIMIT on the installer's own group, and
# $TEST_PARENT_LIMIT on the group above it.
cat >"$work/bin-memory/cat" <<EOF
#!/bin/sh
case "\$1" in
    /proc/self/cgroup) echo "0::/parent/own" ;;
    /sys/fs/cgroup/parent/own/memory.max) echo "\${TEST_OWN_LIMIT:-max}" ;;
    /sys/fs/cgroup/parent/memory.max) echo "\${TEST_PARENT_LIMIT:-max}" ;;
    /sys/fs/cgroup/*) exit 1 ;;
    *) exec "$(command -v cat)" "\$@" ;;
esac
EOF
chmod 755 "$work/bin-memory/cat"
page_bytes="$(getconf PAGE_SIZE)"
export TEST_PAGE_BYTES="$page_bytes"

begin_case content
begin_case no-newline
begin_case link
begin_case read-only
test_shell="" begin_case empty-shell
test_shell=/bin/dash begin_case dash
test_shell=/no/such/bash begin_case missing-shell
begin_case option --no-shell-changes
TEST_PAGES=$((15600 * 1048576 / page_bytes)) PATH="$work/bin-memory:$PATH" begin_case memory-16
TEST_PAGES=$((23600 * 1048576 / page_bytes)) PATH="$work/bin-memory:$PATH" begin_case memory-24
if [ "$is_mac" = no ]; then
    TEST_OWN_LIMIT=$((9 << 30)) TEST_PAGES=$((23600 * 1048576 / page_bytes)) PATH="$work/bin-memory:$PATH" begin_case limit-own
    TEST_PARENT_LIMIT=$((9 << 30)) TEST_PAGES=$((23600 * 1048576 / page_bytes)) PATH="$work/bin-memory:$PATH" begin_case limit-parent
fi
wait
for case_folder in "$work"/case-*/; do
    case_name="$(basename "$case_folder")"
    [ -e "$work/$case_name.passed" ] || { cat "$work/$case_name.out" >&2; fail "the install of $case_name failed"; }
    grep -qF "install.sh: to use anet in this terminal, run: $path_line" "$work/$case_name.out" ||
        fail "the install of $case_name does not say how to use anet in this terminal"
done

# The line comes after every byte that was in the file, and a link stays one.
printf 'alias ll="ls -l"\n%s\n' "$start_up_line" >"$work/expected"
for case_name in content no-newline link; do
    cmp "$work/expected" "$work/case-$case_name/$start_up_name" || fail "$case_name: the start-up file is not the old one and the line"
    grep -qF "added one line to $work/case-$case_name/$start_up_name" "$work/case-$case_name.out" || fail "$case_name: the changed file is not named"
done
[ -L "$work/case-link/$start_up_name" ] || fail "a start-up file that was a link is one no longer"

# Where no file may or can be changed, none is, and both lines are printed.
unchanged() {
    local case_name="$1" named_file="$2"
    grep -qF "add this line to $work/case-$case_name/$named_file: $start_up_line" "$work/case-$case_name.out" ||
        fail "$case_name: the line for new terminals is not printed"
    # An emulated x86-64 machine keeps a cache of its own in .cache.
    [ -z "$(find "$work/case-$case_name" -mindepth 1 -maxdepth 1 ! -name .local ! -name "$start_up_name" ! -name .cache)" ] ||
        fail "$case_name: the install made another file in the home folder"
}
unchanged read-only "$start_up_name"
[ "$(cat "$work/case-read-only/$start_up_name")" = 'alias ll="ls -l"' ] || fail "a read-only start-up file was changed"
unchanged empty-shell .profile
unchanged dash .profile
unchanged missing-shell .profile
unchanged option "$start_up_name"
for case_name in empty-shell dash missing-shell option; do
    [ ! -e "$work/case-$case_name/$start_up_name" ] || fail "$case_name: a start-up file was made"
done

# The last message names a model that fits the machine.
[ "$(tail -n 1 "$work/case-memory-16.out" | grep -c "anet pull qwen3:4b, then anet chat qwen3:4b")" = 1 ] ||
    fail "a machine with 16 GB is not pointed to qwen3:4b"
[ "$(tail -n 1 "$work/case-memory-24.out" | grep -c "anet pull gpt-oss:20b, then anet chat gpt-oss:20b")" = 1 ] ||
    fail "a machine with 24 GB is not pointed to gpt-oss:20b"
for case_name in $limit_cases; do
    [ "$(tail -n 1 "$work/case-$case_name.out" | grep -c "anet pull qwen3:4b, then anet chat qwen3:4b")" = 1 ] ||
        fail "$case_name: 24 GB under a limit of 9 GB is not pointed to qwen3:4b"
done
echo "install.sh: ALL CHECKS PASSED"

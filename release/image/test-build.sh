#!/usr/bin/env bash
# Shows that release/image/build.sh refuses what is not the signed release
# (specs/0204 IMG-3), with copies of a release page that are each wrong in
# one way:
#
#   release/image/test-build.sh <n> <folder of the release page's files> <public-key.json>
#
# The page itself must build; run build.sh on it first.
set -euo pipefail
shopt -s inherit_errexit

[ $# -eq 3 ] || { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
release="$1" page="$2" public_key="$3"
here="$(cd "$(dirname "$0")" && pwd)"
case "$(uname -m)" in
    x86_64) platform=linux-x86_64 ;;
    aarch64) platform=linux-aarch64 ;;
    *) echo "test-build.sh: no image is built on $(uname -m)" >&2; exit 2 ;;
esac
archive="anet-$release-$platform.tar.gz"
tag="anet-image-refused:$$"

work="$(mktemp -d)"
finish() {
    local code=$?
    docker image rm -f "$tag" >/dev/null 2>&1 || true
    rm -rf "$work"
    exit "$code"
}
trap finish EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }
copy_of_page() {
    mkdir "$work/$1"
    cp "$page/$archive" "$page/$archive.sha256" "$page/$archive.sig" "$page/install.sh" "$work/$1/"
}
# Builds from <folder> as release <number> with <key file> and fails unless
# the build is refused with <words> in what it prints.
refused() {
    local what="$1" number="$2" folder="$3" key="$4" words="$5" printed
    if printed="$("$here/build.sh" --release "$number" --page "$folder" --public-key "$key" \
        --revision 0000000000000000000000000000000000000000 --tag "$tag" 2>&1)"; then
        fail "$what: the build went through"
    fi
    grep -F -- "$words" <<<"$printed" >/dev/null || fail "$what: the build failed for another reason: $(tail -n 15 <<<"$printed")"
    if docker image inspect "$tag" >/dev/null 2>&1 && [ "$what" != "another release key" ]; then
        fail "$what: an image was loaded all the same"
    fi
    echo "refused: $what"
}

copy_of_page changed-archive
python3 -I - "$work/changed-archive/$archive" <<'CHANGE_ONE_BYTE'
import sys
path = sys.argv[1]
with open(path, "rb") as file:
    content = bytearray(file.read())
content[len(content) // 2] ^= 0x01
with open(path, "wb") as file:
    file.write(content)
CHANGE_ONE_BYTE
(cd "$work/changed-archive" && sha256sum "$archive" >"$archive.sha256")
refused "an archive with one byte changed and a checksum to match" "$release" "$work/changed-archive" "$public_key" \
    "was not signed by Antinet's release workflow"

copy_of_page other-signer
ssh-keygen -q -t ed25519 -N "" -C "" -f "$work/other-key"
rm "$work/other-signer/$archive.sig"
ssh-keygen -q -Y sign -f "$work/other-key" -n anet-release "$work/other-signer/$archive"
refused "a signature made with another key" "$release" "$work/other-signer" "$public_key" \
    "was not signed by Antinet's release workflow"

# The same signed bytes under the next release's name.
next=$((release + 1))
mkdir "$work/renamed"
cp "$page/install.sh" "$work/renamed/"
cp "$page/$archive" "$work/renamed/anet-$next-$platform.tar.gz"
cp "$page/$archive.sig" "$work/renamed/anet-$next-$platform.tar.gz.sig"
(cd "$work/renamed" && sha256sum "anet-$next-$platform.tar.gz" >"anet-$next-$platform.tar.gz.sha256")
refused "the archive of release $release named as release $next" "$next" "$work/renamed" "$public_key" \
    "does not hold only anet-$next-$platform/"

python3 -I - "$work/other-public-key.json" <<'OTHER_KEY'
import base64, json, os, sys
with open(sys.argv[1], "w") as file:
    json.dump({"format_version": 1,
               "ed25519": base64.b64encode(os.urandom(32)).decode(),
               "ml_dsa_65": base64.b64encode(os.urandom(1952)).decode()}, file)
OTHER_KEY
refused "another release key" "$release" "$page" "$work/other-public-key.json" \
    "does not carry the key of"

echo "test-build.sh: ALL FOUR WERE REFUSED"

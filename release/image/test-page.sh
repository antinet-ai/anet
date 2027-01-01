#!/usr/bin/env bash
# Makes, from a bare release archive, the files a release page would hold for
# it, so that release/image/build.sh can be run without a published release
# (specs/0204 IMG-19):
#
#   release/image/test-page.sh <anet-<n>-<platform>.tar.gz> <new folder>
#
# The archive's .sha256 must lie beside it. The installer's signature is made
# with a throwaway key, which is deleted, and install.sh is stamped with that
# key and with the release key the archive's own anet prints; what the release
# workflow signs is therefore not checked by a build from this folder.
set -euo pipefail
shopt -s inherit_errexit

[ $# -eq 2 ] || { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
archive="$1" folder="$2"
here="$(cd "$(dirname "$0")" && pwd)"
[ -f "$archive" ] && [ -f "$archive.sha256" ] || { echo "test-page.sh: $archive or its .sha256 is missing" >&2; exit 1; }
[ ! -e "$folder" ] || { echo "test-page.sh: $folder already exists" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir "$folder"
cp "$archive" "$archive.sha256" "$folder/"
file_name="$(basename "$archive")"

ssh-keygen -q -t ed25519 -N "" -C "" -f "$work/installer-key"
ssh-keygen -q -Y sign -f "$work/installer-key" -n anet-release "$folder/$file_name"

tar -C "$work" -xzf "$archive"
release_key="$("$work/${file_name%.tar.gz}/anet" version | sed -n 's/^release key //p')"
"$here/../public/stamp-install.sh" "$here/../public/install.sh" "$release_key" \
    "$(cut -d' ' -f1,2 "$work/installer-key.pub")" "$folder/install.sh"
echo "test-page.sh: $folder holds $file_name with a throwaway installer's signature" >&2

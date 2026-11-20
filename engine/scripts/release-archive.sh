#!/usr/bin/env bash
# Packs a signed release folder for the public release page (specs/0079
# PUB-3):
#
#   engine/scripts/release-archive.sh <release folder> <name> <output folder>
#
# writes <output folder>/<name>.tar.gz, holding the folder as <name>/ with
# every file's mode kept, and <name>.tar.gz.sha256 in sha256sum's format.
set -euo pipefail

[ $# -eq 3 ] || { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
release_folder="$1" name="$2" output_folder="$3"

[ -d "$release_folder" ] || { echo "release-archive.sh: $release_folder is not a folder" >&2; exit 1; }
[ -f "$release_folder/bundle.dsse.json" ] ||
    { echo "release-archive.sh: $release_folder holds no bundle.dsse.json; sign it first" >&2; exit 1; }
case "$name" in
    '' | */* | .*) echo "release-archive.sh: $name is not a plain file name" >&2; exit 1 ;;
esac
mkdir -p "$output_folder"
archive="$output_folder/$name.tar.gz"
for file in "$archive" "$archive.sha256"; do
    [ -e "$file" ] && { echo "release-archive.sh: $file already exists" >&2; exit 1; }
done

# The folder is copied under its public name so the archive holds exactly
# <name>/ whatever the release folder is called on the build machine.
packing="$(mktemp -d)"
trap 'rm -rf "$packing"' EXIT
cp -Rp "$release_folder" "$packing/$name"
tar -C "$packing" -czf "$archive.partial" "$name"
mv "$archive.partial" "$archive"

if command -v sha256sum >/dev/null; then
    digest="$(sha256sum "$archive" | cut -d' ' -f1)"
else
    digest="$(shasum -a 256 "$archive" | cut -d' ' -f1)"
fi
printf '%s  %s\n' "$digest" "$name.tar.gz" >"$archive.sha256"
echo "release-archive.sh: $archive" >&2

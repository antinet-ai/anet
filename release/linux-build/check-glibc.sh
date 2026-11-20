#!/usr/bin/env bash
# Refuses a Linux release whose executables or libraries need a newer glibc
# than the floor, then starts its `anet version` (specs/0079 PUB-13):
#
#   release/linux-build/check-glibc.sh <release folder> <highest glibc version allowed>
#
# Run it inside the build image, whose own glibc is the floor, so the start
# also shows the release loads there.
set -euo pipefail

[ $# -eq 2 ] || { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
folder="$1" floor="$2"

checked=0
for file in "$folder"/*; do
    [ -f "$file" ] || continue
    head -c 4 "$file" | grep -q 'ELF' || continue
    highest="$(objdump -T "$file" | grep -o 'GLIBC_[0-9][0-9.]*' | sed 's/GLIBC_//' | sort -uV | tail -n 1)"
    [ -n "$highest" ] || { echo "check-glibc.sh: $file names no glibc version" >&2; exit 1; }
    if [ "$(printf '%s\n%s\n' "$highest" "$floor" | sort -V | tail -n 1)" != "$floor" ]; then
        echo "check-glibc.sh: $(basename "$file") needs glibc $highest, above the floor $floor" >&2
        exit 1
    fi
    echo "check-glibc.sh: $(basename "$file") needs glibc $highest" >&2
    checked=$((checked + 1))
done
[ "$checked" -gt 0 ] || { echo "check-glibc.sh: $folder holds no executable" >&2; exit 1; }
"$folder/anet" version

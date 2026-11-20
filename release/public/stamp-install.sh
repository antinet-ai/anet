#!/usr/bin/env bash
# Writes the release key into a copy of install.sh (specs/0079 PUB-7):
#
#   release/public/stamp-install.sh <install.sh> "<release key line>" <output>
#
# The key line is what `anet version` prints after "release key ".
set -euo pipefail

[ $# -eq 3 ] || { sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
source_script="$1" release_key="$2" output="$3"

pattern='^ed25519:[0-9a-f]{64} ml-dsa-65:[0-9a-f]{64}$'
[[ "$release_key" =~ $pattern ]] || { echo "stamp-install.sh: \"$release_key\" is not a release key line" >&2; exit 1; }
[ "$(grep -cx 'pinned_release_key=""' "$source_script")" = 1 ] ||
    { echo "stamp-install.sh: $source_script has no single empty pinned_release_key line" >&2; exit 1; }
[ -e "$output" ] && { echo "stamp-install.sh: $output already exists" >&2; exit 1; }

sed "s/^pinned_release_key=\"\"\$/pinned_release_key=\"$release_key\"/" "$source_script" >"$output.partial"
chmod 0755 "$output.partial"
mv "$output.partial" "$output"

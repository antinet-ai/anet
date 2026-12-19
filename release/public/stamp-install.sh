#!/usr/bin/env bash
# Writes the release key and the installer signing key into a copy of
# install.sh (specs/0079 PUB-7, specs/0147 TWI-9):
#
#   release/public/stamp-install.sh <install.sh> "<release key line>" "<installer key>" <output>
#
# The key line is what `anet version` prints after "release key "; the
# installer key is the OpenSSH public key "ssh-ed25519 AAAA...".
set -euo pipefail

[ $# -eq 4 ] || { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
source_script="$1" release_key="$2" installer_key="$3" output="$4"

pattern='^ed25519:[0-9a-f]{64} ml-dsa-65:[0-9a-f]{64}$'
[[ "$release_key" =~ $pattern ]] || { echo "stamp-install.sh: \"$release_key\" is not a release key line" >&2; exit 1; }
installer_pattern='^ssh-ed25519 [A-Za-z0-9+/]{68}$'
[[ "$installer_key" =~ $installer_pattern ]] || { echo "stamp-install.sh: \"$installer_key\" is not an ssh-ed25519 public key without a comment" >&2; exit 1; }
[ "$(grep -cx 'pinned_installer_key=""' "$source_script")" = 1 ] ||
    { echo "stamp-install.sh: $source_script has no single empty pinned_installer_key line" >&2; exit 1; }
[ "$(grep -cx 'pinned_release_key=""' "$source_script")" = 1 ] ||
    { echo "stamp-install.sh: $source_script has no single empty pinned_release_key line" >&2; exit 1; }
[ -e "$output" ] && { echo "stamp-install.sh: $output already exists" >&2; exit 1; }

sed -e "s/^pinned_release_key=\"\"\$/pinned_release_key=\"$release_key\"/" \
    -e "s|^pinned_installer_key=\"\"\$|pinned_installer_key=\"$installer_key\"|" "$source_script" >"$output.partial"
chmod 0755 "$output.partial"
mv "$output.partial" "$output"

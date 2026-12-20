#!/usr/bin/env bash
# Writes the release key and the installer signing key into a copy of
# install.sh or install.ps1 (specs/0079 PUB-7, specs/0147 TWI-9):
#
#   release/public/stamp-install.sh <install.sh|install.ps1> "<release key line>" "<installer key>" <output>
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
case "$source_script" in
    *.ps1)
        release_line='$PinnedReleaseKey = ""' installer_line='$PinnedInstallerKey = ""'
        stamped_release="\$PinnedReleaseKey = \"$release_key\"" stamped_installer="\$PinnedInstallerKey = \"$installer_key\"" ;;
    *)
        release_line='pinned_release_key=""' installer_line='pinned_installer_key=""'
        stamped_release="pinned_release_key=\"$release_key\"" stamped_installer="pinned_installer_key=\"$installer_key\"" ;;
esac
# A line ending in a carriage return is not the empty line, so a checkout
# that changed the script's line endings is refused here, not stamped wrongly.
[ "$(grep -cxF "$installer_line" "$source_script")" = 1 ] ||
    { echo "stamp-install.sh: $source_script has no single empty installer key line ($installer_line)" >&2; exit 1; }
[ "$(grep -cxF "$release_line" "$source_script")" = 1 ] ||
    { echo "stamp-install.sh: $source_script has no single empty release key line ($release_line)" >&2; exit 1; }
[ -e "$output" ] && { echo "stamp-install.sh: $output already exists" >&2; exit 1; }

while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
        "$release_line") printf '%s\n' "$stamped_release" ;;
        "$installer_line") printf '%s\n' "$stamped_installer" ;;
        *) printf '%s\n' "$line" ;;
    esac
done <"$source_script" >"$output.partial"
chmod 0755 "$output.partial"
mv "$output.partial" "$output"

#!/usr/bin/env bash
# Checks that the npm package names the repository the release workflow runs
# in (specs/0181 OPR-10), which npm asks of a package with provenance:
#
#   release/public/check-npm-repository.sh <repository page>
set -euo pipefail

[ $# -eq 1 ] || { sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
package="$(cd "$(dirname "$0")/../.." && pwd)/sdk/node/package.json"
expected="git+$1.git"
named="$(jq -r '.repository.url // "no repository"' "$package")"
[ "$named" = "$expected" ] || {
    echo "check-npm-repository.sh: sdk/node/package.json names $named, and this release is published from $expected" >&2
    exit 1
}

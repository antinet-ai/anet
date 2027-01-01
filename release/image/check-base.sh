#!/usr/bin/env bash
# Fails when the base image the Dockerfile names by digest is no longer the
# one its tag names, so that the base is renewed before a release is tagged
# (specs/0204 IMG-19):
#
#   release/image/check-base.sh [--named]
#
# It prints the base as the Dockerfile names it. --named only prints it and
# asks no registry, for a bill of materials of an image already built.
set -euo pipefail
shopt -s inherit_errexit

here="$(cd "$(dirname "$0")" && pwd)"
base="$(sed -n 's/^FROM \([^ ]*@sha256:[0-9a-f]\{64\}\) AS system$/\1/p' "$here/Dockerfile")"
[ -n "$base" ] || { echo "check-base.sh: the Dockerfile names no base image by digest" >&2; exit 1; }
if [ "${1:-}" = --named ]; then
    echo "$base"
    exit 0
fi
[ $# -eq 0 ] || { echo "check-base.sh: unknown argument $1" >&2; exit 2; }
tag="${base%@*}" pinned="${base#*@}"
current="$(docker buildx imagetools inspect "$tag" --format '{{.Manifest.Digest}}')"
if [ "$current" != "$pinned" ]; then
    echo "check-base.sh: $tag is now $current; the Dockerfile still names $pinned. Put the new digest into release/image/Dockerfile and run the round again" >&2
    exit 1
fi
echo "$base"

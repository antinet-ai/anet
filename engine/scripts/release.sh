#!/usr/bin/env bash
# Builds and signs one engine release for this machine's platform
# (specs/0054 REL-11, specs/0060 RLC-2): the executables, the SBOM, and the
# C library with its headers. Run on the controlled build machine from a clean
# checkout:
#
#   engine/scripts/release.sh --version <release number> --key <key directory> \
#       --repository <url> --out <new release folder>
#
# <key directory> is what `anet-sign keygen` made: signing-key.json signs
# the SBOM and the release, and public-key.json is compiled into anet as
# the anchor every later update is checked against.
set -euo pipefail

usage() {
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

version="" key_directory="" repository="" out=""
while [ $# -gt 0 ]; do
    case "$1" in
        --version) version="${2:?--version needs a value}"; shift 2 ;;
        --key) key_directory="${2:?--key needs a value}"; shift 2 ;;
        --repository) repository="${2:?--repository needs a value}"; shift 2 ;;
        --out) out="${2:?--out needs a value}"; shift 2 ;;
        *) echo "release.sh: unknown argument $1" >&2; usage ;;
    esac
done
[ -n "$version" ] && [ -n "$key_directory" ] && [ -n "$repository" ] && [ -n "$out" ] || usage
case "$version" in
    '' | *[!0-9]* | 0) echo "release.sh: --version must be a positive whole number, not $version" >&2; exit 2 ;;
esac

signing_key="$key_directory/signing-key.json"
public_key="$key_directory/public-key.json"
for file in "$signing_key" "$public_key"; do
    [ -f "$file" ] || { echo "release.sh: $file does not exist" >&2; exit 1; }
done
[ -e "$out" ] && { echo "release.sh: $out already exists; a release goes into a new folder" >&2; exit 1; }

repository_root="$(cd "$(dirname "$0")/../.." && pwd)"
engine="$repository_root/engine"
typed="$repository_root/typed"

# A release is built from a commit, never from changes on this machine.
if [ -n "$(git -C "$repository_root" status --porcelain --untracked-files=no)" ]; then
    echo "release.sh: the working tree has uncommitted changes; commit or remove them first" >&2
    exit 1
fi
commit="$(git -C "$repository_root" rev-parse HEAD)"

host="$(rustc -vV | sed -n 's/^host: //p')"
case "$host" in
    x86_64-unknown-linux-gnu) platform=linux-x86_64; suffix=""; libraries="libanet_client.so" ;;
    aarch64-unknown-linux-gnu) platform=linux-aarch64; suffix=""; libraries="libanet_client.so" ;;
    aarch64-apple-darwin) platform=macos-aarch64; suffix=""; libraries="libanet_client.dylib" ;;
    x86_64-pc-windows-msvc) platform=windows-x86_64; suffix=".exe"; libraries="anet_client.dll anet_client.dll.lib" ;;
    *) echo "release.sh: $host has no engine releases" >&2; exit 1 ;;
esac
role="engine-${platform//_/-}"

public_key_path="$(cd "$(dirname "$public_key")" && pwd)/$(basename "$public_key")"
engine_target="${CARGO_TARGET_DIR:-$engine/target}"
typed_target="${CARGO_TARGET_DIR:-$typed/target}"

echo "release.sh: building release $version for $platform from $commit" >&2
(
    cd "$engine"
    ANET_RELEASE_KEYS="$public_key_path" cargo build --release --locked \
        -p anet-cli -p anet-serve -p anet-access -p anet-audit -p anet-sbom -p anet-sign -p anet-client-c
)
(
    cd "$typed"
    cargo build --release --locked -p anet-typed --no-default-features --features runtime-from-bundle
)

mkdir -p "$(dirname "$out")"
staging="$(mktemp -d "$(dirname "$out")/.release-XXXXXX")"
trap 'rm -rf "$staging"' EXIT
for executable in anet anet-worker anet-access anet-audit; do
    cp "$engine_target/release/$executable$suffix" "$staging/"
done
cp "$typed_target/release/anet-typed$suffix" "$staging/"
for library in $libraries; do
    cp "$engine_target/release/$library" "$staging/"
done
cp "$repository_root/sdk/cpp/include/anet_client.h" "$repository_root/sdk/cpp/include/anet_client.hpp" "$staging/"

"$engine_target/release/anet-sbom$suffix" write \
    --engine "$engine" \
    --target "$host" \
    --release-version "$version" \
    --source-commit "$commit" \
    --repository "$repository" \
    --timestamp "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --key "$signing_key" \
    --anchors "$public_key" \
    --out "$staging/sbom.cdx.json"

"$engine_target/release/anet-sign$suffix" bundle "$staging" \
    --key "$signing_key" \
    --role "$role" \
    --kind base \
    --version "$version" \
    --entry "anet$suffix"

mv "$staging" "$out"
trap - EXIT
echo "release.sh: release $version for $platform is in $out" >&2

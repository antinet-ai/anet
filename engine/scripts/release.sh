#!/usr/bin/env bash
# Builds and signs one engine release for this machine's platform
# (specs/0054 REL-11, specs/0060 RLC-2, specs/0181 OPR-4): the executables, the
# SBOM, the licences, and the C library with its headers. Run on the controlled
# build machine from a clean checkout:
#
#   engine/scripts/release.sh --version <release number> --key <key directory> \
#       --repository <url> --out <new release folder>
#       [--cuda <cuda|cuda-jetpack6>]
#
# --cuda builds the variant with the runtime's CUDA backend (specs/0106 CRL-4): Linux only, with the
# CUDA compiler of engine/scripts/cuda-settings.sh on PATH, signed with the variant's role.
#
# <key directory> is what `anet-sign keygen` made: signing-key.json signs
# the SBOM and the release, and public-key.json is compiled into anet as
# the anchor every later update is checked against.
set -euo pipefail

usage() {
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

version="" key_directory="" repository="" out="" cuda=""
while [ $# -gt 0 ]; do
    case "$1" in
        --version) version="${2:?--version needs a value}"; shift 2 ;;
        --key) key_directory="${2:?--key needs a value}"; shift 2 ;;
        --repository) repository="${2:?--repository needs a value}"; shift 2 ;;
        --out) out="${2:?--out needs a value}"; shift 2 ;;
        --cuda) cuda="${2:?--cuda needs a value}"; shift 2 ;;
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
release_name="anet-$version-$platform"
typed_features="runtime-from-bundle"
cuda_features=() cuda_sbom=() cuda_licences=()
if [ -n "$cuda" ]; then
    case "$platform" in
        linux-x86_64 | linux-aarch64) ;;
        *) echo "release.sh: CUDA releases are built for Linux only, not $platform" >&2; exit 1 ;;
    esac
    # shellcheck source=engine/scripts/cuda-settings.sh
    . "$repository_root/engine/scripts/cuda-settings.sh"
    cuda_settings "$cuda" "$platform" || exit 1
    command -v nvcc >/dev/null || {
        echo "release.sh: the $cuda variant needs CUDA compiler $ANET_CUDA_COMPILER_VERSION on PATH, and there is no nvcc" >&2
        exit 1
    }
    compiler_release="$(nvcc --version | sed -n 's/.*, V\([0-9.]*\)$/\1/p')"
    [ "$compiler_release" = "$ANET_CUDA_COMPILER_VERSION" ] || {
        echo "release.sh: the $cuda variant is built with CUDA compiler $ANET_CUDA_COMPILER_VERSION, and nvcc on PATH reports ${compiler_release:-none}" >&2
        exit 1
    }
    export CUDAARCHS="$ANET_CUDA_ARCHITECTURES"
    # The binding gives CMake -fPIC for C and C++ only (specs/0085 status log).
    export CUDAFLAGS="-Xcompiler=-fPIC"
    cuda_features=(--features "$ANET_CUDA_FEATURES")
    cuda_licences=(--engine-features "$ANET_CUDA_FEATURES")
    case "$cuda" in
        cuda) driver_minimum="13.0" ;;
        cuda-jetpack6) driver_minimum="12.6" ;;
    esac
    cuda_sbom=(--cuda-toolkit "$ANET_CUDA_COMPILER_VERSION" --cuda-driver-minimum "$driver_minimum")
    role="$role-$cuda"
    release_name="$release_name-$cuda"
fi

public_key_path="$(cd "$(dirname "$public_key")" && pwd)/$(basename "$public_key")"
engine_target="${CARGO_TARGET_DIR:-$engine/target}"
typed_target="${CARGO_TARGET_DIR:-$typed/target}"

echo "release.sh: building release $version for $platform from $commit" >&2
(
    cd "$engine"
    # anet-sbom reads the whole locked graph with `cargo metadata --offline`,
    # which needs every locked crate present, also those only other platforms
    # build; a fresh build machine has only what it compiled.
    cargo fetch --locked
    ANET_RELEASE_KEYS="$public_key_path" cargo build --release --locked \
        -p anet-cli -p anet-serve -p anet-access -p anet-audit -p anet-sbom -p anet-sign -p anet-client-c \
        ${cuda_features[@]+"${cuda_features[@]}"}
    # The privileged host helper of specs/0039 runs on Linux only.
    case "$platform" in
        linux-*) cargo build --release --locked -p anet-host-helper ;;
    esac
)
(
    cd "$typed"
    cargo fetch --locked
    cargo build --release --locked -p anet-typed --no-default-features --features "$typed_features"
)

mkdir -p "$(dirname "$out")"
staging="$(mktemp -d "$(dirname "$out")/.release-XXXXXX")"
trap 'rm -rf "$staging"' EXIT
for executable in anet anet-worker anet-access anet-audit; do
    cp "$engine_target/release/$executable$suffix" "$staging/"
done
if [ -n "$cuda" ]; then
    # The CUDA runtime and cuBLAS are linked statically; the driver is the only CUDA library a
    # site provides (specs/0085 CUD-4).
    for executable in anet anet-worker; do
        needed="$(readelf -d "$staging/$executable" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')"
        extra="$(printf '%s\n' "$needed" | grep -E '^lib(cu|nv)' | grep -vx 'libcuda.so.1' || true)"
        [ -z "$extra" ] || { echo "release.sh: $executable needs CUDA libraries besides the driver: $(echo $extra)" >&2; exit 1; }
        printf '%s\n' "$needed" | grep -qx 'libcuda.so.1' ||
            { echo "release.sh: $executable does not link the CUDA driver; the CUDA backend is missing" >&2; exit 1; }
    done
fi
cp "$typed_target/release/anet-typed$suffix" "$staging/"
case "$platform" in
    linux-*) cp "$engine_target/release/anet-host-helper" "$staging/" ;;
esac
for library in $libraries; do
    cp "$engine_target/release/$library" "$staging/"
done
cp "$repository_root/sdk/cpp/include/anet_client.h" "$repository_root/sdk/cpp/include/anet_client.hpp" "$staging/"

"$engine_target/release/anet-sbom$suffix" licences \
    --licence "$repository_root/LICENSE" \
    --engine "$engine" \
    ${cuda_licences[@]+"${cuda_licences[@]}"} \
    --typed "$typed" \
    --typed-features "$typed_features" \
    --target "$host" \
    --rust-notices "$(rustc --print sysroot)/share/doc/rust/COPYRIGHT-library.html" \
    --out "$staging/LICENSES.txt"

"$engine_target/release/anet-sbom$suffix" write \
    --engine "$engine" \
    --target "$host" \
    --release-version "$version" \
    --source-commit "$commit" \
    --repository "$repository" \
    --timestamp "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --key "$signing_key" \
    --anchors "$public_key" \
    ${cuda_sbom[@]+"${cuda_sbom[@]}"} \
    --out "$staging/sbom.cdx.json"

"$engine_target/release/anet-sign$suffix" bundle "$staging" \
    --key "$signing_key" \
    --role "$role" \
    --kind base \
    --version "$version" \
    --entry "anet$suffix"

mv "$staging" "$out"
trap - EXIT
"$repository_root/engine/scripts/release-archive.sh" "$out" "$release_name" "$(dirname "$out")"
if [ -n "$cuda" ]; then
    # The CPU release of the same number carries anet-sign beside it.
    echo "release.sh: release $version ($cuda) for $platform is in $out" >&2
    exit 0
fi
# anet-sign goes beside the release, not in it: an installed engine checks
# that a release folder holds exactly its listed files, so a new file there
# would make every older engine refuse the update (specs/0086 PSM-8).
tool_name="anet-sign-$version-$platform"
tool_folder="$(mktemp -d "$(dirname "$out")/.tool-XXXXXX")"
trap 'rm -rf "$tool_folder"' EXIT
cp "$engine_target/release/anet-sign$suffix" "$out/LICENSES.txt" "$tool_folder/"
"$repository_root/engine/scripts/release-archive.sh" "$tool_folder" "$tool_name" "$(dirname "$out")" tool
rm -rf "$tool_folder"
trap - EXIT
echo "release.sh: release $version for $platform is in $out" >&2

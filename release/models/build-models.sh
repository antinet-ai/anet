#!/usr/bin/env bash
# Builds and signs the decision models published on each release page
# (specs/0086 PSM-9 to PSM-11), from inputs whose SHA-256 values are pinned
# below:
#
#   release/models/build-models.sh --anet-sign <anet-sign executable> \
#       --key <models signing-key.json> --version <release number> \
#       --out <output folder> [--work <scratch folder>]
#
# writes, for each bundle, <output folder>/anet-models-<n>-<name>.tar.gz and
# its .sha256: the OpenVINO runtime for each release platform, the
# sensor-pattern scorer and the object detector. Needs curl, tar and uv.
set -euo pipefail

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

anet_sign="" key="" version="" out="" work=""
while [ $# -gt 0 ]; do
    case "$1" in
        --anet-sign) anet_sign="${2:?--anet-sign needs a value}"; shift 2 ;;
        --key) key="${2:?--key needs a value}"; shift 2 ;;
        --version) version="${2:?--version needs a value}"; shift 2 ;;
        --out) out="${2:?--out needs a value}"; shift 2 ;;
        --work) work="${2:?--work needs a value}"; shift 2 ;;
        *) usage ;;
    esac
done
[ -n "$anet_sign" ] && [ -n "$key" ] && [ -n "$version" ] && [ -n "$out" ] || usage
case "$version" in
    '' | *[!0-9]* | 0*) echo "build-models.sh: --version must be a positive whole number, not $version" >&2; exit 1 ;;
esac
[ -x "$anet_sign" ] || { echo "build-models.sh: $anet_sign is not an executable" >&2; exit 1; }
[ -f "$key" ] || { echo "build-models.sh: $key is not a file" >&2; exit 1; }
[ -e "$out" ] && { echo "build-models.sh: $out already exists; the models go into a new folder" >&2; exit 1; }
for tool in curl tar uv; do
    command -v "$tool" >/dev/null || { echo "build-models.sh: $tool is not installed" >&2; exit 1; }
done

repository_root="$(cd "$(dirname "$0")/../.." && pwd)"
if [ -z "$work" ]; then
    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT
else
    [ -e "$work" ] && { echo "build-models.sh: $work already exists" >&2; exit 1; }
    mkdir -p "$work"
fi
mkdir -p "$out"

openvino_base="https://storage.openvinotoolkit.org/repositories/openvino/packages/2026.4.1"
# platform, archive path under the base, SHA-256 (Intel's .sha256 files,
# read 2026-11-22), devices the archive carries plugins for.
runtimes=(
    "linux-x86_64 linux/openvino_toolkit_ubuntu22_2026.4.1.22982.07f9c262b05_x86_64.tgz e2541afe65a81d5aabe981f9a86ad2c7efe557922b71e5649b6aafffec7c982b cpu,gpu,npu"
    "linux-aarch64 linux/openvino_toolkit_ubuntu22_2026.4.1.22982.07f9c262b05_arm64.tgz 09712347aa8c14f1c7f9cbf05150ccc0057c67b6c80762b330b4be23cadc8cf1 cpu"
    "macos-aarch64 macos/openvino_toolkit_macos_12_6_2026.4.1.22982.07f9c262b05_arm64.tgz e5929a0c11916603953353133d27ef8a18cb4897474bcddbe084a39ee5b7a537 cpu"
)
tspulse_base="https://huggingface.co/ibm-granite/granite-timeseries-tspulse-r1/resolve/2e64fcdc2a06d3565dfadaf0065c0ab5055f80f2"
tspulse_files=(
    "config.json e33230f47c91dfe4e848ee743924a62a26f710fe7f194566d92835f27c1c6d8b"
    "model.safetensors 57fa03b67d1473a7253ac37801b24c391d1fa931395db986743e2f59e556b9ac"
)
detector_weights_url="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
detector_weights_sha256="0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"

sha256_of() {
    if command -v sha256sum >/dev/null; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

# Downloads <url> to <file> and stops unless its SHA-256 is <pinned>.
fetch() {
    local url="$1" pinned="$2" file="$3"
    curl -fsSL --retry 3 -o "$file.partial" "$url"
    local actual
    actual="$(sha256_of "$file.partial")"
    if [ "$actual" != "$pinned" ]; then
        echo "build-models.sh: $url has SHA-256 $actual; the pinned value is $pinned" >&2
        exit 1
    fi
    mv "$file.partial" "$file"
}

# Packs a signed bundle folder as anet-models-<version>-<name>.
pack() {
    local folder="$1" name="$2"
    "$repository_root/engine/scripts/release-archive.sh" "$folder" "anet-models-$version-$name" "$out"
}

for entry in "${runtimes[@]}"; do
    read -r platform path pinned devices <<<"$entry"
    archive="$work/openvino-$platform.tgz"
    fetch "$openvino_base/$path" "$pinned" "$archive"
    mkdir "$work/openvino-$platform"
    tar -C "$work/openvino-$platform" --strip-components 1 -xzf "$archive"
    "$anet_sign" runtime "$work/openvino-$platform" --platform "$platform" --devices "$devices" \
        --out "$work/bundle-runtime-$platform" --key "$key" --version "$version"
    pack "$work/bundle-runtime-$platform" "inference-runtime-$platform"
    rm -rf "$archive" "$work/openvino-$platform"
done

mkdir "$work/tspulse"
for entry in "${tspulse_files[@]}"; do
    read -r name pinned <<<"$entry"
    fetch "$tspulse_base/$name" "$pinned" "$work/tspulse/$name"
done
(cd "$repository_root/tools/anet-sensor-export" &&
    uv run --locked python export_sensor_model.py "$work/tspulse" "$work/sensor-export")
mkdir "$work/bundle-sensor-pattern"
cp "$work/sensor-export/model.xml" "$work/sensor-export/model.bin" "$work/sensor-export/provenance.json" \
    "$work/bundle-sensor-pattern/"
"$anet_sign" bundle "$work/bundle-sensor-pattern" --key "$key" --role sensor-pattern \
    --kind base --version "$version" --entry model.xml
pack "$work/bundle-sensor-pattern" sensor-pattern

fetch "$detector_weights_url" "$detector_weights_sha256" "$work/yolo11n.pt"
(cd "$repository_root/tools/anet-detector-export" &&
    uv run --locked python export_detector.py "$work/yolo11n.pt" "$work/bundle-object-detection")
"$anet_sign" bundle "$work/bundle-object-detection" --key "$key" --role object-detection \
    --kind base --version "$version" --entry model.onnx
pack "$work/bundle-object-detection" object-detection

echo "build-models.sh: the models of release $version are in $out" >&2

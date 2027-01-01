#!/usr/bin/env bash
# Builds the image of one anet release for this machine's platform from the
# files of the release's page, and checks it (specs/0204 IMG-2, IMG-3):
#
#   release/image/build.sh --release <n> --page <folder> --public-key <public-key.json> \
#       --revision <commit> --tag <local name>
#
# <folder> holds anet-<n>-<platform>.tar.gz, its .sha256 and .sig, and the
# install.sh of the same page. The image is loaded into Docker as <local name>.
#
# After release/image/test-image.sh has passed on <local name>, the same
# command with two more options pushes that image by digest, with the build's
# provenance, and writes the digest of what it pushed (IMG-14):
#
#       --push <registry>/<repository> --pushed <new folder>
#
# <new folder> then holds what release/image/tags.sh and sbom.py need: `digest`
# (what was pushed), `image-digest` and `platform` (the image inside it),
# `labels.json`, `packages.tsv` and `engine.cdx.json`. Nothing is tagged here.
set -euo pipefail
shopt -s inherit_errexit

usage() {
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}
fail() {
    echo "build.sh: $*" >&2
    exit 1
}

# Named by digest, so that a release takes nothing from a tag someone else
# can move; the builder carries the digest in its name, so a new pin is a new
# builder on a machine that still has the old one.
builder_image="moby/buildkit:v0.35.2@sha256:806a47f64ca083ba5729962932a9a5221cce2caf09948e20e671161835091f0c"
builder_name="anet-image-${builder_image: -12}"

release="" page="" public_key="" revision="" tag="" push="" pushed_folder=""
while [ $# -gt 0 ]; do
    case "$1" in
        --release) release="${2:?--release needs a value}"; shift 2 ;;
        --page) page="${2:?--page needs a value}"; shift 2 ;;
        --public-key) public_key="${2:?--public-key needs a value}"; shift 2 ;;
        --revision) revision="${2:?--revision needs a value}"; shift 2 ;;
        --tag) tag="${2:?--tag needs a value}"; shift 2 ;;
        --push) push="${2:?--push needs a value}"; shift 2 ;;
        --pushed) pushed_folder="${2:?--pushed needs a value}"; shift 2 ;;
        *) echo "build.sh: unknown argument $1" >&2; usage ;;
    esac
done
[ -n "$release" ] && [ -n "$page" ] && [ -n "$public_key" ] && [ -n "$revision" ] && [ -n "$tag" ] || usage
case "$release" in '' | *[!0-9]* | 0*) fail "--release must be a positive whole number, not $release" ;; esac
if [ -n "$push" ] || [ -n "$pushed_folder" ]; then
    [ -n "$push" ] && [ -n "$pushed_folder" ] || fail "--push and --pushed go together"
    [ ! -e "$pushed_folder" ] || fail "$pushed_folder already exists"
fi

case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) platform=linux-x86_64 docker_platform=linux/amd64 ;;
    Linux-aarch64) platform=linux-aarch64 docker_platform=linux/arm64 ;;
    *) fail "an image is built on the Linux machine it is for, not on $(uname -s) $(uname -m)" ;;
esac
here="$(cd "$(dirname "$0")" && pwd)"
archive="$page/anet-$release-$platform.tar.gz"
for file in "$archive" "$archive.sha256" "$archive.sig" "$page/install.sh" "$public_key"; do
    [ -f "$file" ] || fail "$file is missing"
done

if ! docker buildx inspect "$builder_name" >/dev/null 2>&1; then
    docker buildx create --name "$builder_name" --driver docker-container --driver-opt "image=$builder_image" >/dev/null
fi
build=(docker buildx build --builder "$builder_name" --platform "$docker_platform"
    --build-context "page=$page"
    --build-arg "RELEASE=$release" --build-arg "PLATFORM=$platform" --build-arg "REVISION=$revision"
    --file "$here/Dockerfile" "$here")

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# An image's configuration holds its layers, its settings and its labels, so
# two images with one configuration digest are the same image.
configuration_of_loaded() {
    docker save "$1" | tar -xO manifest.json | python3 -I -c '
import json, re, sys
configuration = json.load(sys.stdin)[0]["Config"]
digest = re.search(r"[0-9a-f]{64}", configuration)
if digest is None:
    sys.exit(f"the saved image names its configuration as {configuration}, with no digest")
print("sha256:" + digest.group(0))'
}

if [ -z "$push" ]; then
    # Without provenance: Docker's classic image store, which GitHub's
    # machines have, cannot load an image that carries a statement.
    "${build[@]}" --provenance=false --load --tag "$tag"

    expected_key="$(python3 -I - "$public_key" <<'KEY_LINE'
import base64, hashlib, json, sys
with open(sys.argv[1]) as file:
    key = json.load(file)
print("release key ed25519:%s ml-dsa-65:%s" % tuple(
    hashlib.sha256(base64.b64decode(key[name], validate=True)).hexdigest() for name in ("ed25519", "ml_dsa_65")))
KEY_LINE
)"
    printed="$(docker run --rm "$tag" version)"
    grep -qx "release $release (.*)" <<<"$printed" || fail "the image is not release $release: $printed"
    grep -qxF "$expected_key" <<<"$printed" || fail "the image's release does not carry the key of $public_key: $printed"

    tar -C "$work" -xzf "$archive"
    # One order on both sides: this machine's language would sort otherwise.
    (cd "$work/anet-$release-$platform" && sha256sum -- * | LC_ALL=C sort -k 2) >"$work/archive-files"
    docker run --rm --entrypoint /bin/sh "$tag" -c 'cd /opt/anet && sha256sum -- * | LC_ALL=C sort -k 2' >"$work/image-files"
    cmp -s "$work/archive-files" "$work/image-files" ||
        fail "the files under /opt/anet are not the archive's: $(diff "$work/archive-files" "$work/image-files" | sed -n 1,5p)"
    echo "build.sh: $tag holds release $release for $docker_platform, file for file, with the key of $public_key" >&2
    exit 0
fi

docker image inspect "$tag" >/dev/null 2>&1 || fail "$tag is not loaded; build and test it first, without --push"
tested="$(configuration_of_loaded "$tag")"
"${build[@]}" --provenance=mode=max \
    --output "type=image,name=$push,push-by-digest=true,name-canonical=true,push=true" \
    --metadata-file "$work/metadata.json"
pushed_digest="$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' "$work/metadata.json")"

# What was pushed is the image with its statement beside it.
image_digest="$(docker buildx imagetools inspect --raw "$push@$pushed_digest" | python3 -I "$here/manifest.py" images)"
[[ "$image_digest" =~ ^sha256:[0-9a-f]{64}$ ]] || fail "$push@$pushed_digest does not hold exactly one image: $image_digest"
pushed="$(docker buildx imagetools inspect --raw "$push@$image_digest" | python3 -I "$here/manifest.py" configuration)"
[ "$pushed" = "$tested" ] ||
    fail "the pushed image ($push@$image_digest, configuration $pushed) is not the tested one ($tested); tag nothing"

mkdir "$work/pushed"
printf '%s\n' "$pushed_digest" >"$work/pushed/digest"
printf '%s\n' "$image_digest" >"$work/pushed/image-digest"
printf '%s\n' "$docker_platform" >"$work/pushed/platform"
docker image inspect "$tag" --format '{{json .Config.Labels}}' >"$work/pushed/labels.json"
docker run --rm --entrypoint dpkg-query "$tag" -W -f '${Package}\t${Version}\t${Architecture}\n' >"$work/pushed/packages.tsv"
docker run --rm --entrypoint cat "$tag" /opt/anet/sbom.cdx.json >"$work/pushed/engine.cdx.json"
mv "$work/pushed" "$pushed_folder"
echo "build.sh: pushed the tested image as $push@$image_digest; its facts are in $pushed_folder" >&2

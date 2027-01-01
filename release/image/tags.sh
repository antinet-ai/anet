#!/usr/bin/env bash
# Puts the tags of a release on the images release/image/build.sh pushed
# (specs/0204 IMG-1, IMG-15), in two steps with the signing between them:
#
#   release/image/tags.sh --repository <registry>/<repository> --release <n> --step version \
#       --labels <labels.json> <digest file>...
#   release/image/tags.sh --repository <registry>/<repository> --release <n> --step latest
#
# `version` makes one index of the pushed images under the tag <n>, with the
# description, source, licence and version of <labels.json> (the image's own
# labels) as its annotations, and prints the index's digest. A tag <n> that
# already names exactly these images is left as it is, so a run that stopped
# after this step can be made again; one that names others is an error.
# `latest` moves `latest` to the index of <n>, unless `latest` names a higher
# release.
set -euo pipefail
shopt -s inherit_errexit

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}
fail() {
    echo "tags.sh: $*" >&2
    exit 1
}

repository="" release="" step="" labels="" digest_files=()
while [ $# -gt 0 ]; do
    case "$1" in
        --repository) repository="${2:?--repository needs a value}"; shift 2 ;;
        --release) release="${2:?--release needs a value}"; shift 2 ;;
        --step) step="${2:?--step needs a value}"; shift 2 ;;
        --labels) labels="${2:?--labels needs a value}"; shift 2 ;;
        --*) echo "tags.sh: unknown argument $1" >&2; usage ;;
        *) digest_files+=("$1"); shift ;;
    esac
done
[ -n "$repository" ] && [ -n "$release" ] && [ -n "$step" ] || usage
case "$release" in '' | *[!0-9]* | 0*) fail "--release must be a positive whole number, not $release" ;; esac
here="$(cd "$(dirname "$0")" && pwd)"
manifest() { python3 -I "$here/manifest.py" "$@"; }

# The raw index or manifest a name leads to; nothing, with success, only when
# the registry says that this name is not found. Any other failure ends the
# script, so a tag is never taken for missing because the registry could not
# be asked.
raw_of() {
    local printed errors
    errors="$(mktemp)"
    if printed="$(docker buildx imagetools inspect --raw "$1" 2>"$errors")"; then
        rm -f "$errors"
        printf '%s' "$printed"
        return 0
    fi
    printed="$(cat "$errors")"
    rm -f "$errors"
    case "$printed" in
        *"$1: not found"*) return 0 ;;
    esac
    fail "cannot read $1: $printed"
}
digest_of_tag() {
    local digest
    digest="$(docker buildx imagetools inspect "$1" --format '{{.Manifest.Digest}}')"
    printf '%s\n' "$digest"
}

case "$step" in
    version)
        [ -n "$labels" ] && [ -f "$labels" ] || fail "--step version needs --labels <labels.json>"
        [ "${#digest_files[@]}" -gt 0 ] || fail "--step version needs the digest file of each platform"
        sources=() wanted=""
        for file in "${digest_files[@]}"; do
            [ -f "$file" ] || fail "$file is missing"
            digest="$(cat "$file")"
            [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || fail "$file does not hold a digest: $digest"
            sources+=("$repository@$digest")
            wanted+="$(raw_of "$repository@$digest" | manifest images)"$'\n'
        done
        wanted="$(sort <<<"$wanted" | sed '/^$/d')"

        existing="$(raw_of "$repository:$release")"
        if [ -n "$existing" ]; then
            named="$(manifest images <<<"$existing" | sort)"
            [ "$named" = "$wanted" ] ||
                fail "$repository:$release exists and names other images; a release's tag is never moved"
            echo "tags.sh: $repository:$release already names these images" >&2
        else
            annotations=()
            for name in description source licenses version; do
                value="$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' \
                    "$labels" "org.opencontainers.image.$name")"
                annotations+=(--annotation "index:org.opencontainers.image.$name=$value")
            done
            [ "$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["org.opencontainers.image.version"])' "$labels")" = "$release" ] ||
                fail "$labels is not of release $release"
            docker buildx imagetools create --tag "$repository:$release" "${annotations[@]}" "${sources[@]}" >&2
        fi
        digest_of_tag "$repository:$release"
        ;;
    latest)
        [ "${#digest_files[@]}" -eq 0 ] && [ -z "$labels" ] || fail "--step latest takes no files"
        index="$(digest_of_tag "$repository:$release")"
        current="$(raw_of "$repository:latest")"
        if [ -n "$current" ]; then
            current_release="$(manifest annotation org.opencontainers.image.version <<<"$current")"
            case "$current_release" in '' | *[!0-9]*) fail "$repository:latest does not say which release it is" ;; esac
            if [ "$current_release" -gt "$release" ]; then
                echo "tags.sh: latest names release $current_release and stays there" >&2
                exit 0
            fi
        fi
        docker buildx imagetools create --tag "$repository:latest" "$repository@$index" >&2
        [ "$(digest_of_tag "$repository:latest")" = "$index" ] ||
            fail "$repository:latest does not name the signed index $index of release $release"
        echo "tags.sh: $repository:latest is release $release" >&2
        ;;
    *) fail "--step is version or latest, not $step" ;;
esac

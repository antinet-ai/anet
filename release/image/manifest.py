#!/usr/bin/env python3
"""Reads one fact from an image manifest or image index given on standard input,
as `docker buildx imagetools inspect --raw` prints it (specs/0204):

    manifest.py images          the digest of each platform's image, one a line
    manifest.py configuration   the digest of an image's configuration
    manifest.py annotation <n>  the index's annotation <n>, or an empty line
"""
import hashlib
import json
import sys

INDEX_TYPES = ("application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json")


def images(raw: bytes, manifest: dict) -> list[str]:
    if manifest.get("mediaType") not in INDEX_TYPES:
        if "config" not in manifest:
            raise ValueError("the input is neither an image index nor an image manifest")
        return ["sha256:" + hashlib.sha256(raw).hexdigest()]
    # A build's statements are entries of platform unknown/unknown beside the
    # image they are about.
    digests = [
        entry["digest"]
        for entry in manifest["manifests"]
        if entry.get("platform", {}).get("os", "unknown") != "unknown"
    ]
    if not digests:
        raise ValueError("the index holds no image of a platform")
    return digests


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    raw = sys.stdin.buffer.read()
    manifest = json.loads(raw)
    match sys.argv[1:]:
        case ["images"]:
            print("\n".join(images(raw, manifest)))
        case ["configuration"]:
            print(manifest["config"]["digest"])
        case ["annotation", name]:
            print(manifest.get("annotations", {}).get(name, ""))
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main()

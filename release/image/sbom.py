#!/usr/bin/env python3
"""Writes the CycloneDX bill of materials of an anet image (specs/0204 IMG-16):

    sbom.py --image <name> --release <n> --base <name@digest> --out <new file> \\
        <platform>=<image digest>=<packages file>=<engine sbom> ...

One group for each platform of the image. <packages file> is what
`dpkg-query -W -f '${Package}\\t${Version}\\t${Architecture}\\n'` prints in the
built image, and <engine sbom> is the sbom.cdx.json of the release inside it.
Nothing is scanned or guessed: a missing or unreadable input is an error, and
then no file is written.
"""
import argparse
import json
import os
import re
import uuid
from pathlib import Path
from urllib.parse import quote

SPEC_VERSION = "1.7"
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
NAMESPACE = uuid.UUID("6c1f2d0e-7a44-5b8e-9d0a-0204c0a1e5b0")


def purl_part(text: str) -> str:
    return quote(text, safe="").replace("%3A", ":")


def packages_of(path: Path, platform: str, distribution: str, distribution_release: str) -> list[dict]:
    components = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        fields = line.split("\t")
        if len(fields) != 3 or not all(fields):
            raise ValueError(f"{path}, line {number}: expected a package, its version and its architecture, got {line!r}")
        name, version, architecture = fields
        components.append(
            {
                "type": "library",
                "bom-ref": f"{platform}/deb/{name}@{version}",
                "name": name,
                "version": version,
                "purl": f"pkg:deb/{distribution}/{purl_part(name)}@{purl_part(version)}"
                f"?arch={architecture}&distro={distribution}-{distribution_release}",
            }
        )
    if not components:
        raise ValueError(f"{path} lists no package")
    return components


def with_platform(component: dict, platform: str) -> dict:
    """A component whose reference, and those of the components inside it, are
    of one platform, so that two platforms' lists do not repeat a reference."""
    renamed = {**component, "bom-ref": f"{platform}/{component['bom-ref']}"}
    if "components" in component:
        renamed["components"] = [with_platform(nested, platform) for nested in component["components"]]
    return renamed


def engine_of(path: Path, platform: str, release: str) -> tuple[dict, str]:
    """The release as one component that holds the components of its own SBOM,
    and that SBOM's time, which becomes this document's."""
    sbom = json.loads(path.read_text())
    if sbom.get("bomFormat") != "CycloneDX":
        raise ValueError(f"{path} is not a CycloneDX document")
    engine = sbom["metadata"]["component"]
    if str(engine["version"]) != release:
        raise ValueError(f"{path} is the SBOM of release {engine['version']}, not of release {release}")
    if not sbom.get("components"):
        raise ValueError(f"{path} lists no component")
    return with_platform({**engine, "components": sbom["components"]}, platform), sbom["metadata"]["timestamp"]


def platform_component(image: str, base: str, group: str, release: str) -> tuple[dict, str]:
    parts = group.split("=")
    if len(parts) != 4:
        raise ValueError(f"{group!r} is not <platform>=<image digest>=<packages file>=<engine sbom>")
    platform, digest, packages_file, engine_file = parts
    if not DIGEST.fullmatch(digest):
        raise ValueError(f"{digest!r} is not the digest of the {platform} image")
    base_name, _, base_digest = base.partition("@")
    distribution, _, distribution_release = base_name.partition(":")
    if not DIGEST.fullmatch(base_digest) or not distribution_release:
        raise ValueError(f"--base must name the base image as <distribution>:<release>@<digest>, not {base!r}")
    engine, timestamp = engine_of(Path(engine_file), platform, release)
    component = {
        "type": "container",
        "bom-ref": f"{platform}/image",
        "name": image,
        "version": digest,
        "properties": [{"name": "anet:platform", "value": platform}],
        "components": [
            {
                "type": "container",
                "bom-ref": f"{platform}/base",
                "name": base_name,
                "version": base_digest,
            },
            engine,
            *packages_of(Path(packages_file), platform, distribution, distribution_release),
        ],
    }
    return component, timestamp


def document(image: str, release: str, base: str, groups: list[str]) -> dict:
    components, timestamps = [], []
    for group in groups:
        component, timestamp = platform_component(image, base, group, release)
        components.append(component)
        timestamps.append(timestamp)
    identity = "\n".join([image, release, base, *(component["version"] for component in components)])
    return {
        "bomFormat": "CycloneDX",
        "specVersion": SPEC_VERSION,
        "serialNumber": f"urn:uuid:{uuid.uuid5(NAMESPACE, identity)}",
        "version": 1,
        "metadata": {
            "timestamp": max(timestamps),
            "component": {"type": "container", "bom-ref": "image", "name": image, "version": release},
        },
        "components": components,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("platforms", nargs="+", metavar="<platform>=<image digest>=<packages file>=<engine sbom>")
    arguments = parser.parse_args()
    if arguments.out.exists():
        raise FileExistsError(f"{arguments.out} already exists")
    text = json.dumps(document(arguments.image, arguments.release, arguments.base, arguments.platforms), indent=1)
    partial = arguments.out.with_name(arguments.out.name + ".partial")
    try:
        partial.write_text(text + "\n")
        os.replace(partial, arguments.out)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

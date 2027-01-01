"""Tests of sbom.py (specs/0204 IMG-16):

    python3 -I -m unittest discover -s release/image -p 'test_sbom.py'
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sbom  # noqa: E402

DIGEST = "sha256:" + "ab" * 32
BASE = "ubuntu:24.04@sha256:" + "cd" * 32


class ImageSbom(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.packages = self.folder / "packages.tsv"
        self.packages.write_text("libgomp1\t14.2.0-4ubuntu2~24.04\tamd64\nlibstdc++6\t1:14.2.0-4\tamd64\n")
        self.engine = self.folder / "sbom.cdx.json"
        self.engine.write_text(
            json.dumps(
                {
                    "bomFormat": "CycloneDX",
                    "specVersion": "1.7",
                    "metadata": {
                        "timestamp": "2026-12-31T11:46:34Z",
                        "component": {"type": "application", "bom-ref": "anet@4", "name": "anet", "version": "4"},
                    },
                    "components": [
                        {"type": "library", "bom-ref": "serde@1.0.0", "name": "serde", "version": "1.0.0"},
                        {
                            "type": "library",
                            "bom-ref": "runtime@1",
                            "name": "runtime",
                            "version": "1",
                            "components": [{"type": "library", "bom-ref": "bundled@2", "name": "bundled", "version": "2"}],
                        },
                    ],
                }
            )
        )

    def group(self, platform: str = "linux/amd64") -> str:
        return f"{platform}={DIGEST}={self.packages}={self.engine}"

    def test_every_package_and_every_engine_component_is_listed_for_each_platform(self) -> None:
        document = sbom.document("ghcr.io/antinet-ai/anet", "4", BASE, [self.group(), self.group("linux/arm64")])
        self.assertEqual(document["metadata"]["component"]["version"], "4")
        self.assertEqual(document["metadata"]["timestamp"], "2026-12-31T11:46:34Z")
        self.assertEqual([c["properties"][0]["value"] for c in document["components"]], ["linux/amd64", "linux/arm64"])
        first = document["components"][0]
        self.assertEqual(first["version"], DIGEST)
        names = [component["name"] for component in first["components"]]
        self.assertEqual(names, ["ubuntu:24.04", "anet", "libgomp1", "libstdc++6"])
        engine = first["components"][1]
        self.assertEqual([component["name"] for component in engine["components"]], ["serde", "runtime"])
        self.assertEqual(engine["components"][1]["components"][0]["bom-ref"], "linux/amd64/bundled@2")
        self.assertEqual(
            [component["purl"] for component in first["components"][2:]],
            [
                "pkg:deb/ubuntu/libgomp1@14.2.0-4ubuntu2~24.04?arch=amd64&distro=ubuntu-24.04",
                "pkg:deb/ubuntu/libstdc%2B%2B6@1:14.2.0-4?arch=amd64&distro=ubuntu-24.04",
            ],
        )

    def test_no_reference_is_used_twice(self) -> None:
        document = sbom.document("ghcr.io/antinet-ai/anet", "4", BASE, [self.group(), self.group("linux/arm64")])
        references = []

        def collect(component: dict) -> None:
            references.append(component["bom-ref"])
            for nested in component.get("components", []):
                collect(nested)

        for component in document["components"]:
            collect(component)
        self.assertEqual(len(references), len(set(references)))

    def test_the_same_inputs_give_the_same_document(self) -> None:
        first = sbom.document("ghcr.io/antinet-ai/anet", "4", BASE, [self.group()])
        self.assertEqual(first, sbom.document("ghcr.io/antinet-ai/anet", "4", BASE, [self.group()]))

    def test_the_sbom_of_another_release_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "release 4, not of release 5"):
            sbom.document("ghcr.io/antinet-ai/anet", "5", BASE, [self.group()])

    def test_a_broken_package_line_is_refused_with_its_place(self) -> None:
        self.packages.write_text("libgomp1\t14.2.0\n")
        with self.assertRaisesRegex(ValueError, "line 1"):
            sbom.document("ghcr.io/antinet-ai/anet", "4", BASE, [self.group()])

    def test_an_empty_package_list_and_an_empty_engine_sbom_are_refused(self) -> None:
        self.packages.write_text("")
        with self.assertRaisesRegex(ValueError, "lists no package"):
            sbom.document("ghcr.io/antinet-ai/anet", "4", BASE, [self.group()])
        self.packages.write_text("libgomp1\t14.2.0\tamd64\n")
        engine = json.loads(self.engine.read_text())
        engine["components"] = []
        self.engine.write_text(json.dumps(engine))
        with self.assertRaisesRegex(ValueError, "lists no component"):
            sbom.document("ghcr.io/antinet-ai/anet", "4", BASE, [self.group()])

    def test_a_base_without_a_digest_and_a_missing_file_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "<distribution>:<release>@<digest>"):
            sbom.document("ghcr.io/antinet-ai/anet", "4", "ubuntu:24.04", [self.group()])
        self.engine.unlink()
        with self.assertRaises(FileNotFoundError):
            sbom.document("ghcr.io/antinet-ai/anet", "4", BASE, [self.group()])

    def test_a_failure_leaves_no_file(self) -> None:
        out = self.folder / "image.cdx.json"
        self.engine.unlink()
        sys.argv = ["sbom.py", "--image", "i", "--release", "4", "--base", BASE, "--out", str(out), self.group()]
        with self.assertRaises(FileNotFoundError):
            sbom.main()
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ["packages.tsv"])


if __name__ == "__main__":
    unittest.main()

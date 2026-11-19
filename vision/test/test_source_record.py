"""The vision build's source record (specs/0036, VRL-9)."""

import json
import os
import pathlib
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "source_record.sh"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def record(install, target, checkout, environment=None):
    env = {key: value for key, value in os.environ.items() if not key.startswith("ANET_VISION_SOURCE_")}
    env.update(environment or {})
    return subprocess.run(
        ["bash", "-c", f'source "{SCRIPT}" && write_source_record "$1" "$2" "$3"', "record",
         str(install), target, str(checkout)],
        env=env, capture_output=True, text=True, check=False)


def git(checkout, *arguments):
    subprocess.run(["git", "-C", str(checkout), *arguments], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t.invalid",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t.invalid"})


class SourceRecordTest(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.work.name)
        self.install = self.root / "install"

    def tearDown(self):
        self.work.cleanup()

    def written(self):
        return json.loads((self.install / "share/anet_vision/source.json").read_text())

    def test_a_git_checkout_names_its_commit_and_its_changes(self):
        checkout = self.root / "checkout"
        checkout.mkdir()
        git(checkout, "init", "-q")
        (checkout / "file").write_text("one")
        git(checkout, "add", "file")
        git(checkout, "commit", "-q", "-m", "one")
        head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(record(self.install, "rv1126b", checkout).returncode, 0)
        self.assertEqual(self.written(), {"target": "rv1126b", "commit": head, "clean": True})
        (checkout / "file").write_text("two")
        self.assertEqual(record(self.install, "rv1126b", checkout).returncode, 0)
        self.assertEqual(self.written()["clean"], False)

    def test_a_copy_without_git_needs_the_variables(self):
        copy = self.root / "copy"
        copy.mkdir()
        refused = record(self.install, "x86-64", copy)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("ANET_VISION_SOURCE_COMMIT", refused.stderr)
        named = record(self.install, "x86-64", copy,
                       {"ANET_VISION_SOURCE_COMMIT": COMMIT, "ANET_VISION_SOURCE_CLEAN": "true"})
        self.assertEqual(named.returncode, 0, named.stderr)
        self.assertEqual(self.written(), {"target": "x86-64", "commit": COMMIT, "clean": True})

    def test_malformed_names_are_refused(self):
        copy = self.root / "copy"
        copy.mkdir()
        for environment, target in [
            ({"ANET_VISION_SOURCE_COMMIT": "abc", "ANET_VISION_SOURCE_CLEAN": "true"}, "x86-64"),
            ({"ANET_VISION_SOURCE_COMMIT": COMMIT, "ANET_VISION_SOURCE_CLEAN": "yes"}, "x86-64"),
            ({"ANET_VISION_SOURCE_COMMIT": COMMIT, "ANET_VISION_SOURCE_CLEAN": "true"}, "rk3588"),
        ]:
            self.assertNotEqual(record(self.install, target, copy, environment).returncode, 0)


if __name__ == "__main__":
    unittest.main()

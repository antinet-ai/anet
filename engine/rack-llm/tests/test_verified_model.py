"""Tests of the verified-descriptor model source (specs/0110 RLR-4).

The module is loaded by its path, so these tests need neither the GPU stack nor the runtime's
dependencies: `python3 -I -m unittest discover -s engine/rack-llm/tests`. The tests of the link
view need Linux's /proc and are skipped elsewhere.
"""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parent.parent / "anet_rack_llm" / "verified_model.py"
SPEC = importlib.util.spec_from_file_location("verified_model_under_test", MODULE_PATH)
verified_model = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = verified_model
SPEC.loader.exec_module(verified_model)

ModelSourceRefused = verified_model.ModelSourceRefused
VIEW_VARIABLES = (
    verified_model.MODEL_FILE_DESCRIPTORS_VARIABLE,
    verified_model.VERIFIED_MODEL_VIEW_VARIABLE,
    verified_model.VERIFIED_MODEL_OWNER_VARIABLE,
)


class ModelFolder:
    """Model files in a temporary folder, each opened read-only like anet passes them."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.descriptors: dict[str, int] = {}
        for name, content in files.items():
            path = Path(self.folder.name) / name
            path.write_bytes(content)
            self.descriptors[name] = os.open(path, os.O_RDONLY)

    def manifest(self, files: dict[str, object] | None = None) -> str:
        return json.dumps({"schema": 1, "files": self.descriptors if files is None else files})

    def close(self) -> None:
        for descriptor in self.descriptors.values():
            os.close(descriptor)
        self.folder.cleanup()


def minimal_model_files() -> dict[str, bytes]:
    return {
        "config.json": b'{"architectures": ["LlamaForCausalLM"]}',
        "tokenizer.json": b"{}",
        "model.safetensors": b"\x08\x00\x00\x00\x00\x00\x00\x00{}      ",
    }


class EnvironmentIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.saved_environment = {name: os.environ.pop(name, None) for name in VIEW_VARIABLES}

    def tearDown(self) -> None:
        for name, value in self.saved_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class ManifestParsingTests(EnvironmentIsolation):
    def setUp(self) -> None:
        super().setUp()
        self.model = ModelFolder(minimal_model_files())

    def tearDown(self) -> None:
        self.model.close()
        super().tearDown()

    def test_a_complete_read_only_model_is_accepted(self) -> None:
        descriptors = verified_model.parse_model_file_descriptors(self.model.manifest())
        self.assertEqual(descriptors.files, self.model.descriptors)
        self.assertEqual(descriptors.weight_file_names(), ["model.safetensors"])

    def test_text_that_is_not_json_is_refused(self) -> None:
        with self.assertRaisesRegex(ModelSourceRefused, "not JSON"):
            verified_model.parse_model_file_descriptors("{files")

    def test_another_schema_is_refused(self) -> None:
        with self.assertRaisesRegex(ModelSourceRefused, "schema 1"):
            verified_model.parse_model_file_descriptors(json.dumps({"schema": 2, "files": self.model.descriptors}))

    def test_unknown_keys_are_refused(self) -> None:
        manifest = json.dumps({"schema": 1, "files": self.model.descriptors, "url": "https://example.invalid/"})
        with self.assertRaisesRegex(ModelSourceRefused, "unknown keys: url"):
            verified_model.parse_model_file_descriptors(manifest)

    def test_an_empty_file_map_is_refused(self) -> None:
        with self.assertRaisesRegex(ModelSourceRefused, "lists no files"):
            verified_model.parse_model_file_descriptors(self.model.manifest({}))

    def test_pickled_executable_and_nested_names_are_refused(self) -> None:
        descriptor = self.model.descriptors["config.json"]
        for name in ("pytorch_model.bin", "model.pt", "modeling_custom.py", "../config.json",
                     "sub/config.json", ".config.json", "weights.gguf", "config.json.py"):
            with self.subTest(name=name):
                files = dict(self.model.descriptors)
                files[name] = descriptor
                with self.assertRaisesRegex(ModelSourceRefused, "not an accepted name"):
                    verified_model.parse_model_file_descriptors(self.model.manifest(files))

    def test_descriptor_numbers_below_three_and_non_integers_are_refused(self) -> None:
        for value in (0, 1, 2, -5, True, "7", 7.0, None):
            with self.subTest(value=value):
                files = dict(self.model.descriptors, **{"generation_config.json": value})
                with self.assertRaisesRegex(ModelSourceRefused, "descriptor number of 3 or more"):
                    verified_model.parse_model_file_descriptors(self.model.manifest(files))

    def test_a_descriptor_that_is_not_open_is_refused(self) -> None:
        closed = os.open(MODULE_PATH, os.O_RDONLY)
        os.close(closed)
        files = dict(self.model.descriptors, **{"generation_config.json": closed})
        with self.assertRaisesRegex(ModelSourceRefused, "not open in this process"):
            verified_model.parse_model_file_descriptors(self.model.manifest(files))

    def test_a_writable_descriptor_is_refused(self) -> None:
        writable_path = Path(self.model.folder.name) / "generation_config.json"
        writable_path.write_bytes(b"{}")
        writable = os.open(writable_path, os.O_RDWR)
        try:
            files = dict(self.model.descriptors, **{"generation_config.json": writable})
            with self.assertRaisesRegex(ModelSourceRefused, "open for writing"):
                verified_model.parse_model_file_descriptors(self.model.manifest(files))
        finally:
            os.close(writable)

    def test_a_directory_descriptor_is_refused(self) -> None:
        directory = os.open(self.model.folder.name, os.O_RDONLY)
        try:
            files = dict(self.model.descriptors, **{"generation_config.json": directory})
            with self.assertRaisesRegex(ModelSourceRefused, "not a regular file"):
                verified_model.parse_model_file_descriptors(self.model.manifest(files))
        finally:
            os.close(directory)

    def test_a_model_without_config_is_refused(self) -> None:
        files = {name: fd for name, fd in self.model.descriptors.items() if name != "config.json"}
        with self.assertRaisesRegex(ModelSourceRefused, "no config.json"):
            verified_model.parse_model_file_descriptors(self.model.manifest(files))

    def test_a_model_without_weights_is_refused(self) -> None:
        files = {name: fd for name, fd in self.model.descriptors.items() if name != "model.safetensors"}
        with self.assertRaisesRegex(ModelSourceRefused, "no safetensors weights"):
            verified_model.parse_model_file_descriptors(self.model.manifest(files))

    def test_the_same_file_under_two_names_is_refused(self) -> None:
        duplicate = os.open(Path(self.model.folder.name) / "config.json", os.O_RDONLY)
        try:
            files = dict(self.model.descriptors, **{"generation_config.json": duplicate})
            with self.assertRaisesRegex(ModelSourceRefused, "are the same file"):
                verified_model.parse_model_file_descriptors(self.model.manifest(files))
        finally:
            os.close(duplicate)


class ShardIndexTests(EnvironmentIsolation):
    def make_model(self, shards_passed: list[str]) -> ModelFolder:
        index = {"weight_map": {"a.weight": "model-00001-of-00002.safetensors",
                                "b.weight": "model-00002-of-00002.safetensors"}}
        files = {"config.json": b"{}", "model.safetensors.index.json": json.dumps(index).encode()}
        files.update({shard: b"\x00" * 16 for shard in shards_passed})
        return ModelFolder(files)

    def test_an_index_whose_shards_were_all_passed_is_accepted(self) -> None:
        model = self.make_model(["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
        try:
            descriptors = verified_model.parse_model_file_descriptors(model.manifest())
            self.assertEqual(len(descriptors.weight_file_names()), 2)
        finally:
            model.close()

    def test_an_index_naming_a_shard_that_was_not_passed_is_refused(self) -> None:
        model = self.make_model(["model-00001-of-00002.safetensors"])
        try:
            with self.assertRaisesRegex(ModelSourceRefused, "model-00002-of-00002.safetensors"):
                verified_model.parse_model_file_descriptors(model.manifest())
        finally:
            model.close()

    def test_an_index_without_a_weight_map_is_refused(self) -> None:
        model = ModelFolder({"config.json": b"{}", "model.safetensors": b"\x00" * 16,
                             "model.safetensors.index.json": b'{"metadata": {}}'})
        try:
            with self.assertRaisesRegex(ModelSourceRefused, "no readable weight_map"):
                verified_model.parse_model_file_descriptors(model.manifest())
        finally:
            model.close()


class ModelSourceCheckTests(EnvironmentIsolation):
    def test_any_path_is_refused_without_a_verified_view(self) -> None:
        for candidate in ("/srv/models/llama", "meta-llama/Llama-3.1-8B", "s3://bucket/model"):
            with self.subTest(candidate=candidate):
                with self.assertRaisesRegex(ModelSourceRefused, "no verified model view"):
                    verified_model.require_verified_model_directory(candidate)

    def test_starting_without_descriptors_is_refused(self) -> None:
        with self.assertRaisesRegex(ModelSourceRefused, "is not set"):
            verified_model.create_verified_model_view_from_environment()

    @unittest.skipIf(sys.platform.startswith("linux"), "the refusal applies off Linux")
    def test_the_view_is_refused_off_linux(self) -> None:
        model = ModelFolder(minimal_model_files())
        try:
            descriptors = verified_model.parse_model_file_descriptors(model.manifest())
            with self.assertRaisesRegex(ModelSourceRefused, "needs Linux"):
                verified_model.create_verified_model_view(descriptors)
        finally:
            model.close()


@unittest.skipUnless(sys.platform.startswith("linux"), "the link view needs Linux /proc")
class VerifiedViewTests(EnvironmentIsolation):
    def setUp(self) -> None:
        super().setUp()
        self.model = ModelFolder(minimal_model_files())
        os.environ[verified_model.MODEL_FILE_DESCRIPTORS_VARIABLE] = self.model.manifest()
        self.view = verified_model.create_verified_model_view_from_environment()

    def tearDown(self) -> None:
        os.chmod(self.view, 0o700)
        for entry in self.view.iterdir():
            entry.unlink()
        self.view.rmdir()
        self.model.close()
        super().tearDown()

    def test_each_link_reaches_the_descriptor_anet_passed(self) -> None:
        for name, descriptor in self.model.descriptors.items():
            with self.subTest(name=name):
                link = self.view / name
                self.assertEqual(os.readlink(link), f"/proc/{os.getpid()}/fd/{descriptor}")
                self.assertEqual(os.stat(link).st_ino, os.fstat(descriptor).st_ino)
                self.assertEqual(link.read_bytes(), (Path(self.model.folder.name) / name).read_bytes())

    def test_the_view_is_owner_read_only(self) -> None:
        self.assertEqual(stat.S_IMODE(os.stat(self.view).st_mode), 0o500)

    def test_the_view_is_the_only_accepted_model_source(self) -> None:
        self.assertEqual(verified_model.require_verified_model_directory(self.view), os.path.realpath(self.view))
        for candidate in (self.model.folder.name, "/", "meta-llama/Llama-3.1-8B"):
            with self.subTest(candidate=candidate):
                with self.assertRaisesRegex(ModelSourceRefused, "the only model source"):
                    verified_model.require_verified_model_directory(candidate)

    def test_a_file_added_to_the_view_is_refused(self) -> None:
        os.chmod(self.view, 0o700)
        (self.view / "generation_config.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ModelSourceRefused, "is not a descriptor link"):
            verified_model.require_verified_model_directory(self.view)

    def test_a_relinked_file_is_refused(self) -> None:
        os.chmod(self.view, 0o700)
        (self.view / "config.json").unlink()
        os.symlink(Path(self.model.folder.name) / "config.json", self.view / "config.json")
        with self.assertRaisesRegex(ModelSourceRefused, "no longer matches"):
            verified_model.require_verified_model_directory(self.view)

    def test_a_second_view_in_the_same_process_tree_is_refused(self) -> None:
        with self.assertRaisesRegex(ModelSourceRefused, "already exists"):
            verified_model.create_verified_model_view_from_environment()

    def test_only_passed_file_names_resolve(self) -> None:
        self.assertEqual(verified_model.verified_model_file(self.view, "config.json"), str(Path(os.path.realpath(self.view)) / "config.json"))
        for name in ("generation_config.json", "pytorch_model.bin"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ModelSourceRefused, "was not passed by anet"):
                    verified_model.verified_model_file(self.view, name)

    def test_a_spawned_process_without_the_descriptors_reads_through_the_owner_links(self) -> None:
        # GPU workers start with the spawn method, which closes every inherited descriptor; they
        # must still reach the files through /proc/<owner>/fd.
        reader = subprocess.run(
            [sys.executable, "-I", "-c", "import sys; sys.stdout.buffer.write(open(sys.argv[1], 'rb').read())",
             str(self.view / "config.json")],
            close_fds=True, capture_output=True, check=True,
        )
        self.assertEqual(reader.stdout, minimal_model_files()["config.json"])


class AirGapPolicyTests(unittest.TestCase):
    def test_safetensors_load_format_is_accepted(self) -> None:
        self.assertEqual(verified_model.validate_load_format("safetensors"), "safetensors")
        self.assertEqual(verified_model.validate_load_format("SAFETENSORS"), "safetensors")

    def test_dummy_and_other_load_formats_are_refused(self) -> None:
        for load_format in ("dummy", "DUMMY", "pt", "auto", "gguf"):
            with self.subTest(load_format=load_format):
                with self.assertRaisesRegex(ValueError, "refused"):
                    verified_model.validate_load_format(load_format)

    def test_clean_airgap_serve_args_are_accepted(self) -> None:
        args = Namespace(
            tool_server=None,
            middleware=[],
            tool_parser_plugin="",
            reasoning_parser_plugin="",
            load_format="safetensors",
        )
        verified_model.validate_airgap_serve_args(args)

    def test_tool_server_is_refused(self) -> None:
        for value in ("demo", "127.0.0.1:8000"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "--tool-server"):
                    verified_model.validate_airgap_serve_args(Namespace(tool_server=value))

    def test_middleware_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "--middleware"):
            verified_model.validate_airgap_serve_args(
                Namespace(middleware=["pkg.mod.CustomMiddleware"])
            )

    def test_tool_parser_plugin_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "--tool-parser-plugin"):
            verified_model.validate_airgap_serve_args(
                Namespace(tool_parser_plugin="/tmp/custom_tool_parser.py")
            )

    def test_reasoning_parser_plugin_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "--reasoning-parser-plugin"):
            verified_model.validate_airgap_serve_args(
                Namespace(reasoning_parser_plugin="/tmp/custom_reasoning_parser.py")
            )

    def test_structured_outputs_reasoning_parser_plugin_is_refused(self) -> None:
        for config in (
            {"reasoning_parser_plugin": "/tmp/custom_reasoning_parser.py"},
            Namespace(reasoning_parser_plugin="/tmp/custom_reasoning_parser.py"),
        ):
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, "reasoning_parser_plugin"):
                    verified_model.validate_airgap_serve_args(
                        Namespace(structured_outputs_config=config)
                    )

    def test_dummy_load_format_in_serve_args_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "refused"):
            verified_model.validate_airgap_serve_args(Namespace(load_format="dummy"))


if __name__ == "__main__":
    unittest.main()

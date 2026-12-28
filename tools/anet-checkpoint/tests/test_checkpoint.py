"""specs/0189 DVF-1 to DVF-4: what is refused, what is not, and the hub setting."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from anet_checkpoint import UnsafeCheckpointError, refuse_unsafe_checkpoint

NESTED = [
    lambda entry: entry,
    lambda entry: {"text_config": entry},
    lambda entry: {"layers": [1, {"inner": [entry]}]},
]


def write(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    folder = tmp_path / "checkpoint"
    write(folder / "config.json", {"model_type": "llama", "trust_remote_code": False, "attn_implementation": "eager"})
    write(folder / "tokenizer_config.json", {"chat_template": "{{ messages }}", "trust_remote_code": None})
    write(folder / "tokenizer.json", {"model": {"vocab": {"auto_map": 0, "configuration_files": 1}}})
    write(folder / "vocab.json", {"auto_map": 0})
    write(folder / "added_tokens.json", {"auto_map": 0})
    (folder / "model.safetensors").write_bytes(b"")
    metadata = folder / ".cache" / "huggingface" / "download" / "config.json.metadata"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("commit\netag\n0\n", encoding="utf-8")
    return folder


def test_an_ordinary_checkpoint_passes(checkpoint: Path) -> None:
    refuse_unsafe_checkpoint(checkpoint)


def test_a_hub_cache_snapshot_with_links_to_its_blobs_passes(tmp_path: Path) -> None:
    repository = tmp_path / "models--owner--name"
    snapshot = repository / "snapshots" / "0123"
    write(repository / "blobs" / "abc", {"model_type": "llama"})
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").symlink_to(Path("..") / ".." / "blobs" / "abc")
    refuse_unsafe_checkpoint(snapshot)


def test_a_snapshot_link_to_another_repository_is_refused(tmp_path: Path) -> None:
    write(tmp_path / "models--other--name" / "blobs" / "abc", {"model_type": "llama"})
    snapshot = tmp_path / "models--owner--name" / "snapshots" / "0123"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").symlink_to(tmp_path / "models--other--name" / "blobs" / "abc")
    with pytest.raises(UnsafeCheckpointError, match="outside the checkpoint"):
        refuse_unsafe_checkpoint(snapshot)


@pytest.mark.parametrize(
    "file",
    ["modeling.py", "evil.PY", "evil.Py", "nested/evil.py", ".cache/huggingface/download/evil.py", ".hidden/evil.py"],
)
def test_python_code_anywhere_is_refused(checkpoint: Path, file: str) -> None:
    path = checkpoint / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("raise SystemExit\n", encoding="utf-8")
    with pytest.raises(UnsafeCheckpointError, match="ships Python code"):
        refuse_unsafe_checkpoint(checkpoint)


@pytest.mark.parametrize("target", [".cache/huggingface/download", "..", "missing"])
def test_a_link_that_is_not_to_a_file_is_refused(checkpoint: Path, target: str) -> None:
    (checkpoint / "linked").symlink_to(target)
    with pytest.raises(UnsafeCheckpointError, match="does not lead to a file"):
        refuse_unsafe_checkpoint(checkpoint)


def test_a_link_to_a_file_outside_is_refused(checkpoint: Path, tmp_path: Path) -> None:
    write(tmp_path / "outside.json", {})
    (checkpoint / "generation_config.json").symlink_to(tmp_path / "outside.json")
    with pytest.raises(UnsafeCheckpointError, match="outside the checkpoint"):
        refuse_unsafe_checkpoint(checkpoint)


@pytest.mark.parametrize("nest", NESTED)
@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ({"auto_map": {"AutoConfig": "configuration.C"}}, "custom classes"),
        ({"configuration_files": ["config.4.0.0.json"]}, "other configuration files"),
        ({"trust_remote_code": True}, "remote code"),
        ({"trust_remote_code": "false"}, "remote code"),
        ({"trust_remote_code": 1}, "remote code"),
        ({"_attn_implementation_internal": "owner/kernel"}, "attention code"),
        ({"_attn_implementation": "flash|owner/kernel:name"}, "attention code"),
        ({"attn_implementation": {"text_config": "owner/kernel"}}, "attention code"),
    ],
)
def test_an_entry_that_leads_to_code_is_refused_at_any_depth(checkpoint: Path, nest, entry: dict, reason: str) -> None:
    write(checkpoint / "config.json", nest(entry))
    with pytest.raises(UnsafeCheckpointError, match=reason):
        refuse_unsafe_checkpoint(checkpoint)


@pytest.mark.parametrize("file", ["config.4.0.0.json", "processor_config.json", "sub/config.JSON"])
def test_every_configuration_file_is_read(checkpoint: Path, file: str) -> None:
    write(checkpoint / file, {"auto_map": {"AutoConfig": "configuration.C"}})
    with pytest.raises(UnsafeCheckpointError, match="custom classes"):
        refuse_unsafe_checkpoint(checkpoint)


def test_a_configuration_that_is_not_json_is_refused(checkpoint: Path) -> None:
    (checkpoint / "config.json").write_text("{", encoding="utf-8")
    with pytest.raises(UnsafeCheckpointError, match="not readable JSON"):
        refuse_unsafe_checkpoint(checkpoint)


@pytest.mark.parametrize("name", ["../../escaped", "/absolute", "a\\b", "", "with space", "line\n"])
@pytest.mark.parametrize("form", ["list", "object"])
def test_a_template_name_that_is_no_file_name_is_refused(checkpoint: Path, form: str, name: str) -> None:
    templates = [{"name": name, "template": "x"}] if form == "list" else {name: "x"}
    write(checkpoint / "tokenizer_config.json", {"chat_template": templates})
    with pytest.raises(UnsafeCheckpointError, match="names a chat template"):
        refuse_unsafe_checkpoint(checkpoint)


def test_a_template_without_a_name_and_a_file_with_a_bad_one_are_refused(checkpoint: Path) -> None:
    write(checkpoint / "tokenizer_config.json", {"chat_template": [{"template": "x"}]})
    with pytest.raises(UnsafeCheckpointError, match="names a chat template"):
        refuse_unsafe_checkpoint(checkpoint)
    write(checkpoint / "tokenizer_config.json", {})
    folder = checkpoint / "additional_chat_templates"
    folder.mkdir()
    (folder / "tool use.jinja").write_text("x", encoding="utf-8")
    with pytest.raises(UnsafeCheckpointError, match="names a chat template"):
        refuse_unsafe_checkpoint(checkpoint)


def test_ordinary_template_names_pass(checkpoint: Path) -> None:
    templates = [{"name": "default", "template": "x"}, {"name": "tool_use-2.1", "template": "y"}]
    write(checkpoint / "tokenizer_config.json", {"chat_template": templates})
    folder = checkpoint / "additional_chat_templates"
    folder.mkdir()
    (folder / "rag.jinja").write_text("x", encoding="utf-8")
    refuse_unsafe_checkpoint(checkpoint)


def run_with_stand_in_hub_library(tmp_path: Path, program: str) -> subprocess.CompletedProcess:
    """The hub library is not a dependency here; a stand-in reads the setting
    when it is loaded, as the library does."""
    package = tmp_path / "huggingface_hub"
    package.mkdir()
    (package / "__init__.py").write_text("from . import constants\n", encoding="utf-8")
    (package / "constants.py").write_text(
        "import os\nHF_HUB_OFFLINE = os.environ.get('HF_HUB_OFFLINE') == '1'\n", encoding="utf-8"
    )
    environment = {name: value for name, value in os.environ.items() if not name.startswith(("HF_", "TRANSFORMERS_"))}
    environment["PYTHONPATH"] = str(tmp_path)
    return subprocess.run([sys.executable, "-c", program], env=environment, capture_output=True, text=True)


def test_the_hub_is_off_when_the_library_is_loaded_afterwards(tmp_path: Path) -> None:
    completed = run_with_stand_in_hub_library(
        tmp_path,
        "import anet_checkpoint; anet_checkpoint.switch_hub_off(); "
        "import huggingface_hub; assert huggingface_hub.constants.HF_HUB_OFFLINE; anet_checkpoint.switch_hub_off()",
    )
    assert completed.returncode == 0, completed.stderr


def test_switching_off_too_late_is_an_error(tmp_path: Path) -> None:
    completed = run_with_stand_in_hub_library(
        tmp_path, "import huggingface_hub, anet_checkpoint; anet_checkpoint.switch_hub_off()"
    )
    assert completed.returncode != 0
    assert "was loaded with the model hub on" in completed.stderr

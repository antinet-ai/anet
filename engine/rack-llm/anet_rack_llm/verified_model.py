"""The only model source of the rack runtime: files anet verified and passed as descriptors.

anet verifies the signed model bundle, opens each file read-only and starts the runtime with the
descriptors inherited and their map in ANET_RACK_LLM_MODEL_FDS, a JSON object such as
{"schema": 1, "files": {"config.json": 5, "model.safetensors": 6, "tokenizer.json": 7}}.

The process that received the descriptors builds a private directory of links to
/proc/<its pid>/fd/<n>, so the configuration, tokenizer and weight readers open exactly the files
anet verified, and its child processes (engine core, GPU workers) reach them through the same
links. Every model path the runtime is given is checked against that directory; any other model
source is refused.

This module uses only the standard library and imports nothing of the runtime, so anet's tests
can load it on a machine without the GPU stack.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import stat
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

MODEL_FILE_DESCRIPTORS_VARIABLE = "ANET_RACK_LLM_MODEL_FDS"
VERIFIED_MODEL_VIEW_VARIABLE = "ANET_RACK_LLM_VERIFIED_MODEL_VIEW"
VERIFIED_MODEL_OWNER_VARIABLE = "ANET_RACK_LLM_VERIFIED_MODEL_OWNER_PID"

MANIFEST_SCHEMA = 1
LOWEST_MODEL_FILE_DESCRIPTOR = 3
LARGEST_INDEX_FILE_BYTES = 64 * 1024 * 1024
LARGEST_MANIFEST_ENTRIES = 4096

# Configuration, tokenizer and processor files are JSON, Jinja templates, plain-text vocabularies
# and SentencePiece or TikToken vocabularies; weights are safetensors. None of them is executable
# or pickled, and none sits in a subfolder.
METADATA_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.(json|jinja)")
VOCABULARY_FILE_NAMES = frozenset(
    {
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
        "tiktoken.model",
        "vocab.txt",
        "merges.txt",
    }
)
SAFETENSORS_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.safetensors")
SAFETENSORS_INDEX_NAME = "model.safetensors.index.json"
PROCESS_DESCRIPTOR_LINK = re.compile(r"/proc/(\d+)/fd/(\d+)")


class ModelSourceRefused(ValueError):
    """A model source other than anet's verified descriptors, or a malformed hand-off."""


@dataclass(frozen=True)
class ModelFileDescriptors:
    """The validated name-to-descriptor map anet passed."""

    files: dict[str, int]

    def weight_file_names(self) -> list[str]:
        return sorted(name for name in self.files if SAFETENSORS_FILE_NAME.fullmatch(name))


def is_allowed_model_file_name(name: str) -> bool:
    return (
        name in VOCABULARY_FILE_NAMES
        or METADATA_FILE_NAME.fullmatch(name) is not None
        or SAFETENSORS_FILE_NAME.fullmatch(name) is not None
    )


def _require_read_only_regular_file(name: str, descriptor: int) -> os.stat_result:
    try:
        status = os.fstat(descriptor)
    except OSError as error:
        raise ModelSourceRefused(
            f"model file {name!r}: descriptor {descriptor} is not open in this process ({error})"
        ) from error
    if not stat.S_ISREG(status.st_mode):
        raise ModelSourceRefused(f"model file {name!r}: descriptor {descriptor} is not a regular file")
    access_mode = fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE
    if access_mode != os.O_RDONLY:
        raise ModelSourceRefused(
            f"model file {name!r}: descriptor {descriptor} is open for writing; anet passes read-only descriptors"
        )
    return status


def _read_whole_descriptor(name: str, descriptor: int, largest_bytes: int) -> bytes:
    size = os.fstat(descriptor).st_size
    if size > largest_bytes:
        raise ModelSourceRefused(f"model file {name!r} is {size} bytes, above the {largest_bytes}-byte limit")
    chunks: list[bytes] = []
    offset = 0
    while offset < size:
        chunk = os.pread(descriptor, size - offset, offset)
        if not chunk:
            raise ModelSourceRefused(f"model file {name!r} ended at byte {offset} of {size}")
        chunks.append(chunk)
        offset += len(chunk)
    return b"".join(chunks)


def _require_complete_shard_set(descriptors: dict[str, int]) -> None:
    index_descriptor = descriptors.get(SAFETENSORS_INDEX_NAME)
    if index_descriptor is None:
        return
    raw_index = _read_whole_descriptor(SAFETENSORS_INDEX_NAME, index_descriptor, LARGEST_INDEX_FILE_BYTES)
    try:
        weight_map = json.loads(raw_index)["weight_map"]
    except (ValueError, KeyError, TypeError) as error:
        raise ModelSourceRefused(f"{SAFETENSORS_INDEX_NAME} has no readable weight_map ({error})") from error
    if not isinstance(weight_map, dict):
        raise ModelSourceRefused(f"{SAFETENSORS_INDEX_NAME}: weight_map is not an object")
    missing_shards = sorted({str(shard) for shard in weight_map.values()} - set(descriptors))
    if missing_shards:
        raise ModelSourceRefused(f"{SAFETENSORS_INDEX_NAME} names shards anet did not pass: {', '.join(missing_shards)}")


def parse_model_file_descriptors(manifest_text: str) -> ModelFileDescriptors:
    """Validates anet's descriptor map: names, numbers, and that every descriptor is a read-only file."""
    try:
        manifest = json.loads(manifest_text)
    except ValueError as error:
        raise ModelSourceRefused(f"{MODEL_FILE_DESCRIPTORS_VARIABLE} is not JSON ({error})") from error
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise ModelSourceRefused(f"{MODEL_FILE_DESCRIPTORS_VARIABLE} must be an object with schema {MANIFEST_SCHEMA}")
    unknown_keys = sorted(set(manifest) - {"schema", "files"})
    if unknown_keys:
        raise ModelSourceRefused(f"{MODEL_FILE_DESCRIPTORS_VARIABLE} has unknown keys: {', '.join(unknown_keys)}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ModelSourceRefused(f"{MODEL_FILE_DESCRIPTORS_VARIABLE} lists no files")
    if len(files) > LARGEST_MANIFEST_ENTRIES:
        raise ModelSourceRefused(f"{MODEL_FILE_DESCRIPTORS_VARIABLE} lists {len(files)} files, above {LARGEST_MANIFEST_ENTRIES}")

    validated: dict[str, int] = {}
    seen_files: dict[tuple[int, int], str] = {}
    for name, descriptor in files.items():
        if not isinstance(name, str) or not is_allowed_model_file_name(name):
            raise ModelSourceRefused(
                f"model file {name!r} is not an accepted name: configuration, tokenizer and processor "
                "files and safetensors weights only (no pickle, no code)"
            )
        if isinstance(descriptor, bool) or not isinstance(descriptor, int) or descriptor < LOWEST_MODEL_FILE_DESCRIPTOR:
            raise ModelSourceRefused(f"model file {name!r}: {descriptor!r} is not a descriptor number of 3 or more")
        status = _require_read_only_regular_file(name, descriptor)
        identity = (status.st_dev, status.st_ino)
        if identity in seen_files:
            raise ModelSourceRefused(f"model files {seen_files[identity]!r} and {name!r} are the same file")
        seen_files[identity] = name
        validated[name] = descriptor

    if "config.json" not in validated:
        raise ModelSourceRefused("anet passed no config.json")
    descriptors = ModelFileDescriptors(files=validated)
    if not descriptors.weight_file_names():
        raise ModelSourceRefused("anet passed no safetensors weights")
    _require_complete_shard_set(validated)
    return descriptors


def _require_linux_process_descriptors() -> None:
    if not sys.platform.startswith("linux"):
        raise ModelSourceRefused("the verified model view needs Linux /proc descriptor links")


def _descriptor_link(owner_pid: int, descriptor: int) -> str:
    return f"/proc/{owner_pid}/fd/{descriptor}"


def create_verified_model_view(descriptors: ModelFileDescriptors) -> Path:
    """Builds the private link directory in the process that holds the descriptors and records it
    in the environment its child processes inherit."""
    _require_linux_process_descriptors()
    if os.environ.get(VERIFIED_MODEL_VIEW_VARIABLE):
        raise ModelSourceRefused("a verified model view already exists in this process tree")
    owner_pid = os.getpid()
    view = Path(tempfile.mkdtemp(prefix="anet-rack-llm-model-"))
    for name, descriptor in descriptors.files.items():
        link = view / name
        os.symlink(_descriptor_link(owner_pid, descriptor), link)
        linked, held = os.stat(link), os.fstat(descriptor)
        if (linked.st_dev, linked.st_ino) != (held.st_dev, held.st_ino):
            raise ModelSourceRefused(f"model file {name!r}: the link does not reach descriptor {descriptor}")
    os.chmod(view, 0o500)
    os.environ[VERIFIED_MODEL_VIEW_VARIABLE] = str(view)
    os.environ[VERIFIED_MODEL_OWNER_VARIABLE] = str(owner_pid)
    return view


def create_verified_model_view_from_environment() -> Path:
    manifest_text = os.environ.get(MODEL_FILE_DESCRIPTORS_VARIABLE)
    if not manifest_text:
        raise ModelSourceRefused(
            f"{MODEL_FILE_DESCRIPTORS_VARIABLE} is not set: the rack runtime loads models only from "
            "descriptors anet passes after verifying the signed bundle"
        )
    return create_verified_model_view(parse_model_file_descriptors(manifest_text))


def require_verified_model_directory(candidate: str | os.PathLike[str]) -> str:
    """Returns the verified view's path if `candidate` names it, and refuses any other source."""
    view_text = os.environ.get(VERIFIED_MODEL_VIEW_VARIABLE)
    owner_text = os.environ.get(VERIFIED_MODEL_OWNER_VARIABLE)
    manifest_text = os.environ.get(MODEL_FILE_DESCRIPTORS_VARIABLE)
    if not view_text or not owner_text or not manifest_text:
        raise ModelSourceRefused(
            f"model source {os.fspath(candidate)!r} refused: no verified model view; start the runtime "
            "through anet, which passes the verified model as descriptors"
        )
    view = os.path.realpath(view_text)
    if os.path.realpath(os.fspath(candidate)) != view:
        raise ModelSourceRefused(
            f"model source {os.fspath(candidate)!r} refused: the only model source is the verified view {view}"
        )
    _require_view_matches_manifest(view, int(owner_text), manifest_text)
    return view


def _require_view_matches_manifest(view: str, owner_pid: int, manifest_text: str) -> None:
    manifest = json.loads(manifest_text)
    expected_links = {name: _descriptor_link(owner_pid, descriptor) for name, descriptor in manifest["files"].items()}
    actual_links: dict[str, str] = {}
    with os.scandir(view) as entries:
        for entry in entries:
            if not entry.is_symlink():
                raise ModelSourceRefused(f"verified view {view}: {entry.name!r} is not a descriptor link")
            actual_links[entry.name] = os.readlink(entry.path)
    if actual_links != expected_links:
        raise ModelSourceRefused(f"verified view {view} no longer matches the descriptors anet passed")
    for name, target in actual_links.items():
        if PROCESS_DESCRIPTOR_LINK.fullmatch(target) is None or not stat.S_ISREG(os.stat(os.path.join(view, name)).st_mode):
            raise ModelSourceRefused(f"verified view {view}: {name!r} does not reach a regular file")


def verified_model_file(directory: str | os.PathLike[str], name: str) -> str:
    """The path of one file of the verified view, refusing names anet did not pass."""
    view = require_verified_model_directory(directory)
    if not is_allowed_model_file_name(name) or not os.path.lexists(os.path.join(view, name)):
        raise ModelSourceRefused(f"model file {name!r} was not passed by anet")
    return os.path.join(view, name)


def validate_load_format(load_format: str) -> str:
    normalized = load_format.lower()
    if normalized != "safetensors":
        raise ValueError(
            f"load format {load_format!r} refused: the runtime loads only "
            "safetensors from the verified model view"
        )
    return normalized


def validate_airgap_serve_args(args: object) -> None:
    refused: list[str] = []
    if getattr(args, "tool_server", None):
        refused.append("--tool-server")
    if getattr(args, "middleware", None):
        refused.append("--middleware")
    if getattr(args, "tool_parser_plugin", None):
        refused.append("--tool-parser-plugin")
    if getattr(args, "reasoning_parser_plugin", None):
        refused.append("--reasoning-parser-plugin")
    structured_outputs_config = getattr(args, "structured_outputs_config", None)
    if isinstance(structured_outputs_config, dict):
        structured_reasoning_plugin = structured_outputs_config.get("reasoning_parser_plugin")
    else:
        structured_reasoning_plugin = getattr(
            structured_outputs_config, "reasoning_parser_plugin", None
        )
    if structured_reasoning_plugin:
        refused.append("--structured-outputs-config (reasoning_parser_plugin)")
    if refused:
        raise ValueError(
            f"{', '.join(refused)} refused: disabled in air-gapped rack runtime"
        )
    load_format = getattr(args, "load_format", None)
    if load_format is not None:
        validate_load_format(load_format)

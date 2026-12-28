"""What every tool that reads a Hugging Face checkpoint does first (specs/0189).

A checkpoint is a folder somebody else made. The libraries that read it can be
led to run Python it carries or names, and to write files under names it
chooses. `refuse_unsafe_checkpoint` looks for the code, the links and the
entries that lead there, and `switch_hub_off` keeps the libraries from fetching
anything.
"""

import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

CODE_SUFFIX = ".py"
CONFIGURATION_SUFFIX = ".json"
# A vocabulary may contain any word, the refused entries included, and no
# library reads these files as a configuration.
VOCABULARY_FILES = frozenset({"tokenizer.json", "vocab.json", "added_tokens.json"})

CUSTOM_CLASSES_ENTRY = "auto_map"
OTHER_CONFIGURATIONS_ENTRY = "configuration_files"
REMOTE_CODE_ENTRY = "trust_remote_code"
ATTENTION_ENTRIES = frozenset({"attn_implementation", "_attn_implementation", "_attn_implementation_internal"})
CHAT_TEMPLATE_ENTRY = "chat_template"
CHAT_TEMPLATE_DIRECTORY = "additional_chat_templates"
CHAT_TEMPLATE_NAME = re.compile(r"[A-Za-z0-9_.-]+")

HUB_SNAPSHOTS_DIRECTORY = "snapshots"
HUB_BLOBS_DIRECTORY = "blobs"
HUB_REPOSITORY_PREFIX = "models--"

HUB_SETTINGS_MODULE = "huggingface_hub.constants"
HUB_OFF_SETTINGS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}


class UnsafeCheckpointError(ValueError):
    """The checkpoint holds something that could act on this machine; the
    message names it."""


def switch_hub_off() -> None:
    """Keeps the model hub off for this process and the ones it starts. The
    hub library reads the setting once, when it is loaded, so this comes before
    the first import of a library that uses it."""
    os.environ.update(HUB_OFF_SETTINGS)
    loaded = sys.modules.get(HUB_SETTINGS_MODULE)
    if loaded is not None and not loaded.HF_HUB_OFFLINE:
        raise RuntimeError(
            f"{HUB_SETTINGS_MODULE} was loaded with the model hub on; call switch_hub_off before importing what uses it"
        )


def refuse_unsafe_checkpoint(checkpoint: Path) -> None:
    """Raises `UnsafeCheckpointError` for a checkpoint that ships Python code,
    links out of itself, names code or another configuration to load, or names
    a chat template in a way that is not a plain file name."""
    root = checkpoint.resolve(strict=True)
    if not root.is_dir():
        raise UnsafeCheckpointError(f"{checkpoint} is not a checkpoint folder")
    for path in _files(root):
        name = path.name.casefold()
        shown = path.relative_to(root)
        if name.endswith(CODE_SUFFIX):
            raise UnsafeCheckpointError(
                f"The checkpoint ships Python code ({shown}), which a library could run on this machine; "
                "use only checkpoints whose classes the libraries provide"
            )
        if CHAT_TEMPLATE_DIRECTORY in shown.parts[:-1]:
            _refuse_template_name(path.stem, shown)
        if name.endswith(CONFIGURATION_SUFFIX) and name not in VOCABULARY_FILES:
            _refuse_entries(_read_configuration(path, shown), shown)


def _files(root: Path) -> Iterator[Path]:
    folders = [root]
    while folders:
        for entry in sorted(folders.pop().iterdir()):
            if entry.is_symlink():
                _refuse_link(entry, root)
            if entry.is_dir():
                folders.append(entry)
            else:
                yield entry


def _refuse_link(link: Path, root: Path) -> None:
    shown = link.relative_to(root)
    target = link.resolve()
    if not target.is_file():
        raise UnsafeCheckpointError(f"The checkpoint's {shown} is a link that does not lead to a file")
    allowed = [root]
    if root.parent.name == HUB_SNAPSHOTS_DIRECTORY and root.parents[1].name.startswith(HUB_REPOSITORY_PREFIX):
        allowed.append(root.parents[1] / HUB_BLOBS_DIRECTORY)
    if not any(target.is_relative_to(folder) for folder in allowed):
        raise UnsafeCheckpointError(f"The checkpoint's {shown} is a link to {target}, outside the checkpoint")


def _read_configuration(path: Path, shown: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as error:
        raise UnsafeCheckpointError(f"The checkpoint's {shown} is not readable JSON: {error}") from error


def _refuse_entries(configuration: object, shown: Path) -> None:
    for entry, value in _entries(configuration):
        if entry == CUSTOM_CLASSES_ENTRY:
            raise UnsafeCheckpointError(
                f"The checkpoint's {shown} names custom classes ({entry}), which a library could load as code on "
                "this machine; use only checkpoints whose classes the libraries provide"
            )
        if entry == OTHER_CONFIGURATIONS_ENTRY:
            raise UnsafeCheckpointError(
                f"The checkpoint's {shown} sends the libraries to other configuration files ({entry})"
            )
        if entry == REMOTE_CODE_ENTRY and value is not None and value is not False:
            raise UnsafeCheckpointError(f"The checkpoint's {shown} asks for remote code to be trusted ({entry})")
        if entry in ATTENTION_ENTRIES and any("/" in text for text in _texts(value)):
            raise UnsafeCheckpointError(
                f"The checkpoint's {shown} takes its attention code from a repository ({entry})"
            )
        if entry == CHAT_TEMPLATE_ENTRY:
            for name in _template_names(value, shown):
                _refuse_template_name(name, shown)


def _entries(configuration: object) -> Iterator[tuple[str, object]]:
    """Every name and value of every object in the file, at any depth."""
    pending = [configuration]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            yield from value.items()
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)


def _texts(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for inner in value.values():
            yield from _texts(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _texts(inner)


def _template_names(value: object, shown: Path) -> list[object]:
    """The names of a file's chat templates: one unnamed text, an object from
    names to texts, or a list of objects that each hold a name."""
    if value is None or isinstance(value, str):
        return []
    if isinstance(value, dict):
        return list(value)
    if isinstance(value, list) and all(isinstance(template, dict) for template in value):
        return [template.get("name") for template in value]
    raise UnsafeCheckpointError(f"The checkpoint's {shown} holds chat templates in a form that is not known")


def _refuse_template_name(name: object, shown: Path) -> None:
    if not isinstance(name, str) or not CHAT_TEMPLATE_NAME.fullmatch(name):
        raise UnsafeCheckpointError(
            f"The checkpoint's {shown} names a chat template {name!r}; a name holds only letters, digits, "
            "'_', '-' and '.'"
        )

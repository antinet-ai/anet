# SPDX-License-Identifier: Apache-2.0
"""Model file lookups, served only from the verified model view (specs/0110 RLR-4).

Every function keeps the signature its callers use; a `revision`, `repo_type` or `token` argument
names nothing in a verified view and must be left unset.
"""

import fnmatch
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from anet_rack_llm.logger import init_logger
from anet_rack_llm.verified_model import (
    ModelSourceRefused,
    require_verified_model_directory,
)

logger = init_logger(__name__)

_LOCAL_REVISIONS = (None, "main")


def _verified_directory(
    model: str | Path,
    revision: str | None = None,
    repo_type: str | None = None,
    token: str | bool | None = None,
) -> str:
    if revision not in _LOCAL_REVISIONS:
        raise ModelSourceRefused(
            f"revision {revision!r} refused: the verified model view has no revisions"
        )
    if repo_type not in (None, "model"):
        raise ModelSourceRefused(f"repository type {repo_type!r} refused")
    if token not in (None, False):
        raise ModelSourceRefused("an access token was given; the runtime never downloads")
    return require_verified_model_directory(model)


def resolve_revision(
    repo_id: str,
    revision: str | None = None,
    token: str | bool | None = None,
) -> str | None:
    _verified_directory(repo_id, revision, token=token)
    return revision


_R = TypeVar("_R")


def with_retry(
    func: Callable[[], _R],
    log_msg: str,
    max_retries: int = 2,
    retry_delay: int = 2,
    fatal_errors: tuple[type[Exception], ...] = (),
) -> _R:
    """Call `func`, retrying transient local read failures."""
    for attempt in range(max_retries):
        try:
            return func()
        except (ModelSourceRefused, *fatal_errors):
            raise
        except Exception as e:
            if attempt == max_retries - 1:
                logger.error("%s: %s", log_msg, e)
                raise
            logger.error(
                "%s: %s, retrying %d of %d", log_msg, e, attempt + 1, max_retries
            )
            time.sleep(retry_delay)
            retry_delay *= 2

    raise AssertionError("Should not be reached")


def list_repo_files(
    repo_id: str,
    *,
    revision: str | None = None,
    repo_type: str | None = None,
    token: str | bool | None = None,
) -> list[str]:
    view = _verified_directory(repo_id, revision, repo_type, token)
    return sorted(entry.name for entry in os.scandir(view))


def list_filtered_repo_files(
    model_name_or_path: str,
    allow_patterns: list[str],
    revision: str | None = None,
    repo_type: str | None = None,
    token: str | bool | None = None,
) -> list[str]:
    all_files = list_repo_files(
        repo_id=model_name_or_path,
        revision=revision,
        token=token,
        repo_type=repo_type,
    )
    file_list = []
    for pattern in allow_patterns:
        file_list.extend(
            [
                file
                for file in all_files
                if fnmatch.fnmatch(os.path.basename(file), pattern)
            ]
        )
    return file_list


def any_pattern_in_repo_files(
    model_name_or_path: str,
    allow_patterns: list[str],
    revision: str | None = None,
    repo_type: str | None = None,
    token: str | bool | None = None,
):
    return (
        len(
            list_filtered_repo_files(
                model_name_or_path=model_name_or_path,
                allow_patterns=allow_patterns,
                revision=revision,
                repo_type=repo_type,
                token=token,
            )
        )
        > 0
    )


def is_mistral_model_repo(
    model_name_or_path: str,
    revision: str | None = None,
    repo_type: str | None = None,
    token: str | bool | None = None,
) -> bool:
    return any_pattern_in_repo_files(
        model_name_or_path=model_name_or_path,
        allow_patterns=["consolidated*.safetensors"],
        revision=revision,
        repo_type=repo_type,
        token=token,
    )


def file_exists(
    repo_id: str,
    file_name: str,
    *,
    repo_type: str | None = None,
    revision: str | None = None,
    token: str | bool | None = None,
) -> bool:
    file_list = list_repo_files(
        repo_id, repo_type=repo_type, revision=revision, token=token
    )
    return file_name in file_list


def file_or_path_exists(
    model: str | Path, config_name: str, revision: str | None
) -> bool:
    view = _verified_directory(model, revision)
    return os.path.isfile(os.path.join(view, config_name))


def get_model_path(model: str | Path, revision: str | None = None):
    return _verified_directory(model, revision)


def get_subfolder_path(
    model: str,
    subfolder: str,
    revision: str | None = None,
    cache_dir: str | None = None,
) -> str:
    _verified_directory(model, revision)
    raise ModelSourceRefused(
        f"subfolder {subfolder!r} refused: the verified model view is one flat set of files"
    )


def get_non_weight_snapshot_path(
    repo_id: str,
    revision: str | None = None,
    cache_dir: str | None = None,
    token: str | bool | None = None,
) -> str:
    return _verified_directory(repo_id, revision, token=token)


def try_get_local_file(
    model: str | Path, file_name: str, revision: str | None = "main"
) -> Path | None:
    view = _verified_directory(model, revision)
    file_path = Path(view) / file_name
    return file_path if file_path.is_file() else None


def get_hf_file_bytes(
    file_name: str, model: str | Path, revision: str | None = "main"
) -> bytes | None:
    file_path = try_get_local_file(model=model, file_name=file_name, revision=revision)
    if file_path is None:
        return None
    with open(file_path, "rb") as file:
        return file.read()


def get_hf_file_to_dict(
    file_name: str, model: str | Path, revision: str | None = "main"
):
    file_path = try_get_local_file(model=model, file_name=file_name, revision=revision)
    if file_path is None:
        return None
    with open(file_path) as file:
        return json.load(file)

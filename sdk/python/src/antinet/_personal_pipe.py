"""How the SDK finds a personal site's pipe on Windows (specs/0151, QIN-8 to
QIN-10): the site's service leaves the pipe's name in a file in the site's
home, because the name itself holds the account's SID. Nothing here depends
on Windows, so the rules are tested on every platform."""

from __future__ import annotations

import os
import re
import sys

from ._errors import AntinetError

PIPE_NAME_FILE = "antinet.pipe"
# Windows limits a pipe's whole name to 256 characters, which fit in this
# many bytes in any script.
_LONGEST_FILE = 1024
_LOCAL_PIPE_PREFIX = "\\\\.\\pipe\\"
_NOT_IN_A_NAME = re.compile(r"[\\/\x00-\x1f\x7f-\x9f]")


def personal_pipe(local_app_data: str | None, user_profile: str | None) -> str | None:
    """The pipe named in the personal site's home, which is ``anet\\site``
    under ``local_app_data``, or ``.anet`` under ``user_profile`` where only
    that one exists; ``None`` when no service has started there."""
    current = _under(local_app_data, "anet", "site")
    older = _under(user_profile, ".anet")
    if older is not None and os.path.isdir(older) and not (current and os.path.isdir(current)):
        return _read_pipe_name(older)
    return None if current is None else _read_pipe_name(current)


def _under(folder: str | None, *parts: str) -> str | None:
    if not folder or not os.path.isabs(folder):
        return None
    # Before Python 3.13 `isabs` accepts `\\data`, which is on whichever
    # drive the program happens to use.
    if sys.platform == "win32" and not os.path.splitdrive(folder)[0]:
        return None
    return os.path.join(folder, *parts)


def _read_pipe_name(site_home: str) -> str | None:
    path = os.path.join(site_home, PIPE_NAME_FILE)
    try:
        with open(path, "rb") as file:
            contents = file.read(_LONGEST_FILE + 1)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise _refusal(path, error.strerror or str(error)) from error
    if len(contents) > _LONGEST_FILE:
        raise _refusal(path, "it is longer than a pipe's name can be")
    try:
        name = contents.decode("utf-8")
    except UnicodeDecodeError as error:
        raise _refusal(path, "it is not UTF-8") from error
    if not name.lower().startswith(_LOCAL_PIPE_PREFIX):
        raise _refusal(path, f"it does not name a pipe on this machine ({_LOCAL_PIPE_PREFIX}<name>)")
    own_name = name[len(_LOCAL_PIPE_PREFIX) :]
    if own_name in ("", ".", "..") or _NOT_IN_A_NAME.search(own_name):
        raise _refusal(path, f"what follows {_LOCAL_PIPE_PREFIX} is not a pipe's name")
    return name


def _refusal(path: str, reason: str) -> AntinetError:
    return AntinetError(None, None, f"could not read the name of the personal site's pipe from {path}: {reason}")

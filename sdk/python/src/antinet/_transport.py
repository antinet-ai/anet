"""The socket or named pipe under httpx (specs/0055, PY-1, PY-2, PY-10).

Each client holds one connection that never expires while idle, because the
service binds a person's session to the connection that logged in. The
transport also owns the credentials: it strips whatever ``Authorization`` or
``x-api-key`` a caller such as the OpenAI SDK adds, and sends the logged-in
person's token, or nothing, so the service knows a program by its account.
When that connection closes, the session ends with it: the next connection
drops the token and its request fails as ``session_ended`` (specs/0144,
LCF-17), rather than carry a dead token or run as the program.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import httpcore
import httpx

from ._errors import AntinetError
from ._personal_pipe import personal_pipe

UNIX_SOCKET = "/var/run/anet/anet.sock"
WINDOWS_PIPE = r"\\.\pipe\anet"
BASE_URL = "http://anet"
# The OpenAI SDK insists on a key; this one never leaves the process,
# because the transport removes it from every request.
PLACEHOLDER_KEY = "anet"

_ONE_PINNED_CONNECTION = httpx.Limits(
    max_connections=1, max_keepalive_connections=1, keepalive_expiry=None
)


PERSONAL_SOCKET = "anet.sock"
# Where personal sites lived before specs/0151.
OLDER_SITE_FOLDER = ".anet"


def resolve_socket(socket: str | None) -> str:
    """``socket``, else ``$ANET_SOCKET``, else the personal site's socket
    or pipe where its default home has one, else the platform's default
    (specs/0151, QIN-4, QIN-9)."""
    if socket:
        return socket
    from_environment = os.environ.get("ANET_SOCKET")
    if from_environment:
        return from_environment
    if sys.platform == "win32":
        pipe = personal_pipe(os.environ.get("LOCALAPPDATA"), os.environ.get("USERPROFILE"))
        return pipe if pipe is not None else WINDOWS_PIPE
    personal = _personal_socket()
    return personal if personal is not None else UNIX_SOCKET


def _personal_socket() -> str | None:
    account_home = _account_home()
    if account_home is None:
        return None
    socket = os.path.join(default_site_home(account_home), PERSONAL_SOCKET)
    return socket if os.path.exists(socket) else None


def _account_home() -> str | None:
    """``$HOME``, else the account's entry in the password database; ``None``
    when the account has neither."""
    from_environment = os.environ.get("HOME")
    if from_environment:
        return from_environment
    import pwd

    try:
        entry = pwd.getpwuid(os.getuid())
    except KeyError:
        return None
    return entry.pw_dir or None


def default_site_home(account_home: str) -> str:
    """Where a personal site lives when nothing names it (specs/0151, QIN-1,
    QIN-2): ``anet/site`` in the platform's folder for program data, unless
    only an older ``~/.anet`` holds a site."""
    current = os.path.join(_platform_data_folder(account_home), "anet", "site")
    older = os.path.join(account_home, OLDER_SITE_FOLDER)
    if not os.path.isdir(current) and os.path.isdir(older):
        return older
    return current


def _platform_data_folder(account_home: str) -> str:
    if sys.platform == "darwin":
        return os.path.join(account_home, "Library", "Application Support")
    return _xdg_data_folder(os.environ.get("XDG_DATA_HOME"), account_home)


def _xdg_data_folder(variable: str | None, account_home: str) -> str:
    """``$XDG_DATA_HOME`` when it is absolute, else ``~/.local/share``, as the
    XDG Base Directory Specification says."""
    if variable and os.path.isabs(variable):
        return variable
    return os.path.join(account_home, ".local", "share")


SESSION_ENDED = "session_ended"


@dataclass
class Credentials:
    """The token of the person logged in on this client's connection."""

    token: str | None = None

    def end_session_for_new_connection(self) -> None:
        """Called as a connection opens: a token belongs to an earlier one,
        whose close ended the person's session, so it is dropped and the
        request that asked for the connection is refused."""
        if self.token is None:
            return
        self.token = None
        raise AntinetError(
            None,
            SESSION_ENDED,
            "the connection that held the logged-in session closed, and the session ended with it; log in again",
        )


class _SessionBackend(httpcore.NetworkBackend):
    def __init__(self, inner: httpcore.NetworkBackend, credentials: Credentials) -> None:
        self._inner = inner
        self._credentials = credentials

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self._credentials.end_session_for_new_connection()
        return self._inner.connect_tcp(
            host, port, timeout=timeout, local_address=local_address, socket_options=socket_options
        )

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        self._credentials.end_session_for_new_connection()
        return self._inner.connect_unix_socket(path, timeout=timeout, socket_options=socket_options)

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


class _AsyncSessionBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, inner: httpcore.AsyncNetworkBackend, credentials: Credentials) -> None:
        self._inner = inner
        self._credentials = credentials

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self._credentials.end_session_for_new_connection()
        return await self._inner.connect_tcp(
            host, port, timeout=timeout, local_address=local_address, socket_options=socket_options
        )

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        self._credentials.end_session_for_new_connection()
        return await self._inner.connect_unix_socket(path, timeout=timeout, socket_options=socket_options)

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def _authorise(request: httpx.Request, credentials: Credentials) -> None:
    request.headers.pop("authorization", None)
    request.headers.pop("x-api-key", None)
    if credentials.token is not None:
        request.headers["authorization"] = f"Bearer {credentials.token}"


class _CredentialTransport(httpx.BaseTransport):
    def __init__(self, inner: httpx.BaseTransport, credentials: Credentials) -> None:
        self._inner = inner
        self._credentials = credentials

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        _authorise(request, self._credentials)
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


class _AsyncCredentialTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport, credentials: Credentials) -> None:
        self._inner = inner
        self._credentials = credentials

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        _authorise(request, self._credentials)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def sync_transport(path: str, credentials: Credentials) -> httpx.BaseTransport:
    if sys.platform == "win32":
        from ._pipe import _PipeBackend

        inner: httpcore.NetworkBackend = _PipeBackend(path)
        uds = None
    else:
        inner = httpcore.SyncBackend()
        uds = path
    transport = httpx.HTTPTransport(limits=_ONE_PINNED_CONNECTION)
    # httpx 0.28 builds its pool without a way to pass a backend; the pool is
    # replaced with one of the same limits whose backend sees each new connection.
    transport._pool = httpcore.ConnectionPool(
        max_connections=_ONE_PINNED_CONNECTION.max_connections,
        max_keepalive_connections=_ONE_PINNED_CONNECTION.max_keepalive_connections,
        keepalive_expiry=_ONE_PINNED_CONNECTION.keepalive_expiry,
        uds=uds,
        network_backend=_SessionBackend(inner, credentials),
    )
    return _CredentialTransport(transport, credentials)


def async_transport(path: str, credentials: Credentials) -> httpx.AsyncBaseTransport:
    if sys.platform == "win32":
        from ._pipe import _AsyncPipeBackend

        inner: httpcore.AsyncNetworkBackend = _AsyncPipeBackend(path)
        uds = None
    else:
        inner = httpcore.AnyIOBackend()
        uds = path
    transport = httpx.AsyncHTTPTransport(limits=_ONE_PINNED_CONNECTION)
    transport._pool = httpcore.AsyncConnectionPool(
        max_connections=_ONE_PINNED_CONNECTION.max_connections,
        max_keepalive_connections=_ONE_PINNED_CONNECTION.max_keepalive_connections,
        keepalive_expiry=_ONE_PINNED_CONNECTION.keepalive_expiry,
        uds=uds,
        network_backend=_AsyncSessionBackend(inner, credentials),
    )
    return _AsyncCredentialTransport(transport, credentials)

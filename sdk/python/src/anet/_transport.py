"""The socket or named pipe under httpx (specs/0055, PY-1, PY-2, PY-10).

Each client holds one connection that never expires while idle, because the
service binds a person's session to the connection that logged in. The
transport also owns the credentials: it strips whatever ``Authorization`` or
``x-api-key`` a caller such as the OpenAI SDK adds, and sends the logged-in
person's token, or nothing, so the service knows a program by its account.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import httpx

UNIX_SOCKET = "/var/run/anet/anet.sock"
WINDOWS_PIPE = r"\\.\pipe\anet"
BASE_URL = "http://anet"
# The OpenAI SDK insists on a key; this one never leaves the process,
# because the transport removes it from every request.
PLACEHOLDER_KEY = "anet"

_ONE_PINNED_CONNECTION = httpx.Limits(
    max_connections=1, max_keepalive_connections=1, keepalive_expiry=None
)


def resolve_socket(socket: str | None) -> str:
    """``socket``, else ``$ANET_SOCKET``, else the platform's default."""
    if socket:
        return socket
    from_environment = os.environ.get("ANET_SOCKET")
    if from_environment:
        return from_environment
    return WINDOWS_PIPE if sys.platform == "win32" else UNIX_SOCKET


@dataclass
class Credentials:
    """The token of the person logged in on this client's connection."""

    token: str | None = None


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
        from ._pipe import sync_pipe_transport

        inner = sync_pipe_transport(path, _ONE_PINNED_CONNECTION)
    else:
        inner = httpx.HTTPTransport(uds=path, limits=_ONE_PINNED_CONNECTION)
    return _CredentialTransport(inner, credentials)


def async_transport(path: str, credentials: Credentials) -> httpx.AsyncBaseTransport:
    if sys.platform == "win32":
        from ._pipe import async_pipe_transport

        inner = async_pipe_transport(path, _ONE_PINNED_CONNECTION)
    else:
        inner = httpx.AsyncHTTPTransport(uds=path, limits=_ONE_PINNED_CONNECTION)
    return _AsyncCredentialTransport(inner, credentials)

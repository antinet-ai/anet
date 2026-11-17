"""The service's named pipe on Windows, through httpcore's network-backend
interface (specs/0055, PY-10).

httpx has no transport for a named pipe, but its connection pool takes any
backend whose streams read and write bytes. A pipe opens as a file; when
every instance is busy, ``WaitNamedPipe`` waits for one to free up. Pipe
reads have no timeout of their own: the service's bounds end every request.
"""

from __future__ import annotations

import asyncio
import time
import typing

import httpcore
import httpx

ERROR_PIPE_BUSY = 231
_BUSY_WAIT_MILLISECONDS = 10_000


def _open_pipe(path: str) -> typing.BinaryIO:
    """Opens the pipe with ``CreateFile``, since ``open`` reports a busy pipe
    as ``EINVAL`` without its Windows error. Another client can take the
    instance ``WaitNamedPipe`` reported free, so the wait is repeated until
    the deadline."""
    import msvcrt
    import os

    import _winapi  # type: ignore[import-not-found]

    deadline = time.monotonic() + _BUSY_WAIT_MILLISECONDS / 1000
    while True:
        try:
            handle = _winapi.CreateFile(
                path,
                _winapi.GENERIC_READ | _winapi.GENERIC_WRITE,
                0,
                _winapi.NULL,
                _winapi.OPEN_EXISTING,
                0,
                _winapi.NULL,
            )
            break
        except OSError as error:
            left = deadline - time.monotonic()
            if getattr(error, "winerror", None) != ERROR_PIPE_BUSY or left <= 0:
                # A connect error, as httpcore's own backends raise, so the
                # client names the pipe it could not reach.
                raise httpcore.ConnectError(f"{path}: {error.strerror}") from error
        try:
            _winapi.WaitNamedPipe(path, max(1, int(left * 1000)))
        except OSError as error:
            # The wait timed out, or the instance went before the wait began.
            if time.monotonic() >= deadline:
                raise httpcore.ConnectError(f"{path} stayed busy") from error
    descriptor = msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
    return os.fdopen(descriptor, "r+b", buffering=0)


class _PipeStream(httpcore.NetworkStream):
    def __init__(self, pipe: typing.BinaryIO) -> None:
        self._pipe = pipe

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        try:
            data = self._pipe.read(max_bytes)
        except BrokenPipeError:
            # The service closed its end; to HTTP that is the end of the stream.
            return b""
        if data is None:
            raise OSError("the pipe returned no bytes from a blocking read")
        return data

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        view = memoryview(buffer)
        while view:
            written = self._pipe.write(view)
            if written is None:
                raise OSError("the pipe accepted no bytes")
            view = view[written:]

    def close(self) -> None:
        self._pipe.close()

    def get_extra_info(self, info: str) -> typing.Any:
        return None


class _PipeBackend(httpcore.NetworkBackend):
    def __init__(self, path: str) -> None:
        self._path = path

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        return _PipeStream(_open_pipe(self._path))

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise httpcore.ConnectError("the service is reached through its named pipe")

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class _AsyncPipeStream(httpcore.AsyncNetworkStream):
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return await self._reader.read(max_bytes)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._writer.write(buffer)
        await self._writer.drain()

    async def aclose(self) -> None:
        self._writer.close()
        await self._writer.wait_closed()

    def get_extra_info(self, info: str) -> typing.Any:
        return None


class _AsyncPipeBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, path: str) -> None:
        self._path = path

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        loop = asyncio.get_running_loop()
        for attempt in range(2):
            reader = asyncio.StreamReader(loop=loop)
            protocol = asyncio.StreamReaderProtocol(reader, loop=loop)
            try:
                transport, _ = await loop.create_pipe_connection(  # type: ignore[attr-defined]
                    lambda: protocol, self._path
                )
            except OSError as error:
                if attempt or getattr(error, "winerror", None) != ERROR_PIPE_BUSY:
                    raise httpcore.ConnectError(f"{self._path}: {error.strerror}") from error
                import _winapi  # type: ignore[import-not-found]

                await loop.run_in_executor(
                    None, _winapi.WaitNamedPipe, self._path, _BUSY_WAIT_MILLISECONDS
                )
                continue
            return _AsyncPipeStream(reader, asyncio.StreamWriter(transport, protocol, reader, loop))
        raise httpcore.ConnectError(f"{self._path} stayed busy")

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise httpcore.ConnectError("the service is reached through its named pipe")

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


def sync_pipe_transport(path: str, limits: httpx.Limits) -> httpx.HTTPTransport:
    transport = httpx.HTTPTransport(limits=limits)
    # httpx 0.28 builds its pool without a way to pass a backend; the pool is
    # replaced with one of the same limits over the pipe.
    transport._pool = httpcore.ConnectionPool(
        max_connections=limits.max_connections,
        max_keepalive_connections=limits.max_keepalive_connections,
        keepalive_expiry=limits.keepalive_expiry,
        network_backend=_PipeBackend(path),
    )
    return transport


def async_pipe_transport(path: str, limits: httpx.Limits) -> httpx.AsyncHTTPTransport:
    transport = httpx.AsyncHTTPTransport(limits=limits)
    transport._pool = httpcore.AsyncConnectionPool(
        max_connections=limits.max_connections,
        max_keepalive_connections=limits.max_keepalive_connections,
        keepalive_expiry=limits.keepalive_expiry,
        network_backend=_AsyncPipeBackend(path),
    )
    return transport

"""Many clients at once (specs/0055, PY-10): the service keeps one free pipe
instance on Windows, so clients that connect together find every instance
busy and must wait for the next one. Each client opens a connection of its
own; every call must succeed, sync and async. On Unix the same calls run
over the socket, where nothing is busy."""

import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

import antinet

CLIENTS = 24


@pytest.fixture
def busy_waits(monkeypatch):
    """Counts the waits for a free pipe instance, so the test shows the
    busy path ran; empty on Unix."""
    waits = []
    if sys.platform == "win32":
        import _winapi

        wait = _winapi.WaitNamedPipe

        def counted(path, milliseconds):
            waits.append(path)
            return wait(path, milliseconds)

        monkeypatch.setattr(_winapi, "WaitNamedPipe", counted)
    return waits


def status_from_a_client_of_its_own(_: int) -> dict:
    with antinet.connect() as client:
        return client.status()


def test_clients_that_find_every_instance_busy_wait_for_one(busy_waits):
    with ThreadPoolExecutor(max_workers=CLIENTS) as pool:
        answers = list(pool.map(status_from_a_client_of_its_own, range(CLIENTS)))
    assert len(answers) == CLIENTS
    assert all(answers)
    if sys.platform == "win32":
        assert busy_waits, "no client found the pipe busy; the test did not reach PY-10's wait"


def test_async_clients_that_find_every_instance_busy_wait_for_one():
    async def one() -> dict:
        async with antinet.connect_async() as client:
            return await client.status()

    async def together() -> list:
        return await asyncio.gather(*(one() for _ in range(CLIENTS)))

    # asyncio's own pipe connect retries a busy pipe (`connect_pipe` in
    # `asyncio/windows_events.py`), so the client's wait is a fallback here.
    answers = asyncio.run(together())
    assert len(answers) == CLIENTS
    assert all(answers)

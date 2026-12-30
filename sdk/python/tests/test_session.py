"""A logged-in session lives on one connection (specs/0144, LCF-17): when the
service closes that connection, the client drops the token instead of
sending it on the next connection, and ``logout`` forgets the token whatever
the service answers. The service is stood in for by a socket that answers
what each test scripts."""

import asyncio
import json
import os
import socket
import sys
import tempfile
import threading

import pytest

import antinet

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in service listens on a Unix socket")


class ScriptedService:
    """Answers each request with the next scripted (status, body, close)
    and records each request's head, per connection."""

    def __init__(self, answers):
        self._answers = list(answers)
        self.connections: list[list[str]] = []
        self.connection_closed = threading.Event()
        folder = tempfile.mkdtemp(prefix="anet")
        self.path = os.path.join(folder, "s.sock")
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(self.path)
        self._listener.listen()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        while self._answers:
            connection, _ = self._listener.accept()
            heads: list[str] = []
            self.connections.append(heads)
            with connection:
                while self._answers:
                    head = self._read_request(connection)
                    if head is None:
                        break
                    heads.append(head)
                    status, body, close = self._answers.pop(0)
                    payload = json.dumps(body).encode() if body is not None else b""
                    connection.sendall(
                        f"HTTP/1.1 {status} X\r\ncontent-type: application/json\r\n"
                        f"content-length: {len(payload)}\r\n\r\n".encode()
                        + payload
                    )
                    if close:
                        break
            self.connection_closed.set()

    @staticmethod
    def _read_request(connection):
        received = b""
        while b"\r\n\r\n" not in received:
            chunk = connection.recv(4096)
            if not chunk:
                return None
            received += chunk
        head, _, body = received.partition(b"\r\n\r\n")
        text = head.decode().lower()
        length = next(
            (int(line.split(":", 1)[1]) for line in text.split("\r\n") if line.startswith("content-length:")),
            0,
        )
        while len(body) < length:
            body += connection.recv(4096)
        return text


def test_a_reconnect_drops_the_token_and_refuses_the_request_that_needed_it():
    service = ScriptedService(
        [
            (200, {"token": "abc"}, True),
            (200, {"status": "ok"}, False),
        ]
    )
    with antinet.connect(service.path) as client:
        client.login("ana", "password")
        # The service's close reaches the client before its next request.
        assert service.connection_closed.wait(timeout=5)
        with pytest.raises(antinet.AntinetError) as refused:
            client.status()
        assert refused.value.code == "session_ended"
        assert client.status() == {"status": "ok"}
    assert len(service.connections) == 2
    assert "authorization: bearer abc" not in service.connections[1][0]
    assert "authorization" not in service.connections[1][0]


def test_an_async_reconnect_drops_the_token():
    service = ScriptedService(
        [
            (200, {"token": "abc"}, True),
            (200, {"status": "ok"}, False),
        ]
    )

    async def run():
        async with antinet.connect_async(service.path) as client:
            await client.login("ana", "password")
            # The service's close reaches the client before its next request.
            assert service.connection_closed.wait(timeout=5)
            with pytest.raises(antinet.AntinetError) as refused:
                await client.status()
            assert refused.value.code == "session_ended"
            assert await client.status() == {"status": "ok"}

    asyncio.run(run())
    assert "authorization" not in service.connections[1][0]


def test_a_refused_logout_still_forgets_the_token():
    ended = {"error": {"message": "the session has ended", "type": "session_ended", "code": 401}}
    service = ScriptedService(
        [
            (200, {"token": "abc"}, False),
            (401, ended, False),
            (200, {"status": "ok"}, False),
        ]
    )
    with antinet.connect(service.path) as client:
        client.login("ana", "password")
        with pytest.raises(antinet.AntinetError) as refused:
            client.logout()
        assert refused.value.code == "session_ended"
        assert client.status() == {"status": "ok"}
    assert "authorization: bearer abc" in service.connections[0][1]
    assert "authorization" not in service.connections[0][2]

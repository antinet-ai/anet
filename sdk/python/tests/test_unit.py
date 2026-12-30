"""The parts of the SDK that need no service (specs/0055, PY-1, PY-5, PY-7,
PY-8; specs/0149, RRK-15; specs/0151, QIN-4, QIN-9,
QIN-10): the error shapes, as the
service's own tests record them, the action checks, the question builders,
the rerank request and answer, and where the socket is found."""

import os
import sys
from pathlib import Path

import httpx
import pytest

import antinet
from antinet import _routes as routes
from antinet._errors import error_from_response
from antinet._personal_pipe import personal_pipe
from antinet._transport import Credentials, _authorise, _xdg_data_folder, resolve_socket


def response(status: int, body) -> httpx.Response:
    return httpx.Response(status, json=body)


def test_every_error_shape_gives_the_service_code_and_message():
    openai_family = error_from_response(
        response(401, {"error": {"message": "no binding", "type": "unbound_peer", "code": 401}})
    )
    assert (openai_family.status, openai_family.code, openai_family.message) == (
        401,
        "unbound_peer",
        "no binding",
    )
    responses = error_from_response(
        response(
            400,
            {"error": {"message": "too long", "type": "invalid_request_error", "param": "input", "code": "bound"}},
        )
    )
    assert (responses.code, responses.message) == ("bound", "too long")
    messages = error_from_response(
        response(
            403,
            {"type": "error", "error": {"type": "permission_error", "message": "refused", "code": "refused"}},
        )
    )
    assert (messages.status, messages.code) == (403, "refused")
    typed = error_from_response(response(409, {"error": "largha:v1 is not loaded", "code": "MODEL_NOT_LOADED"}))
    assert (typed.code, typed.message) == ("MODEL_NOT_LOADED", "largha:v1 is not loaded")
    plain = error_from_response(httpx.Response(502, text="bad gateway"))
    assert (plain.status, plain.code, plain.message) == (502, None, "bad gateway")


def test_actions_are_checked_before_anything_is_sent():
    with pytest.raises(ValueError, match="reassign needs the assignee"):
        routes.act("task", "id", "reassign", None, None)
    with pytest.raises(ValueError, match="confirm takes no assignee"):
        routes.act("task", "id", "confirm", "night shift", None)
    with pytest.raises(ValueError, match="action must be one of"):
        routes.act("task", "id", "approve", None, None)
    call = routes.act_typed("largha:v1", "abc", "reassign", "night shift", "check the pump")
    assert call.path == "/v1/typed/decisions/abc/actions"
    assert call.body == {
        "model": "largha:v1",
        "action": "reassign",
        "assignee": "night shift",
        "comment": "check the pump",
    }


def test_names_in_paths_are_escaped():
    assert routes.load_typed("largha:v1").path == "/v1/typed/models/largha%3Av1/load"
    assert routes.decide("a/b", {}).path == "/v1/tasks/a%2Fb/decisions"


def test_questions_are_built_as_the_service_reads_them():
    assert antinet.choice({"refund": "Wants money back"}, instructions="What is wanted?") == {
        "type": "choice",
        "criteria": {"refund": "Wants money back"},
        "instructions": "What is wanted?",
    }
    assert antinet.score(["calm", "angry"]) == {"type": "score", "criteria": ["calm", "angry"]}
    assert antinet.yes_or_no(instructions="Urgent?") == {"type": "noul", "instructions": "Urgent?"}
    assert antinet.yes_or_no(true="it is", false="it is not")["criteria"] == {
        "true": "it is",
        "false": "it is not",
    }
    with pytest.raises(ValueError, match="both answers"):
        antinet.yes_or_no(true="it is")


def test_a_rerank_request_sends_what_was_set_and_reads_the_answer():
    plain = routes.rerank("seal", ["a"], None, None, False, None, True)
    assert (plain.method, plain.path) == ("POST", "/v1/rerank")
    assert plain.body == {"query": "seal", "documents": ["a"], "return_documents": False, "truncate": True}
    full = routes.rerank("seal", ["a"], "bge", 3, True, 128, False)
    assert full.body == {
        "model": "bge",
        "query": "seal",
        "documents": ["a"],
        "top_n": 3,
        "return_documents": True,
        "max_tokens_per_doc": 128,
        "truncate": False,
    }

    answer = plain.answer(
        response(
            200,
            {
                "object": "list",
                "model": "bge",
                "results": [
                    {"index": 1, "relevance_score": 0.9, "truncated": False, "document": {"text": "b"}},
                    {"index": 0, "relevance_score": 0.1, "truncated": True},
                ],
                "usage": {"prompt_tokens": 20, "total_tokens": 20, "truncated_documents": 1},
            },
        )
    )
    assert answer == antinet.Reranked(
        model="bge",
        results=[
            antinet.RerankResult(index=1, relevance_score=0.9, truncated=False, document="b"),
            antinet.RerankResult(index=0, relevance_score=0.1, truncated=True, document=None),
        ],
        usage=antinet.RerankUsage(prompt_tokens=20, total_tokens=20, truncated_documents=1),
    )

    with pytest.raises(antinet.AntinetError) as refused:
        plain.answer(
            response(
                400,
                {"error": {"message": "document 0 is too long", "type": "invalid_request_error", "code": 400}},
            )
        )
    assert (refused.value.status, refused.value.code) == (400, "invalid_request_error")
    with pytest.raises(KeyError, match="truncated"):
        plain.answer(
            response(
                200,
                {
                    "model": "bge",
                    "results": [{"index": 0, "relevance_score": 0.1}],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1, "truncated_documents": 0},
                },
            )
        )


def personal_site_home(account_home: Path, monkeypatch) -> Path:
    """The default site home under ``account_home`` on this platform, with
    ``$XDG_DATA_HOME`` set inside it where the platform reads it."""
    if sys.platform == "darwin":
        return account_home / "Library" / "Application Support" / "anet" / "site"
    monkeypatch.setenv("XDG_DATA_HOME", str(account_home / "data"))
    return account_home / "data" / "anet" / "site"


def test_the_socket_is_the_argument_then_the_variable_then_the_default(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    personal_site_home(tmp_path, monkeypatch)
    monkeypatch.setenv("ANET_SOCKET", "/run/from-variable.sock")
    assert resolve_socket("/run/given.sock") == "/run/given.sock"
    assert resolve_socket(None) == "/run/from-variable.sock"
    monkeypatch.delenv("ANET_SOCKET")
    default = r"\\.\pipe\anet" if sys.platform == "win32" else "/var/run/anet/anet.sock"
    assert resolve_socket(None) == default


@pytest.mark.skipif(sys.platform == "win32", reason="a pipe is in no folder; its tests are below")
def test_a_personal_sites_socket_comes_after_the_argument_and_the_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("ANET_SOCKET", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    site_home = personal_site_home(tmp_path, monkeypatch)

    older_site = tmp_path / ".anet"
    older_site.mkdir()
    (older_site / "anet.sock").touch()
    assert resolve_socket(None) == str(older_site / "anet.sock")

    site_home.mkdir(parents=True)
    assert resolve_socket(None) == "/var/run/anet/anet.sock"
    (site_home / "anet.sock").touch()
    assert resolve_socket(None) == str(site_home / "anet.sock")

    assert resolve_socket("/run/given.sock") == "/run/given.sock"
    monkeypatch.setenv("ANET_SOCKET", "/run/from-variable.sock")
    assert resolve_socket(None) == "/run/from-variable.sock"


@pytest.mark.skipif(sys.platform == "win32", reason="the XDG folders are read only on Linux and other Unix")
def test_the_xdg_variable_counts_only_when_absolute():
    assert _xdg_data_folder("/data", "/home/person") == "/data"
    assert _xdg_data_folder("relative", "/home/person") == os.path.join("/home/person", ".local", "share")
    assert _xdg_data_folder(None, "/home/person") == os.path.join("/home/person", ".local", "share")


def test_a_personal_sites_pipe_is_named_by_the_file_in_its_home(tmp_path):
    data, profile = tmp_path / "local", tmp_path / "person"
    older_site, site = profile / ".anet", data / "anet" / "site"
    assert personal_pipe(str(data), str(profile)) is None
    assert personal_pipe(None, None) is None
    assert personal_pipe("relative", "relative") is None

    older_site.mkdir(parents=True)
    (older_site / "antinet.pipe").write_bytes(rb"\\.\pipe\anet-older")
    assert personal_pipe(str(data), str(profile)) == r"\\.\pipe\anet-older"
    assert personal_pipe(None, str(profile)) == r"\\.\pipe\anet-older"

    site.mkdir(parents=True)
    assert personal_pipe(str(data), str(profile)) is None
    (site / "antinet.pipe").write_bytes(rb"\\.\PIPE\anet-S-1-5-21-7")
    assert personal_pipe(str(data), str(profile)) == r"\\.\PIPE\anet-S-1-5-21-7"


@pytest.mark.parametrize(
    "contents",
    [
        b"",
        b"anet",
        b"\\\\server\\pipe\\anet",
        b"\\\\.\\pipe\\",
        b"\\\\.\\pipe\\..",
        b"\\\\.\\pipe\\..\\UNC\\server\\pipe\\anet",
        b"\\\\.\\pipe\\a/../b",
        b"\\\\.\\pipe\\anet\n",
        b"\\\\.\\pipe\\\xff",
        b"\xef\xbb\xbf\\\\.\\pipe\\anet",
        b"\\\\.\\pipe\\" + b"a" * 1024,
    ],
)
def test_a_file_that_names_no_local_pipe_is_an_error_naming_it(tmp_path, contents):
    site = tmp_path / "anet" / "site"
    site.mkdir(parents=True)
    (site / "antinet.pipe").write_bytes(contents)
    with pytest.raises(antinet.AntinetError, match="antinet.pipe"):
        personal_pipe(str(tmp_path), None)


def test_the_transport_sends_only_the_logged_in_persons_token():
    credentials = Credentials()
    request = httpx.Request(
        "GET", "http://anet/v1/models", headers={"authorization": "Bearer anet", "x-api-key": "anet"}
    )
    _authorise(request, credentials)
    assert "authorization" not in request.headers and "x-api-key" not in request.headers
    credentials.token = "abc"
    _authorise(request, credentials)
    assert request.headers["authorization"] == "Bearer abc"


def test_a_missing_socket_is_an_antinet_error_naming_it(tmp_path):
    missing = str(tmp_path / "missing.sock")
    with antinet.connect(missing) as client, pytest.raises(antinet.AntinetError, match="could not reach the service at"):
        client.status()

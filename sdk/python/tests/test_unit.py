"""The parts of the SDK that need no service (specs/0055, PY-1, PY-5, PY-7,
PY-8): the error shapes, as the service's own tests record them, the action
checks, the question builders and where the socket is found."""

import sys

import httpx
import pytest

import anet
from anet import _routes as routes
from anet._errors import error_from_response
from anet._transport import Credentials, _authorise, resolve_socket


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
    assert anet.choice({"refund": "Wants money back"}, instructions="What is wanted?") == {
        "type": "choice",
        "criteria": {"refund": "Wants money back"},
        "instructions": "What is wanted?",
    }
    assert anet.score(["calm", "angry"]) == {"type": "score", "criteria": ["calm", "angry"]}
    assert anet.yes_or_no(instructions="Urgent?") == {"type": "noul", "instructions": "Urgent?"}
    assert anet.yes_or_no(true="it is", false="it is not")["criteria"] == {
        "true": "it is",
        "false": "it is not",
    }
    with pytest.raises(ValueError, match="both answers"):
        anet.yes_or_no(true="it is")


def test_the_socket_is_the_argument_then_the_variable_then_the_default(monkeypatch):
    monkeypatch.setenv("ANET_SOCKET", "/run/from-variable.sock")
    assert resolve_socket("/run/given.sock") == "/run/given.sock"
    assert resolve_socket(None) == "/run/from-variable.sock"
    monkeypatch.delenv("ANET_SOCKET")
    default = r"\\.\pipe\anet" if sys.platform == "win32" else "/var/run/anet/anet.sock"
    assert resolve_socket(None) == default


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


def test_a_missing_socket_is_an_anet_error_naming_it(tmp_path):
    missing = str(tmp_path / "missing.sock")
    with anet.connect(missing) as client, pytest.raises(anet.AnetError, match="could not reach the service at"):
        client.status()

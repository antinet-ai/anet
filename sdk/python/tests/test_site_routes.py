"""The routes that set a site up, without a service (specs/0179, SDR-1 to
SDR-9): what each sends, how an empty answer is read, and that a refusal
carries the service's words and none of the request's."""

import httpx
import pytest

from antinet import _routes as routes
from antinet._errors import AntinetError

LIMITS = {"context_tokens": 8192, "max_response_tokens": 1024, "max_messages": 64, "max_tools": 8}
UNIX_ACCOUNT = {"os": "unix", "uid": 1000}


@pytest.mark.parametrize(
    ("call", "method", "path", "body"),
    [
        (routes.remove_model("qwen3"), "DELETE", "/v1/models/qwen3", None),
        (
            routes.unload_idle_model("qwen3"),
            "POST",
            "/v1/models/unload",
            {"model": "qwen3", "only_when_idle": True},
        ),
        (routes.judge_model_context("qwen3", 8192), "GET", "/v1/models/qwen3/limits/8192", None),
        (routes.set_model_limits("qwen3", 8192, 1024, 64, 8), "PUT", "/v1/models/qwen3/limits", LIMITS),
        (routes.reset_model_limits("qwen3"), "DELETE", "/v1/models/qwen3/limits", None),
        (routes.connections(), "GET", "/v1/connections", None),
        (
            routes.connect_path("notes", "/home/sam/notes", None),
            "PUT",
            "/v1/connections/notes",
            {"path": "/home/sam/notes"},
        ),
        (
            routes.connect_path("notes", "/home/sam/notes", "everyone"),
            "PUT",
            "/v1/connections/notes",
            {"path": "/home/sam/notes", "users": "everyone"},
        ),
        (
            routes.connect_program("calendar", ["/usr/bin/calendar", "--serve"], None, ["sam"]),
            "PUT",
            "/v1/connections/calendar",
            {"command": ["/usr/bin/calendar", "--serve"], "users": ["sam"]},
        ),
        (
            routes.connect_program("calendar", ["/usr/bin/calendar"], ["/home/sam/diary"], None),
            "PUT",
            "/v1/connections/calendar",
            {"command": ["/usr/bin/calendar"], "reads": ["/home/sam/diary"]},
        ),
        (routes.connected_program("calendar"), "GET", "/v1/connections/calendar/program", None),
        (
            routes.approve_connection("calendar", "ab12"),
            "POST",
            "/v1/connections/calendar/approve",
            {"fingerprint": "ab12"},
        ),
        (routes.remove_connection("notes"), "DELETE", "/v1/connections/notes", None),
        (routes.people(), "GET", "/v1/people", None),
        (
            routes.add_person("sam", "a long password", ["operator"]),
            "POST",
            "/v1/people",
            {"name": "sam", "password": "a long password", "roles": ["operator"]},
        ),
        (routes.set_person_roles("sam", ["engineer"]), "PUT", "/v1/people/sam/roles", {"roles": ["engineer"]}),
        (routes.remove_person("sam"), "DELETE", "/v1/people/sam", None),
        (routes.programs(), "GET", "/v1/programs", None),
        (
            routes.add_program("planner", UNIX_ACCOUNT),
            "POST",
            "/v1/programs",
            {"name": "planner", "account": UNIX_ACCOUNT},
        ),
        (routes.remove_program("planner"), "DELETE", "/v1/programs/planner", None),
        (routes.open_editor_address(None, False), "PUT", "/v1/editor", {"new_key": False}),
        (routes.open_editor_address(4100, True), "PUT", "/v1/editor", {"new_key": True, "port": 4100}),
        (routes.close_editor_address(), "DELETE", "/v1/editor", None),
    ],
)
def test_each_route_sends_what_the_service_reads(call, method, path, body):
    assert (call.method, call.path, call.body) == (method, path, body)


def test_a_name_in_a_path_is_one_escaped_segment():
    escaped = "a%2Fb%20c%3F"
    assert routes.remove_connection("a/b c?").path == f"/v1/connections/{escaped}"
    assert routes.connected_program("a/b c?").path == f"/v1/connections/{escaped}/program"
    assert routes.set_person_roles("a/b c?", []).path == f"/v1/people/{escaped}/roles"
    assert routes.remove_program("a/b c?").path == f"/v1/programs/{escaped}"
    assert routes.reset_model_limits("a/b c?").path == f"/v1/models/{escaped}/limits"


@pytest.mark.parametrize("status", [201, 204])
def test_an_answer_without_a_body_is_nothing(status):
    for call in (routes.add_person("sam", "a long password", []), routes.remove_person("sam")):
        assert call.answer(httpx.Response(status)) is None


def test_a_missing_body_where_one_is_expected_is_an_error():
    with pytest.raises(ValueError, match="no body"):
        routes.remove_connection("notes").answer(httpx.Response(200))


def test_answers_are_returned_as_the_service_wrote_them():
    listed = httpx.Response(200, json={"object": "list", "data": [{"name": "sam"}]})
    assert routes.people().answer(listed) == [{"name": "sam"}]
    removed = httpx.Response(200, json={"name": "notes", "removed": True})
    assert routes.remove_connection("notes").answer(removed) == {"name": "notes", "removed": True}
    assert routes.close_editor_address().answer(httpx.Response(200, json={"closed": True})) is True
    assert routes.close_editor_address().answer(httpx.Response(200, json={"closed": False})) is False


def test_a_refusal_carries_the_services_words_and_nothing_of_the_request():
    call = routes.add_person("sam", "a long password", ["admin"])
    refused = httpx.Response(
        403, json={"error": {"message": "sam may not manage accounts", "type": "forbidden", "code": 403}}
    )
    with pytest.raises(AntinetError) as raised:
        call.answer(refused)
    error = raised.value
    assert (error.status, error.code, error.message) == (403, "forbidden", "sam may not manage accounts")
    shown = f"{error} {error!r} {error.args}"
    assert "a long password" not in shown and "roles" not in shown

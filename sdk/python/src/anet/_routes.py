"""Every route the SDK calls, once (specs/0055, Design): each function
returns a ``Call`` that the sync and the async client send the same way."""

from __future__ import annotations

import os

from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar
from urllib.parse import quote

import httpx

from ._errors import raise_for_error
from ._types import Decision, Explanation, Reranked, TypedDecision, action_body, rerank_body

T = TypeVar("T")


@dataclass(frozen=True)
class Call(Generic[T]):
    method: str
    path: str
    body: dict[str, Any] | None
    read: Callable[[Any], T]
    params: dict[str, int] | None = None

    def answer(self, response: httpx.Response) -> T:
        raise_for_error(response)
        if not response.content:
            return self.read(None)
        return self.read(response.json())


def _segment(name: str) -> str:
    return quote(name, safe="")


def _json(body: Any) -> Any:
    if body is None:
        raise ValueError("the service answered with no body where one was expected")
    return body


def _nothing(_body: Any) -> None:
    return None


def _listed(body: Any) -> list[dict[str, Any]]:
    return body["data"]


def login(name: str, password: str) -> Call[str]:
    return Call("POST", "/v1/login", {"name": name, "password": password}, lambda body: body["token"])


def logout() -> Call[None]:
    return Call("POST", "/v1/logout", None, _nothing)


def models() -> Call[list[dict[str, Any]]]:
    return Call("GET", "/v1/models", None, _listed)


def load_model(name: str) -> Call[dict[str, Any]]:
    return Call("POST", "/v1/models/load", {"model": name}, _json)


def unload_model(name: str) -> Call[dict[str, Any]]:
    return Call("POST", "/v1/models/unload", {"model": name}, _json)


def unload_idle_model(name: str) -> Call[dict[str, Any]]:
    return Call("POST", "/v1/models/unload", {"model": name, "only_when_idle": True}, _json)


def remove_model(name: str) -> Call[dict[str, Any]]:
    return Call("DELETE", f"/v1/models/{_segment(name)}", None, _json)


def judge_model_context(name: str, context_tokens: int) -> Call[dict[str, Any]]:
    return Call("GET", f"/v1/models/{_segment(name)}/limits/{int(context_tokens)}", None, _json)


def set_model_limits(
    name: str, context_tokens: int, max_response_tokens: int, max_messages: int, max_tools: int
) -> Call[dict[str, Any]]:
    limits = {
        "context_tokens": context_tokens,
        "max_response_tokens": max_response_tokens,
        "max_messages": max_messages,
        "max_tools": max_tools,
    }
    return Call("PUT", f"/v1/models/{_segment(name)}/limits", limits, _json)


def reset_model_limits(name: str) -> Call[dict[str, Any]]:
    return Call("DELETE", f"/v1/models/{_segment(name)}/limits", None, _json)


def status() -> Call[dict[str, Any]]:
    return Call("GET", "/v1/status", None, _json)


def tasks() -> Call[list[dict[str, Any]]]:
    return Call("GET", "/v1/tasks", None, _listed)


def load_task(task: str) -> Call[dict[str, Any]]:
    return Call("POST", f"/v1/tasks/{_segment(task)}/load", None, _json)


def unload_task(task: str) -> Call[dict[str, Any]]:
    return Call("POST", f"/v1/tasks/{_segment(task)}/unload", None, _json)


def decide(task: str, case: dict[str, Any]) -> Call[Decision]:
    return Call("POST", f"/v1/tasks/{_segment(task)}/decisions", {"case": case}, Decision.from_json)


def explanation(task: str, decision_id: str) -> Call[Explanation]:
    path = f"/v1/tasks/{_segment(task)}/decisions/{_segment(decision_id)}/explanation"
    return Call("GET", path, None, Explanation.from_json)


def act(
    task: str, decision_id: str, action: str, assignee: str | None, comment: str | None
) -> Call[None]:
    path = f"/v1/tasks/{_segment(task)}/decisions/{_segment(decision_id)}/actions"
    return Call("POST", path, action_body(action, assignee, comment), _nothing)


def records(from_seq: int | None, to_seq: int | None) -> Call[dict[str, Any]]:
    params = {
        name: value
        for name, value in (("from_seq", from_seq), ("to_seq", to_seq))
        if value is not None
    }
    return Call("GET", "/v1/records", None, _json, params or None)


def typed_models() -> Call[list[dict[str, Any]]]:
    return Call("GET", "/v1/typed/models", None, _listed)


def load_typed(name: str) -> Call[dict[str, Any]]:
    return Call("POST", f"/v1/typed/models/{_segment(name)}/load", None, _json)


def unload_typed(name: str) -> Call[dict[str, Any]]:
    return Call("POST", f"/v1/typed/models/{_segment(name)}/unload", None, _json)


def decide_typed(model: str, state: Any, questions: dict[str, Any]) -> Call[TypedDecision]:
    body = {"model": model, "state": state, "questions": questions}
    return Call("POST", "/v1/typed/decide", body, TypedDecision.from_json)


def act_typed(
    model: str, decision_id: str, action: str, assignee: str | None, comment: str | None
) -> Call[None]:
    body = {"model": model, **action_body(action, assignee, comment)}
    return Call("POST", f"/v1/typed/decisions/{_segment(decision_id)}/actions", body, _nothing)


def rerank(
    query: str,
    documents: list[str],
    model: str | None,
    top_n: int | None,
    return_documents: bool,
    max_tokens_per_doc: int | None,
    truncate: bool,
) -> Call[Reranked]:
    body = rerank_body(query, documents, model, top_n, return_documents, max_tokens_per_doc, truncate)
    return Call("POST", "/v1/rerank", body, Reranked.from_json)


Users = str | list[str] | None
"""Who a connection answers for: ``"everyone"``, a list of names, or ``None``
to leave it to the service (the caller alone for a new connection, the
earlier users for one that exists)."""


def _connection(name: str, wanted: dict[str, Any], users: Users) -> Call[dict[str, Any]]:
    if users is not None:
        wanted["users"] = users
    return Call("PUT", f"/v1/connections/{_segment(name)}", wanted, _json)


def connections() -> Call[list[dict[str, Any]]]:
    return Call("GET", "/v1/connections", None, _listed)


def connect_path(name: str, path: str | os.PathLike[str], users: Users) -> Call[dict[str, Any]]:
    return _connection(name, {"path": os.fspath(path)}, users)


def connect_program(
    name: str,
    command: list[str],
    reads: list[str | os.PathLike[str]] | None,
    users: Users,
) -> Call[dict[str, Any]]:
    wanted: dict[str, Any] = {"command": list(command)}
    if reads is not None:
        wanted["reads"] = [os.fspath(read) for read in reads]
    return _connection(name, wanted, users)


def connected_program(name: str) -> Call[dict[str, Any]]:
    return Call("GET", f"/v1/connections/{_segment(name)}/program", None, _json)


def approve_connection(name: str, fingerprint: str) -> Call[dict[str, Any]]:
    path = f"/v1/connections/{_segment(name)}/approve"
    return Call("POST", path, {"fingerprint": fingerprint}, _json)


def remove_connection(name: str) -> Call[dict[str, Any]]:
    return Call("DELETE", f"/v1/connections/{_segment(name)}", None, _json)


def people() -> Call[list[dict[str, Any]]]:
    return Call("GET", "/v1/people", None, _listed)


def add_person(name: str, password: str, roles: list[str]) -> Call[None]:
    person = {"name": name, "password": password, "roles": list(roles)}
    return Call("POST", "/v1/people", person, _nothing)


def set_person_roles(name: str, roles: list[str]) -> Call[None]:
    return Call("PUT", f"/v1/people/{_segment(name)}/roles", {"roles": list(roles)}, _nothing)


def remove_person(name: str) -> Call[None]:
    return Call("DELETE", f"/v1/people/{_segment(name)}", None, _nothing)


def programs() -> Call[list[dict[str, Any]]]:
    return Call("GET", "/v1/programs", None, _listed)


def add_program(name: str, account: dict[str, Any]) -> Call[None]:
    return Call("POST", "/v1/programs", {"name": name, "account": account}, _nothing)


def remove_program(name: str) -> Call[None]:
    return Call("DELETE", f"/v1/programs/{_segment(name)}", None, _nothing)


def open_editor_address(port: int | None, new_key: bool) -> Call[dict[str, Any]]:
    wanted: dict[str, Any] = {"new_key": new_key}
    if port is not None:
        wanted["port"] = port
    return Call("PUT", "/v1/editor", wanted, _json)


def close_editor_address() -> Call[bool]:
    return Call("DELETE", "/v1/editor", None, lambda body: _json(body)["closed"] is True)

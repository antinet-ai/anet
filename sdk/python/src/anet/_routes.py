"""Every route the SDK calls, once (specs/0055, Design): each function
returns a ``Call`` that the sync and the async client send the same way."""

from __future__ import annotations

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
        if response.status_code == 204:
            return self.read(None)
        return self.read(response.json())


def _segment(name: str) -> str:
    return quote(name, safe="")


def _json(body: Any) -> Any:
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

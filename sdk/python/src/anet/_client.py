"""``anet.connect()`` and ``anet.connect_async()`` (specs/0055, PY-1 to PY-5)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

import httpx

from . import _routes as routes
from ._errors import AnetError
from ._transport import (
    BASE_URL,
    PLACEHOLDER_KEY,
    Credentials,
    async_transport,
    resolve_socket,
    sync_transport,
)
from ._types import Decision, Explanation, Reranked, TypedDecision

if TYPE_CHECKING:
    import openai

T = TypeVar("T")

# Generation and blocking explanations can take minutes on the CPU floor;
# connecting to a local socket never should.
DEFAULT_TIMEOUT = httpx.Timeout(600.0, connect=10.0, pool=None)


def _openai_module() -> Any:
    try:
        import openai
    except ImportError as error:
        raise ImportError("client.openai() needs the openai extra: pip install 'anet[openai]'") from error
    return openai


def _unreachable(path: str, error: httpx.TransportError) -> AnetError:
    return AnetError(None, None, f"could not reach the service at {path}: {error}")


class Client:
    """One connection to the local service.

    Without ``login``, the service knows the caller by its operating-system
    account, which the site binds to a program. After ``login``, every
    request through this client, the OpenAI client it hands out included,
    is the person's. Requests on one client take turns on its connection;
    open more clients for parallel calls.
    """

    def __init__(self, socket: str | None = None, *, timeout: httpx.Timeout = DEFAULT_TIMEOUT):
        self.socket = resolve_socket(socket)
        self._credentials = Credentials()
        self._http = httpx.Client(
            base_url=BASE_URL,
            transport=sync_transport(self.socket, self._credentials),
            timeout=timeout,
        )

    @property
    def http(self) -> httpx.Client:
        """The httpx client over the socket or pipe, for other SDKs."""
        return self._http

    def _send(self, call: routes.Call[T]) -> T:
        try:
            response = self._http.request(call.method, call.path, json=call.body, params=call.params)
        except httpx.TransportError as error:
            raise _unreachable(self.socket, error) from error
        return call.answer(response)

    def login(self, name: str, password: str) -> None:
        self._credentials.token = self._send(routes.login(name, password))

    def logout(self) -> None:
        """Ends the person's session; the token is forgotten whatever the
        service answers, since a refused logout leaves no session to use."""
        try:
            self._send(routes.logout())
        finally:
            self._credentials.token = None

    def openai(self) -> openai.OpenAI:
        """The official OpenAI client over this connection, retries off."""
        return _openai_module().OpenAI(
            base_url=f"{BASE_URL}/v1", api_key=PLACEHOLDER_KEY, http_client=self._http, max_retries=0
        )

    def models(self) -> list[dict[str, Any]]:
        return self._send(routes.models())

    def load_model(self, name: str) -> dict[str, Any]:
        return self._send(routes.load_model(name))

    def unload_model(self, name: str) -> dict[str, Any]:
        return self._send(routes.unload_model(name))

    def status(self) -> dict[str, Any]:
        return self._send(routes.status())

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        model: str | None = None,
        top_n: int | None = None,
        return_documents: bool = False,
        max_tokens_per_doc: int | None = None,
        truncate: bool = True,
    ) -> Reranked:
        """Each document's score against the query, best first (specs/0149).

        Without ``model`` the site's one reranker answers. A document too
        long for the model is cut from its end and its result says so;
        ``truncate=False`` refuses it instead.
        """
        return self._send(
            routes.rerank(query, documents, model, top_n, return_documents, max_tokens_per_doc, truncate)
        )

    def tasks(self) -> list[dict[str, Any]]:
        return self._send(routes.tasks())

    def load_task(self, task: str) -> dict[str, Any]:
        return self._send(routes.load_task(task))

    def unload_task(self, task: str) -> dict[str, Any]:
        return self._send(routes.unload_task(task))

    def decide(self, task: str, case: dict[str, Any]) -> Decision:
        return self._send(routes.decide(task, case))

    def explanation(self, task: str, decision_id: str) -> Explanation:
        """Waits until the explanation is written or has failed."""
        return self._send(routes.explanation(task, decision_id))

    def act(
        self,
        task: str,
        decision_id: str,
        action: str,
        *,
        assignee: str | None = None,
        comment: str | None = None,
    ) -> None:
        """A person's action on a decision: confirm, dismiss or reassign."""
        self._send(routes.act(task, decision_id, action, assignee, comment))

    def records(self, from_seq: int | None = None, to_seq: int | None = None) -> dict[str, Any]:
        return self._send(routes.records(from_seq, to_seq))

    def typed_models(self) -> list[dict[str, Any]]:
        return self._send(routes.typed_models())

    def load_typed(self, name: str) -> dict[str, Any]:
        return self._send(routes.load_typed(name))

    def unload_typed(self, name: str) -> dict[str, Any]:
        return self._send(routes.unload_typed(name))

    def decide_typed(self, model: str, state: Any, questions: dict[str, Any]) -> TypedDecision:
        return self._send(routes.decide_typed(model, state, questions))

    def act_typed(
        self,
        model: str,
        decision_id: str,
        action: str,
        *,
        assignee: str | None = None,
        comment: str | None = None,
    ) -> None:
        self._send(routes.act_typed(model, decision_id, action, assignee, comment))

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()


class AsyncClient:
    """``Client`` for asyncio, on a connection of its own; a person logs in
    on it separately."""

    def __init__(self, socket: str | None = None, *, timeout: httpx.Timeout = DEFAULT_TIMEOUT):
        self.socket = resolve_socket(socket)
        self._credentials = Credentials()
        self._http = httpx.AsyncClient(
            base_url=BASE_URL,
            transport=async_transport(self.socket, self._credentials),
            timeout=timeout,
        )

    @property
    def http(self) -> httpx.AsyncClient:
        return self._http

    async def _send(self, call: routes.Call[T]) -> T:
        try:
            response = await self._http.request(
                call.method, call.path, json=call.body, params=call.params
            )
        except httpx.TransportError as error:
            raise _unreachable(self.socket, error) from error
        return call.answer(response)

    async def login(self, name: str, password: str) -> None:
        self._credentials.token = await self._send(routes.login(name, password))

    async def logout(self) -> None:
        try:
            await self._send(routes.logout())
        finally:
            self._credentials.token = None

    def openai(self) -> openai.AsyncOpenAI:
        return _openai_module().AsyncOpenAI(
            base_url=f"{BASE_URL}/v1", api_key=PLACEHOLDER_KEY, http_client=self._http, max_retries=0
        )

    async def models(self) -> list[dict[str, Any]]:
        return await self._send(routes.models())

    async def load_model(self, name: str) -> dict[str, Any]:
        return await self._send(routes.load_model(name))

    async def unload_model(self, name: str) -> dict[str, Any]:
        return await self._send(routes.unload_model(name))

    async def status(self) -> dict[str, Any]:
        return await self._send(routes.status())

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        model: str | None = None,
        top_n: int | None = None,
        return_documents: bool = False,
        max_tokens_per_doc: int | None = None,
        truncate: bool = True,
    ) -> Reranked:
        return await self._send(
            routes.rerank(query, documents, model, top_n, return_documents, max_tokens_per_doc, truncate)
        )

    async def tasks(self) -> list[dict[str, Any]]:
        return await self._send(routes.tasks())

    async def load_task(self, task: str) -> dict[str, Any]:
        return await self._send(routes.load_task(task))

    async def unload_task(self, task: str) -> dict[str, Any]:
        return await self._send(routes.unload_task(task))

    async def decide(self, task: str, case: dict[str, Any]) -> Decision:
        return await self._send(routes.decide(task, case))

    async def explanation(self, task: str, decision_id: str) -> Explanation:
        return await self._send(routes.explanation(task, decision_id))

    async def act(
        self,
        task: str,
        decision_id: str,
        action: str,
        *,
        assignee: str | None = None,
        comment: str | None = None,
    ) -> None:
        await self._send(routes.act(task, decision_id, action, assignee, comment))

    async def records(self, from_seq: int | None = None, to_seq: int | None = None) -> dict[str, Any]:
        return await self._send(routes.records(from_seq, to_seq))

    async def typed_models(self) -> list[dict[str, Any]]:
        return await self._send(routes.typed_models())

    async def load_typed(self, name: str) -> dict[str, Any]:
        return await self._send(routes.load_typed(name))

    async def unload_typed(self, name: str) -> dict[str, Any]:
        return await self._send(routes.unload_typed(name))

    async def decide_typed(self, model: str, state: Any, questions: dict[str, Any]) -> TypedDecision:
        return await self._send(routes.decide_typed(model, state, questions))

    async def act_typed(
        self,
        model: str,
        decision_id: str,
        action: str,
        *,
        assignee: str | None = None,
        comment: str | None = None,
    ) -> None:
        await self._send(routes.act_typed(model, decision_id, action, assignee, comment))

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> AsyncClient:
        return self

    async def __aexit__(self, *exception: object) -> None:
        await self.aclose()


def connect(socket: str | None = None, *, timeout: httpx.Timeout = DEFAULT_TIMEOUT) -> Client:
    """A client of the local service at ``socket``, else ``$ANET_SOCKET``,
    else this account's personal site where one is running, else the
    platform's default socket or pipe."""
    return Client(socket, timeout=timeout)


def connect_async(
    socket: str | None = None, *, timeout: httpx.Timeout = DEFAULT_TIMEOUT
) -> AsyncClient:
    return AsyncClient(socket, timeout=timeout)

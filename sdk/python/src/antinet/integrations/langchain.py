"""LangChain chat and embedding models over the local service (specs/0055,
PY-9).

Both are ``langchain-openai``'s classes pointed at the service's
OpenAI-compatible routes through an ``antinet`` client's connection, so tool
binding, structured output, streaming and async are LangChain's own code::

    from antinet.integrations.langchain import ChatAntinet, AntinetEmbeddings
    chat = ChatAntinet(model="qwen3")
    vectors = AntinetEmbeddings(model="bge-small").embed_documents(["pump", "valve"])

Without ``antinet_client`` and ``antinet_async_client``, each model opens one
program connection of its own for sync calls and one for async calls.
"""

from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import model_validator

from .._client import AsyncClient, Client
from .._transport import BASE_URL, PLACEHOLDER_KEY


def _over_the_service(values: Any) -> Any:
    if not isinstance(values, dict):
        return values
    values = dict(values)
    socket = values.pop("socket", None)
    client = values.pop("antinet_client", None) or Client(socket)
    async_client = values.pop("antinet_async_client", None) or AsyncClient(socket)
    if not isinstance(client, Client) or not isinstance(async_client, AsyncClient):
        raise TypeError("antinet_client must be an antinet.Client and antinet_async_client an antinet.AsyncClient")
    for taken in ("base_url", "openai_api_base", "api_key", "openai_api_key", "http_client", "http_async_client"):
        if taken in values:
            raise ValueError(f"{taken} is set by the Antinet client; give antinet_client or socket instead")
    values["base_url"] = f"{BASE_URL}/v1"
    values["api_key"] = PLACEHOLDER_KEY
    values["http_client"] = client.http
    values["http_async_client"] = async_client.http
    values.setdefault("max_retries", 0)
    return values


class ChatAntinet(ChatOpenAI):
    """A chat model of the local service, as a LangChain chat model.

    Accepts ``socket``, ``antinet_client`` (an ``antinet.Client``, logged in or
    not) and ``antinet_async_client`` (an ``antinet.AsyncClient``) besides
    ``ChatOpenAI``'s own settings.
    """

    @model_validator(mode="before")
    @classmethod
    def _connect(cls, values: Any) -> Any:
        return _over_the_service(values)


class AntinetEmbeddings(OpenAIEmbeddings):
    """An embedding model of the local service; texts are sent as text,
    since the service refuses token ids."""

    @model_validator(mode="before")
    @classmethod
    def _connect(cls, values: Any) -> Any:
        values = _over_the_service(values)
        if isinstance(values, dict):
            values["check_embedding_ctx_length"] = False
            values["tiktoken_enabled"] = False
        return values

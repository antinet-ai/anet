"""The local Antinet service from Python (specs/0055).

    import anet
    client = anet.connect()
    reply = client.openai().chat.completions.create(model="qwen3", messages=[...])
    decision = client.decide("sensor-pattern", case)
    ranked = client.rerank("how is the seal replaced?", documents)
"""

from ._client import AsyncClient, Client, connect, connect_async
from ._errors import AnetError
from ._types import (
    Decision,
    Explanation,
    RerankResult,
    RerankUsage,
    Reranked,
    TypedAnswer,
    TypedDecision,
    choice,
    score,
    yes_or_no,
)

__all__ = [
    "AnetError",
    "AsyncClient",
    "Client",
    "Decision",
    "Explanation",
    "RerankResult",
    "RerankUsage",
    "Reranked",
    "TypedAnswer",
    "TypedDecision",
    "choice",
    "connect",
    "connect_async",
    "score",
    "yes_or_no",
]

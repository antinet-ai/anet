"""Embeddings through the OpenAI SDK and LangChain (specs/0055, PY-3,
PY-9): both send text and get the same vectors."""

import math

from conftest import setting

import antinet
from antinet.integrations.langchain import AntinetEmbeddings

TEXTS = ["boiler feed pump", "the pump that feeds the boiler", "night shift rota"]


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right)) / (
        math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    )


def test_langchain_embeddings_match_the_route_and_mean_something():
    model = setting("ANET_TEST_EMBEDDING_MODEL_NAME")
    with antinet.connect() as client:
        direct = client.openai().embeddings.create(model=model, input=TEXTS)
        through_route = [item.embedding for item in direct.data]
    embeddings = AntinetEmbeddings(model=model)
    documents = embeddings.embed_documents(TEXTS)
    assert len(documents) == len(TEXTS)
    for ours, theirs in zip(documents, through_route):
        assert cosine(ours, theirs) > 0.9999
    query = embeddings.embed_query(TEXTS[0])
    assert cosine(query, documents[0]) > 0.9999
    assert cosine(documents[0], documents[1]) > cosine(documents[0], documents[2])

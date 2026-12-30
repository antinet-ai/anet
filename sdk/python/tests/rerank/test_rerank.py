"""Reranking against the service (specs/0149, RRK-15, RRK-19): the scores
agree with the route read as plain JSON and rank the related document
first, the site's one reranker answers when no model is named, and a
refusal comes back as an error."""

import asyncio

import pytest
from conftest import setting

import antinet

QUERY = "boiler feed pump"
DOCUMENTS = ["night shift rota", "the pump that feeds the boiler", "lube oil filter change"]


def test_the_scores_match_the_route_and_rank_the_related_document_first():
    model = setting("ANET_TEST_RERANK_MODEL_NAME")
    with antinet.connect() as client:
        reranked = client.rerank(QUERY, DOCUMENTS, model=model)
        direct = client.http.post(
            "/v1/rerank", json={"model": model, "query": QUERY, "documents": DOCUMENTS}
        ).json()
    assert reranked.model == model
    assert [result.index for result in reranked.results][0] == 1
    assert len(reranked.results) == len(DOCUMENTS)
    for ours, theirs in zip(reranked.results, direct["results"]):
        assert ours.index == theirs["index"]
        assert ours.relevance_score == pytest.approx(theirs["relevance_score"], abs=1e-6)
        assert 0.0 <= ours.relevance_score <= 1.0
        assert ours.document is None
    scores = [result.relevance_score for result in reranked.results]
    assert scores == sorted(scores, reverse=True)
    assert reranked.usage.prompt_tokens > 0


def test_the_one_reranker_answers_without_a_model_and_returns_the_text_asked_for():
    model = setting("ANET_TEST_RERANK_MODEL_NAME")
    with antinet.connect() as client:
        reranked = client.rerank(QUERY, DOCUMENTS, top_n=1, return_documents=True)
    assert reranked.model == model
    assert [(result.index, result.document) for result in reranked.results] == [(1, DOCUMENTS[1])]


def test_a_document_too_long_is_cut_or_refused_as_asked():
    long_document = "The pump that feeds the boiler was inspected. " * 1800
    with antinet.connect() as client:
        cut = client.rerank(QUERY, ["night shift rota", long_document])
        assert [result.truncated for result in sorted(cut.results, key=lambda result: result.index)] == [
            False,
            True,
        ]
        assert cut.usage.truncated_documents == 1
        with pytest.raises(antinet.AntinetError) as refused:
            client.rerank(QUERY, [long_document], truncate=False)
    assert refused.value.status == 400
    assert "document 0" in str(refused.value)


def test_the_async_client_reranks_alike():
    model = setting("ANET_TEST_RERANK_MODEL_NAME")

    async def rerank() -> antinet.Reranked:
        async with antinet.connect_async() as client:
            return await client.rerank(QUERY, DOCUMENTS, model=model, max_tokens_per_doc=64)

    assert asyncio.run(rerank()).results[0].index == 1

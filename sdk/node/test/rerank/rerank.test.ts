/**
 * Reranking against the service (specs/0149, RRK-15, RRK-19): the scores
 * agree with the route read as plain JSON and rank the related document
 * first, the site's one reranker answers when no model is named, and a
 * refusal comes back as an error.
 */
import assert from "node:assert/strict";
import { test } from "node:test";
import { AntinetError, connect } from "../../src/index.ts";
import { setting } from "../settings.ts";

const QUERY = "boiler feed pump";
const DOCUMENTS = ["night shift rota", "the pump that feeds the boiler", "lube oil filter change"];

interface RouteAnswer {
  results: { index: number; relevance_score: number }[];
}

test("the scores match the route and rank the related document first", async () => {
  const model = setting("ANET_TEST_RERANK_MODEL_NAME");
  const client = connect();
  try {
    const reranked = await client.rerank(QUERY, DOCUMENTS, { model });
    const direct = (await client
      .openai()
      .post("/rerank", { body: { model, query: QUERY, documents: DOCUMENTS } })) as RouteAnswer;
    assert.equal(reranked.model, model);
    assert.equal(reranked.results.length, DOCUMENTS.length);
    assert.equal(reranked.results[0]?.index, 1);
    reranked.results.forEach((result, place) => {
      const raw = direct.results[place];
      assert.equal(result.index, raw?.index);
      assert.ok(Math.abs(result.relevanceScore - (raw?.relevance_score ?? Number.NaN)) < 1e-6);
      assert.ok(result.relevanceScore >= 0 && result.relevanceScore <= 1);
      assert.equal(result.document, null);
      const before = reranked.results[place - 1];
      assert.ok(before === undefined || before.relevanceScore >= result.relevanceScore);
    });
    assert.ok(reranked.usage.promptTokens > 0);
  } finally {
    await client.close();
  }
});

test("the one reranker answers without a model and returns the text asked for", async () => {
  const model = setting("ANET_TEST_RERANK_MODEL_NAME");
  const client = connect();
  try {
    const reranked = await client.rerank(QUERY, DOCUMENTS, { topN: 1, returnDocuments: true });
    assert.equal(reranked.model, model);
    assert.deepEqual(
      reranked.results.map((result) => [result.index, result.document]),
      [[1, DOCUMENTS[1]]],
    );
  } finally {
    await client.close();
  }
});

test("a document too long is cut or refused as asked", async () => {
  const longDocument = "The pump that feeds the boiler was inspected. ".repeat(1800);
  const client = connect();
  try {
    const cut = await client.rerank(QUERY, ["night shift rota", longDocument], { maxTokensPerDoc: 512 });
    const byIndex = [...cut.results].sort((left, right) => left.index - right.index);
    assert.deepEqual(
      byIndex.map((result) => result.truncated),
      [false, true],
    );
    assert.equal(cut.usage.truncatedDocuments, 1);
    await assert.rejects(client.rerank(QUERY, [longDocument], { truncate: false }), (error: unknown) => {
      assert.ok(error instanceof AntinetError);
      assert.equal(error.status, 400);
      assert.match(error.message, /document 0/);
      return true;
    });
  } finally {
    await client.close();
  }
});

/**
 * Embeddings through the OpenAI client and LangChain.js (specs/0056, NODE-3,
 * NODE-9): both send text and get the same vectors.
 */
import assert from "node:assert/strict";
import { test } from "node:test";
import { connect } from "../../src/index.ts";
import { AntinetEmbeddings } from "../../src/langchain.ts";
import { cosine, setting } from "../settings.ts";

const TEXTS = ["boiler feed pump", "the pump that feeds the boiler", "night shift rota"];

test("LangChain embeddings match the route and mean something", async () => {
  const model = setting("ANET_TEST_EMBEDDING_MODEL_NAME");
  const client = connect();
  let throughRoute: number[][];
  try {
    const direct = await client.openai().embeddings.create({ model, input: TEXTS });
    throughRoute = direct.data.map((item) => item.embedding);
  } finally {
    await client.close();
  }
  const embeddings = new AntinetEmbeddings({ model });
  const documents = await embeddings.embedDocuments(TEXTS);
  assert.equal(documents.length, TEXTS.length);
  documents.forEach((ours, index) => {
    assert.ok(cosine(ours, throughRoute[index] ?? []) > 0.9999);
  });
  const [first = [], second = [], third = []] = documents;
  const query = await embeddings.embedQuery(TEXTS[0] ?? "");
  assert.ok(cosine(query, first) > 0.9999);
  assert.ok(cosine(first, second) > cosine(first, third));
});

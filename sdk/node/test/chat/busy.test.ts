/**
 * Many clients at once (specs/0056, NODE-10): the service keeps one free
 * pipe instance on Windows, so clients that connect together find every
 * instance busy. Each client opens a connection of its own, and every call
 * must succeed. On Unix the same calls run over the socket.
 */
import assert from "node:assert/strict";
import { test } from "node:test";
import { connect } from "../../src/index.ts";

const CLIENTS = 24;

test("clients that find every pipe instance busy are still served", async () => {
  const answers = await Promise.all(
    Array.from({ length: CLIENTS }, async () => {
      const client = connect();
      try {
        return await client.status();
      } finally {
        await client.close();
      }
    }),
  );
  assert.equal(answers.length, CLIENTS);
  for (const answer of answers) {
    assert.ok(Number(answer["threads"]) >= 1, JSON.stringify(answer));
  }
});

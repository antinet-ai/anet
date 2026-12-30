/**
 * The decision loop through the SDK (specs/0056, NODE-2, NODE-4, NODE-6,
 * NODE-8): the program decides, a person acts, an observer reads the records.
 */
import assert from "node:assert/strict";
import { test } from "node:test";
import { AntinetError, type Client, type Decision, connect } from "../../src/index.ts";
import { setting } from "../settings.ts";

async function as<T>(nameSetting: string | null, use: (client: Client) => Promise<T>): Promise<T> {
  const client = connect();
  try {
    if (nameSetting !== null) {
      await client.login(setting(nameSetting), setting("ANET_TEST_PASSWORD"));
    }
    return await use(client);
  } finally {
    await client.close();
  }
}

test("a case goes to a person who acts, and the records hold it", async () => {
  const task = setting("ANET_TEST_TASK");
  const calmCase = JSON.parse(setting("ANET_TEST_CALM_CASE")) as Record<string, unknown>;

  const decision: Decision = await as(null, async (program) => {
    assert.ok((await program.tasks()).some((listed) => listed["name"] === task));
    assert.equal((await program.loadTask(task))["loaded"], true);

    const decided = await program.decide(task, calmCase);
    assert.equal(decided.task, task);
    assert.equal(decided.toPerson, true);
    assert.ok(decided.confidence < decided.threshold);
    assert.equal(decided.label, "not-real");
    assert.equal(decided.id.length, 64);
    assert.equal(decided.modelDigest.length, 64);
    assert.equal(decided.modelVersion, 1);

    const explanation = await program.explanation(task, decided.id);
    assert.ok(explanation.written, explanation.error ?? "");
    assert.equal(explanation.id, decided.id);
    assert.ok(explanation.text?.trim());

    const refused = await program.act(task, decided.id, "confirm").catch((error: unknown) => error);
    assert.ok(refused instanceof AntinetError);
    assert.equal(refused.status, 403);
    return decided;
  });

  await as("ANET_TEST_OPERATOR", (operator) =>
    operator.act(task, decision.id, "reassign", { assignee: "night shift", comment: "check the seal" }),
  );

  const records = await as("ANET_TEST_OBSERVER", async (observer) => (await observer.records())["records"]);
  assert.ok(Array.isArray(records));
  const decided = records.find((record) => record["id"] === decision.id);
  const acted = records.find((record) => record["decision"] === decision.id && "action" in record);
  assert.equal(decided?.["sent_to_person"], true);
  assert.equal(acted?.["action"], "reassign");
  assert.equal(acted?.["assignee"], "night shift");
});

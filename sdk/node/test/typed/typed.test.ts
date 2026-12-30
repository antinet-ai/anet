/** Typed decisions through the SDK (specs/0056, NODE-5, NODE-6, NODE-8). */
import assert from "node:assert/strict";
import { test } from "node:test";
import { AntinetError, choice, connect, score, yesOrNo } from "../../src/index.ts";
import { setting } from "../settings.ts";

const STATE = "Third time this year you've double-charged me. I want my money back today.";

test("three questions are answered and one answer is acted on", async () => {
  const model = setting("ANET_TEST_TYPED_MODEL_NAME");
  const program = connect();
  const operator = connect();
  try {
    assert.ok((await program.typedModels()).some((listed) => listed["name"] === model));
    await program.loadTyped(model);
    const decided = await program.decideTyped(model, STATE, {
      intent: choice(
        { refund: "Wants money back", invoice: "Needs an invoice", other: "Anything else" },
        { instructions: "What does the customer want?" },
      ),
      urgent: yesOrNo({ instructions: "Is this urgent?" }),
      frustration: score(["calm", "annoyed", "angry"], { instructions: "How frustrated is the customer?" }),
    });
    assert.equal(decided.model, model);
    assert.equal(decided.stateTruncated, false);
    assert.ok(decided.inputTokens > 0);

    const { intent, urgent, frustration } = decided.answers;
    assert.ok(intent && urgent && frustration);
    assert.equal(intent.type, "choice");
    assert.ok(["refund", "invoice", "other"].includes(String(intent.value)));
    assert.ok(intent.confidence !== null && intent.confidence >= 0 && intent.confidence <= 1);
    assert.deepEqual(Object.keys(intent.probabilities ?? {}).sort(), ["invoice", "other", "refund"]);
    assert.equal(urgent.type, "noul");
    assert.ok(typeof urgent.value === "number" && urgent.value >= 0 && urgent.value <= 1);
    assert.equal(urgent.confidence, null);
    assert.equal(frustration.type, "score");
    assert.equal(typeof frustration.value, "number");
    // A score's probabilities are keyed by level, lowest first; its legend names the levels.
    assert.deepEqual(Object.keys(frustration.probabilities ?? {}).sort(), ["0", "1", "2"]);
    assert.ok(typeof frustration.legend === "object" && frustration.legend !== null);
    assert.equal(Object.keys(frustration.legend).length, 3);
    assert.equal(new Set([intent.decisionId, urgent.decisionId, frustration.decisionId]).size, 3);

    const refused = await program.actTyped(model, intent.decisionId, "confirm").catch((error: unknown) => error);
    assert.ok(refused instanceof AntinetError);
    assert.equal(refused.status, 403);

    await operator.login(setting("ANET_TEST_OPERATOR"), setting("ANET_TEST_PASSWORD"));
    await operator.actTyped(model, intent.decisionId, "confirm");

    assert.ok(await program.unloadTyped(model));
  } finally {
    await operator.close();
    await program.close();
  }
});

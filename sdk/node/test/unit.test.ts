/**
 * The parts of the SDK that need no service (specs/0056, NODE-1, NODE-2,
 * NODE-5 to NODE-8): the error shapes, as the service's own tests record
 * them, the strict readers, the action checks, the question builders and
 * where the socket is found.
 */
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { Headers } from "undici";
import { AnetError, choice, connect, score, yesOrNo } from "../src/index.ts";
import { errorFromBody } from "../src/errors.ts";
import * as routes from "../src/routes.ts";
import { authorise, resolveSocket } from "../src/transport.ts";
import { readDecision, readExplanation, readTypedDecision } from "../src/types.ts";

test("every error shape gives the service code and message", () => {
  const body = (value: unknown) => JSON.stringify(value);
  const openaiFamily = errorFromBody(401, "Unauthorized", body({ error: { message: "no binding", type: "unbound_peer", code: 401 } }));
  assert.deepEqual([openaiFamily.status, openaiFamily.code, openaiFamily.message], [401, "unbound_peer", "no binding"]);
  const responses = errorFromBody(
    400,
    "Bad Request",
    body({ error: { message: "too long", type: "invalid_request_error", param: "input", code: "bound" } }),
  );
  assert.deepEqual([responses.code, responses.message], ["bound", "too long"]);
  const messages = errorFromBody(403, "Forbidden", body({ type: "error", error: { type: "permission_error", message: "refused", code: "refused" } }));
  assert.deepEqual([messages.status, messages.code], [403, "refused"]);
  const typed = errorFromBody(409, "Conflict", body({ error: "largha:v1 is not loaded", code: "MODEL_NOT_LOADED" }));
  assert.deepEqual([typed.code, typed.message], ["MODEL_NOT_LOADED", "largha:v1 is not loaded"]);
  const plain = errorFromBody(502, "Bad Gateway", "bad gateway");
  assert.deepEqual([plain.status, plain.code, plain.message], [502, null, "bad gateway"]);
  assert.ok(plain instanceof AnetError && plain instanceof Error);
});

test("actions are checked before anything is sent", () => {
  assert.throws(() => routes.act("task", "id", "reassign"), /reassign needs the assignee/);
  assert.throws(() => routes.act("task", "id", "confirm", { assignee: "night shift" }), /confirm takes no assignee/);
  assert.throws(() => routes.act("task", "id", "approve" as "confirm"), /action must be one of/);
  const call = routes.actTyped("largha:v1", "abc", "reassign", { assignee: "night shift", comment: "check the seal" });
  assert.equal(call.path, "/v1/typed/decisions/abc/actions");
  assert.deepEqual(call.body, { model: "largha:v1", action: "reassign", assignee: "night shift", comment: "check the seal" });
});

test("names in paths are escaped", () => {
  assert.equal(routes.loadTyped("largha:v1").path, "/v1/typed/models/largha%3Av1/load");
  assert.equal(routes.decide("a/b", {}).path, "/v1/tasks/a%2Fb/decisions");
  assert.equal(routes.records({ fromSeq: 3 }).path, "/v1/records?from_seq=3");
  assert.equal(routes.records().path, "/v1/records");
});

test("questions are built as the service reads them", () => {
  assert.deepEqual(choice({ refund: "Wants money back" }, { instructions: "What is wanted?" }), {
    type: "choice",
    criteria: { refund: "Wants money back" },
    instructions: "What is wanted?",
  });
  assert.deepEqual(score(["calm", "angry"]), { type: "score", criteria: ["calm", "angry"] });
  assert.deepEqual(yesOrNo({ instructions: "Urgent?" }), { type: "noul", instructions: "Urgent?" });
  assert.deepEqual(yesOrNo({ true: "it is", false: "it is not" })["criteria"], { true: "it is", false: "it is not" });
  assert.throws(() => yesOrNo({ true: "it is" }), /both answers/);
});

test("answers missing a field or naming an unknown value are refused", () => {
  const decision = {
    id: "d",
    task: "t",
    time: "now",
    answer: { label: "ok" },
    confidence: 0.4,
    threshold: 0.5,
    route: "to_person",
    model: { digest: "m", version: 1 },
    runtime_digest: "r",
  };
  assert.equal(readDecision(decision).toPerson, true);
  assert.equal(readDecision(decision).assignee, null);
  assert.throws(() => readDecision({ ...decision, route: "elsewhere" }), /unknown route/);
  assert.throws(() => readDecision({ ...decision, confidence: "high" }), /number field confidence/);
  assert.throws(() => readExplanation({ id: "d", outcome: "pending" }), /unknown outcome/);
  assert.throws(() => readExplanation({ id: "d", outcome: "written" }), /text field text/);
  const typed = {
    model: "largha:v1",
    answers: { urgent: { type: "noul", noul: 0.8 } },
    decisions: { urgent: "abc" },
    state_truncated: false,
    usage: { input_tokens: 12 },
  };
  assert.equal(readTypedDecision(typed).answers["urgent"]?.value, 0.8);
  assert.throws(() => readTypedDecision({ ...typed, answers: { urgent: { type: "rank", rank: 1 } } }), /unknown question type/);
  assert.throws(() => readTypedDecision({ ...typed, decisions: {} }), /text field urgent/);
});

test("the socket is the argument, then the variable, then the default", () => {
  const saved = process.env["ANET_SOCKET"];
  try {
    process.env["ANET_SOCKET"] = "/run/from-variable.sock";
    assert.equal(resolveSocket("/run/given.sock"), "/run/given.sock");
    assert.equal(resolveSocket(), "/run/from-variable.sock");
    delete process.env["ANET_SOCKET"];
    assert.equal(resolveSocket(), process.platform === "win32" ? "\\\\.\\pipe\\anet" : "/var/run/anet/anet.sock");
  } finally {
    if (saved === undefined) {
      delete process.env["ANET_SOCKET"];
    } else {
      process.env["ANET_SOCKET"] = saved;
    }
  }
});

test("the fetch sends only the logged-in person's token", () => {
  const credentials = { token: null as string | null };
  const headers = new Headers({ authorization: "Bearer anet", "x-api-key": "anet" });
  authorise(headers, credentials);
  assert.equal(headers.has("authorization") || headers.has("x-api-key"), false);
  credentials.token = "abc";
  authorise(headers, credentials);
  assert.equal(headers.get("authorization"), "Bearer abc");
});

test("a missing socket is an AnetError naming it", async () => {
  const missing = join(mkdtempSync(join(tmpdir(), "anet-")), "missing.sock");
  const client = connect({ socket: missing });
  try {
    const refused = await client.status().then(
      () => assert.fail("a missing socket answered"),
      (error: unknown) => error,
    );
    assert.ok(refused instanceof AnetError);
    assert.equal(refused.status, null);
    // A Windows path's backslashes would be escapes in a pattern.
    assert.ok(refused.message.includes(`could not reach the service at ${missing}`), refused.message);
    assert.ok(refused.cause instanceof Error);
  } finally {
    await client.close();
  }
});

test("the fetch refuses a Request, whose own headers would pass unchecked", async () => {
  const client = connect({ socket: "/nowhere.sock" });
  try {
    await assert.rejects(client.fetch(new Request("http://anet/v1/status")), /not a Request/);
  } finally {
    await client.close();
  }
});

/**
 * The routes that set a site up, without a service (specs/0179, SDR-1 to
 * SDR-9): what each sends, how an empty answer is read, and that a refusal
 * carries the service's words and none of the request's.
 */
import assert from "node:assert/strict";
import { test } from "node:test";
import { AntinetError } from "../src/index.ts";
import * as routes from "../src/routes.ts";

const limits = { contextTokens: 8192, maxResponseTokens: 1024, maxMessages: 64, maxTools: 8 };
const unixAccount = { os: "unix", uid: 1000 };

test("each route sends what the service reads", () => {
  const sent: [routes.Call<unknown>, string, string, unknown][] = [
    [routes.removeModel("qwen3"), "DELETE", "/v1/models/qwen3", null],
    [routes.unloadIdleModel("qwen3"), "POST", "/v1/models/unload", { model: "qwen3", only_when_idle: true }],
    [routes.judgeModelContext("qwen3", 8192), "GET", "/v1/models/qwen3/limits/8192", null],
    [
      routes.setModelLimits("qwen3", limits),
      "PUT",
      "/v1/models/qwen3/limits",
      { context_tokens: 8192, max_response_tokens: 1024, max_messages: 64, max_tools: 8 },
    ],
    [routes.resetModelLimits("qwen3"), "DELETE", "/v1/models/qwen3/limits", null],
    [routes.connections(), "GET", "/v1/connections", null],
    [routes.connectPath("notes", "/home/sam/notes"), "PUT", "/v1/connections/notes", { path: "/home/sam/notes" }],
    [
      routes.connectPath("notes", "/home/sam/notes", { users: "everyone" }),
      "PUT",
      "/v1/connections/notes",
      { path: "/home/sam/notes", users: "everyone" },
    ],
    [
      routes.connectProgram("calendar", ["/usr/bin/calendar", "--serve"], { users: ["sam"] }),
      "PUT",
      "/v1/connections/calendar",
      { command: ["/usr/bin/calendar", "--serve"], users: ["sam"] },
    ],
    [
      routes.connectProgram("calendar", ["/usr/bin/calendar"], { reads: ["/home/sam/diary"] }),
      "PUT",
      "/v1/connections/calendar",
      { command: ["/usr/bin/calendar"], reads: ["/home/sam/diary"] },
    ],
    [routes.connectedProgram("calendar"), "GET", "/v1/connections/calendar/program", null],
    [routes.approveConnection("calendar", "ab12"), "POST", "/v1/connections/calendar/approve", { fingerprint: "ab12" }],
    [routes.removeConnection("notes"), "DELETE", "/v1/connections/notes", null],
    [routes.people(), "GET", "/v1/people", null],
    [
      routes.addPerson("sam", "a long password", ["operator"]),
      "POST",
      "/v1/people",
      { name: "sam", password: "a long password", roles: ["operator"] },
    ],
    [routes.setPersonRoles("sam", ["engineer"]), "PUT", "/v1/people/sam/roles", { roles: ["engineer"] }],
    [routes.removePerson("sam"), "DELETE", "/v1/people/sam", null],
    [routes.programs(), "GET", "/v1/programs", null],
    [routes.addProgram("planner", unixAccount), "POST", "/v1/programs", { name: "planner", account: unixAccount }],
    [routes.removeProgram("planner"), "DELETE", "/v1/programs/planner", null],
    [routes.openEditorAddress(), "PUT", "/v1/editor", { new_key: false }],
    [routes.openEditorAddress({ port: 4100, newKey: true }), "PUT", "/v1/editor", { new_key: true, port: 4100 }],
    [routes.closeEditorAddress(), "DELETE", "/v1/editor", null],
  ];
  for (const [call, method, path, body] of sent) {
    assert.deepEqual([call.method, call.path, call.body], [method, path, body]);
  }
  assert.throws(() => routes.judgeModelContext("qwen3", 1.5), /whole number/);
});

test("a name in a path is one escaped segment", () => {
  const escaped = "a%2Fb%20c%3F";
  assert.equal(routes.removeConnection("a/b c?").path, `/v1/connections/${escaped}`);
  assert.equal(routes.connectedProgram("a/b c?").path, `/v1/connections/${escaped}/program`);
  assert.equal(routes.setPersonRoles("a/b c?", []).path, `/v1/people/${escaped}/roles`);
  assert.equal(routes.removeProgram("a/b c?").path, `/v1/programs/${escaped}`);
  assert.equal(routes.resetModelLimits("a/b c?").path, `/v1/models/${escaped}/limits`);
});

test("an answer without a body is nothing", async () => {
  for (const status of [201, 204]) {
    assert.equal(await routes.answer(routes.addPerson("sam", "a long password", []), new Response(null, { status })), undefined);
    assert.equal(await routes.answer(routes.removePerson("sam"), new Response(null, { status })), undefined);
  }
  await assert.rejects(routes.answer(routes.removeConnection("notes"), new Response(null, { status: 200 })), /not an object/);
});

test("answers are returned as the service wrote them", async () => {
  const listed = Response.json({ object: "list", data: [{ name: "sam" }] });
  assert.deepEqual(await routes.answer(routes.people(), listed), [{ name: "sam" }]);
  const removed = Response.json({ name: "notes", removed: true });
  assert.deepEqual(await routes.answer(routes.removeConnection("notes"), removed), { name: "notes", removed: true });
  assert.equal(await routes.answer(routes.closeEditorAddress(), Response.json({ closed: true })), true);
  assert.equal(await routes.answer(routes.closeEditorAddress(), Response.json({ closed: false })), false);
});

test("a refusal carries the service's words and nothing of the request", async () => {
  const refused = Response.json(
    { error: { message: "sam may not manage accounts", type: "forbidden", code: 403 } },
    { status: 403 },
  );
  const call = routes.addPerson("sam", "a long password", ["admin"]);
  const error = await routes.answer(call, refused).then(
    () => assert.fail("a refusal was read as an answer"),
    (thrown: unknown) => thrown,
  );
  assert.ok(error instanceof AntinetError);
  assert.deepEqual([error.status, error.code, error.message], [403, "forbidden", "sam may not manage accounts"]);
  const shown = `${error.stack} ${JSON.stringify(error)} ${String(error.cause)}`;
  assert.ok(!shown.includes("a long password") && !shown.includes("roles"));
});

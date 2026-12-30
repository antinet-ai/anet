/**
 * The parts of the SDK that need no service (specs/0056, NODE-1, NODE-2,
 * NODE-5 to NODE-8; specs/0149, RRK-15; specs/0151, QIN-4, QIN-9, QIN-10): the
 * error shapes, as the service's own tests record them, the strict readers, the
 * action checks, the question builders, the rerank request and answer, and
 * where the socket is found.
 */
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { Headers } from "undici";
import { AntinetError, type Reranked, choice, connect, score, yesOrNo } from "../src/index.ts";
import { errorFromBody } from "../src/errors.ts";
import { personalPipe } from "../src/personal-pipe.ts";
import * as routes from "../src/routes.ts";
import { authorise, resolveSocket, xdgDataFolder } from "../src/transport.ts";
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
  assert.ok(plain instanceof AntinetError && plain instanceof Error);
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

test("a rerank request sends what was set and reads the answer", async () => {
  const plain = routes.rerank("seal", ["a"]);
  assert.deepEqual([plain.method, plain.path], ["POST", "/v1/rerank"]);
  assert.deepEqual(plain.body, { query: "seal", documents: ["a"], return_documents: false, truncate: true });
  const full = routes.rerank("seal", ["a"], { model: "bge", topN: 3, returnDocuments: true, maxTokensPerDoc: 128, truncate: false });
  assert.deepEqual(full.body, {
    query: "seal",
    documents: ["a"],
    return_documents: true,
    truncate: false,
    model: "bge",
    top_n: 3,
    max_tokens_per_doc: 128,
  });

  const answered = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });
  const answer = await routes.answer(
    plain,
    answered(200, {
      object: "list",
      model: "bge",
      results: [
        { index: 1, relevance_score: 0.9, truncated: false, document: { text: "b" } },
        { index: 0, relevance_score: 0.1, truncated: true },
      ],
      usage: { prompt_tokens: 20, total_tokens: 20, truncated_documents: 1 },
    }),
  );
  const expected: Reranked = {
    model: "bge",
    results: [
      { index: 1, relevanceScore: 0.9, truncated: false, document: "b" },
      { index: 0, relevanceScore: 0.1, truncated: true, document: null },
    ],
    usage: { promptTokens: 20, totalTokens: 20, truncatedDocuments: 1 },
  };
  assert.deepEqual(answer, expected);

  const refused = await routes
    .answer(plain, answered(400, { error: { message: "document 0 is too long", type: "invalid_request_error", code: 400 } }))
    .then(
      () => assert.fail("a refused rerank answered"),
      (error: unknown) => error,
    );
  assert.ok(refused instanceof AntinetError);
  assert.deepEqual([refused.status, refused.code, refused.message], [400, "invalid_request_error", "document 0 is too long"]);
  await assert.rejects(
    routes.answer(
      plain,
      answered(200, {
        model: "bge",
        results: [{ index: 0, relevance_score: 0.1 }],
        usage: { prompt_tokens: 1, total_tokens: 1, truncated_documents: 0 },
      }),
    ),
    /true-or-false field truncated/,
  );
});

/**
 * Runs `check` with `HOME` and `USERPROFILE` set to a new empty folder,
 * `ANET_SOCKET` unset and the platform's data folder inside that folder; hands it
 * the folder and the default site home there, and restores the variables.
 */
function inEmptyAccountHome(check: (accountHome: string, siteHome: string) => void): void {
  const names = ["HOME", "USERPROFILE", "XDG_DATA_HOME", "LOCALAPPDATA", "ANET_SOCKET"] as const;
  const saved = names.map((name) => process.env[name]);
  const accountHome = mkdtempSync(join(tmpdir(), "anet-home-"));
  try {
    process.env["HOME"] = accountHome;
    process.env["USERPROFILE"] = accountHome;
    process.env["LOCALAPPDATA"] = join(accountHome, "local");
    delete process.env["ANET_SOCKET"];
    let siteHome: string;
    if (process.platform === "darwin") {
      siteHome = join(accountHome, "Library", "Application Support", "anet", "site");
    } else {
      process.env["XDG_DATA_HOME"] = join(accountHome, "data");
      siteHome = join(accountHome, "data", "anet", "site");
    }
    check(accountHome, siteHome);
  } finally {
    names.forEach((name, index) => {
      const value = saved[index];
      if (value === undefined) {
        delete process.env[name];
      } else {
        process.env[name] = value;
      }
    });
    rmSync(accountHome, { recursive: true, force: true });
  }
}

test("the socket is the argument, then the variable, then the default", () => {
  inEmptyAccountHome(() => {
    process.env["ANET_SOCKET"] = "/run/from-variable.sock";
    assert.equal(resolveSocket("/run/given.sock"), "/run/given.sock");
    assert.equal(resolveSocket(), "/run/from-variable.sock");
    delete process.env["ANET_SOCKET"];
    assert.equal(resolveSocket(), process.platform === "win32" ? "\\\\.\\pipe\\anet" : "/var/run/anet/anet.sock");
  });
});

test("a personal site's socket comes after the argument and the variable", { skip: process.platform === "win32" }, () => {
  inEmptyAccountHome((accountHome, siteHome) => {
    const olderSite = join(accountHome, ".anet");
    mkdirSync(olderSite);
    writeFileSync(join(olderSite, "anet.sock"), "");
    assert.equal(resolveSocket(), join(olderSite, "anet.sock"));

    mkdirSync(siteHome, { recursive: true });
    assert.equal(resolveSocket(), "/var/run/anet/anet.sock");
    writeFileSync(join(siteHome, "anet.sock"), "");
    assert.equal(resolveSocket(), join(siteHome, "anet.sock"));

    assert.equal(resolveSocket("/run/given.sock"), "/run/given.sock");
    process.env["ANET_SOCKET"] = "/run/from-variable.sock";
    assert.equal(resolveSocket(), "/run/from-variable.sock");
  });
});

test("the XDG variable counts only when absolute", { skip: process.platform === "win32" }, () => {
  assert.equal(xdgDataFolder("/data", "/home/person"), "/data");
  assert.equal(xdgDataFolder("relative", "/home/person"), "/home/person/.local/share");
  assert.equal(xdgDataFolder(undefined, "/home/person"), "/home/person/.local/share");
});

test("a personal site's pipe is named by the file in its home", () => {
  inEmptyAccountHome((accountHome) => {
    const data = join(accountHome, "local");
    const olderSite = join(accountHome, ".anet");
    const site = join(data, "anet", "site");
    assert.equal(personalPipe(data, accountHome), null);
    assert.equal(personalPipe(undefined, undefined), null);
    assert.equal(personalPipe("relative", "relative"), null);

    mkdirSync(olderSite);
    writeFileSync(join(olderSite, "anet.pipe"), "\\\\.\\pipe\\anet-older");
    assert.equal(personalPipe(data, accountHome), "\\\\.\\pipe\\anet-older");
    assert.equal(personalPipe(undefined, accountHome), "\\\\.\\pipe\\anet-older");

    mkdirSync(site, { recursive: true });
    assert.equal(personalPipe(data, accountHome), null);
    writeFileSync(join(site, "anet.pipe"), "\\\\.\\PIPE\\anet-S-1-5-21-7");
    assert.equal(personalPipe(data, accountHome), "\\\\.\\PIPE\\anet-S-1-5-21-7");
  });
});

test("a file that names no local pipe is an error naming it", () => {
  inEmptyAccountHome((accountHome) => {
    const site = join(accountHome, "anet", "site");
    mkdirSync(site, { recursive: true });
    const prefix = "\\\\.\\pipe\\";
    const damaged = [
      "",
      "anet",
      "\\\\server\\pipe\\anet",
      prefix,
      `${prefix}..`,
      `${prefix}..\\UNC\\server\\pipe\\anet`,
      `${prefix}a/../b`,
      `${prefix}anet\n`,
      `\ufeff${prefix}anet`,
      `${prefix}${"a".repeat(1024)}`,
      Buffer.concat([Buffer.from(prefix), Buffer.from([0xff])]),
    ];
    for (const contents of damaged) {
      writeFileSync(join(site, "anet.pipe"), contents);
      assert.throws(
        () => personalPipe(accountHome, undefined),
        (error) => error instanceof AntinetError && error.message.includes("anet.pipe"),
        `${contents} was accepted`,
      );
    }
  });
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

test("a missing socket is an AntinetError naming it", async () => {
  const missing = join(mkdtempSync(join(tmpdir(), "anet-")), "missing.sock");
  const client = connect({ socket: missing });
  try {
    const refused = await client.status().then(
      () => assert.fail("a missing socket answered"),
      (error: unknown) => error,
    );
    assert.ok(refused instanceof AntinetError);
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

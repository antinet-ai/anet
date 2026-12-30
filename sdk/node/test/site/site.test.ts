/**
 * Setting a company site up through the SDK (specs/0179, SDR-1 to SDR-9): a
 * folder and a program are connected, a model gets limits of its own, and
 * people and programs are added and removed. Each test leaves the site as it
 * found it, since the other SDKs' suites run on the same one.
 */
import assert from "node:assert/strict";
import { test } from "node:test";
import { AntinetError, type Client, type JsonObject, connect } from "../../src/index.ts";
import { setting } from "../settings.ts";

const WEAK_PASSWORD = "pw-7391";
const PASSWORD = "nine quiet lanterns at dusk";

/** Runs `work` as the person, on a connection that is closed after it. */
async function asPerson(
  nameSetting: string,
  work: (client: Client) => Promise<void>,
  passwordSetting = "ANET_TEST_PASSWORD",
): Promise<void> {
  const client = connect();
  try {
    await client.login(setting(nameSetting), setting(passwordSetting));
    await work(client);
  } finally {
    await client.close();
  }
}

const asSecurityAdmin = (work: (client: Client) => Promise<void>) =>
  asPerson("ANET_TEST_SECURITY_ADMIN", work, "ANET_TEST_SECURITY_ADMIN_PASSWORD");

const names = (listed: JsonObject[]) => listed.map((entry) => entry["name"]);

async function refusal(attempt: Promise<unknown>): Promise<AntinetError> {
  const error = await attempt.then(
    () => assert.fail("the service answered what it should refuse"),
    (thrown: unknown) => thrown,
  );
  assert.ok(error instanceof AntinetError);
  return error;
}

test("a folder is connected, listed and removed", async () => {
  const folder = setting("ANET_TEST_FOLDER");
  await asPerson("ANET_TEST_CONFIGURE_ADMIN", async (admin) => {
    const made = await admin.connectPath("node-notes", folder, { users: "everyone" });
    assert.deepEqual([made["name"], made["kind"], made["users"], made["path"]], ["node-notes", "folder", "everyone", folder]);
    assert.equal((await admin.connectPath("node-notes", folder))["users"], "everyone");
    assert.ok(names(await admin.connections()).includes("node-notes"));
    assert.deepEqual(await admin.removeConnection("node-notes"), { name: "node-notes", removed: true });
    assert.ok(!names(await admin.connections()).includes("node-notes"));
    assert.equal((await refusal(admin.removeConnection("node-notes"))).status, 404);
  });
});

test("a program is connected, shown and approved", async (context) => {
  const program = process.env["ANET_TEST_PROGRAM"];
  if (!program) {
    context.skip("the keeper's test program does not run on this system");
    return;
  }
  const operator = setting("ANET_TEST_OPERATOR");
  await asPerson("ANET_TEST_CONFIGURE_ADMIN", async (admin) => {
    const made = await admin.connectProgram("node-letters", [program, setting("ANET_TEST_PROGRAM_FOLDER")], { users: [operator] });
    assert.deepEqual([made["kind"], made["users"]], ["program", [operator]]);
    const shown = await admin.connectedProgram("node-letters");
    const fingerprint = shown["fingerprint"];
    assert.ok(typeof fingerprint === "string" && fingerprint.length === 64);
    assert.ok(Array.isArray(shown["tools"]) && shown["tools"].length > 0);
    const approved = await admin.approveConnection("node-letters", fingerprint);
    assert.equal(approved["name"], "node-letters");
    assert.equal(approved["problem"], undefined);
    assert.equal((await admin.removeConnection("node-letters"))["removed"], true);
  });
});

test("a model gets limits of its own and gives them back", async () => {
  const model = setting("ANET_TEST_MODEL");
  await asPerson("ANET_TEST_CONFIGURE_ADMIN", async (admin) => {
    const judged = await admin.judgeModelContext(model, 2048);
    assert.deepEqual([judged["model"], judged["context_tokens"]], [model, 2048]);
    assert.ok(Number(judged["estimated_bytes"]) > 0 && Number(judged["budget_bytes"]) > 0);
    const changed = await admin.setModelLimits(model, { contextTokens: 2048, maxResponseTokens: 256, maxMessages: 32, maxTools: 4 });
    const limits = { context_tokens: 2048, max_response_tokens: 256, max_messages: 32, max_tools: 4 };
    assert.deepEqual([changed["limits"], changed["earlier"]], [limits, null]);
    const reset = await admin.resetModelLimits(model);
    assert.deepEqual([reset["limits"], reset["earlier"]], [null, limits]);
    assert.equal((await admin.unloadIdleModel(model))["model"], model);
  });
});

test("people and programs are added and removed", async () => {
  const account = JSON.parse(setting("ANET_TEST_ACCOUNT")) as JsonObject;
  await asSecurityAdmin(async (admin) => {
    const roles = async () => (await admin.people()).find((listed) => listed["name"] === "node-sam")?.["roles"];
    assert.equal(await admin.addPerson("node-sam", PASSWORD, ["operator"]), undefined);
    assert.deepEqual(await roles(), ["operator"]);
    const sam = connect();
    try {
      await sam.login("node-sam", PASSWORD);
      assert.ok((await sam.models()).length > 0);
    } finally {
      await sam.close();
    }
    assert.equal(await admin.setPersonRoles("node-sam", ["engineer"]), undefined);
    assert.deepEqual(await roles(), ["engineer"]);
    assert.equal(await admin.removePerson("node-sam"), undefined);
    assert.equal(await roles(), undefined);

    assert.equal(await admin.addProgram("node-planner", account), undefined);
    assert.ok(names(await admin.programs()).includes("node-planner"));
    assert.equal(await admin.removeProgram("node-planner"), undefined);
    assert.ok(!names(await admin.programs()).includes("node-planner"));
  });
});

test("a refusal is the service's and holds no password", async () => {
  await asPerson("ANET_TEST_OPERATOR", async (operator) => {
    const refused = await refusal(operator.addPerson("node-sam", PASSWORD, ["operator"]));
    assert.deepEqual([refused.status, refused.code], [403, "refused"]);
    assert.ok(!`${refused.stack}`.includes(PASSWORD));
  });
  await asSecurityAdmin(async (admin) => {
    const weak = await refusal(admin.addPerson("node-sam", WEAK_PASSWORD, ["operator"]));
    assert.equal(weak.status, 400);
    assert.ok(!`${weak.stack}`.includes(WEAK_PASSWORD));
    assert.ok(!names(await admin.people()).includes("node-sam"));
  });
});

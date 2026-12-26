/**
 * The address for editors through the SDK, as the owner of a personal site
 * (specs/0179, SDR-5): opened on a port with a key, its key replaced, closed.
 */
import assert from "node:assert/strict";
import { test } from "node:test";
import { connect } from "../../src/index.ts";
import { setting } from "../settings.ts";

test("the owner opens the address, replaces its key and closes it", async () => {
  const port = Number(setting("ANET_TEST_EDITOR_PORT"));
  const owner = connect();
  try {
    const opened = await owner.openEditorAddress({ port });
    assert.deepEqual([opened["port"], opened["base_url"]], [port, `http://127.0.0.1:${port}`]);
    const key = opened["key"];
    assert.ok(typeof key === "string" && key.length === 64);
    const kept = await owner.openEditorAddress();
    assert.deepEqual([kept["port"], kept["key"]], [port, undefined]);
    const replaced = await owner.openEditorAddress({ newKey: true });
    assert.ok(typeof replaced["key"] === "string" && replaced["key"].length === 64 && replaced["key"] !== key);
    assert.equal(await owner.closeEditorAddress(), true);
    assert.equal(await owner.closeEditorAddress(), false);
  } finally {
    await owner.close();
  }
});

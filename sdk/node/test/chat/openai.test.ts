/**
 * Chat through the official OpenAI client over the socket (specs/0056,
 * NODE-1 to NODE-3, NODE-7, NODE-11), as the bound program and as a
 * logged-in person.
 */
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { setTimeout as sleep } from "node:timers/promises";
import { test } from "node:test";
import type { ChatCompletionCreateParamsNonStreaming, ChatCompletionCreateParamsStreaming } from "openai/resources/chat/completions";
import { AntinetError, type Client, connect } from "../../src/index.ts";
import { NO_THINKING, setting } from "../settings.ts";

const WEATHER_TOOL = {
  type: "function" as const,
  function: {
    name: "get_weather",
    description: "The current weather in a city",
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  },
};
const QUESTION = [{ role: "user" as const, content: "Describe a boiler feed pump in one sentence." }];

// The service reads `chat_template_kwargs`, which the OpenAI types do not name.
function completion(fields: Omit<ChatCompletionCreateParamsNonStreaming, "model">): ChatCompletionCreateParamsNonStreaming {
  return { model: setting("ANET_TEST_MODEL_NAME"), temperature: 0, ...fields, ...NO_THINKING };
}

async function withClient(use: (client: Client) => Promise<void>): Promise<void> {
  const client = connect();
  try {
    await use(client);
  } finally {
    await client.close();
  }
}

test("the program chats, streams and calls a tool", () =>
  withClient(async (client) => {
    const openai = client.openai();
    const answered = await openai.chat.completions.create(completion({ messages: QUESTION, max_tokens: 12 }));
    assert.ok(answered.choices[0]?.message.content?.trim());
    assert.ok((answered.usage?.completion_tokens ?? Number.POSITIVE_INFINITY) <= 12);

    const streaming: ChatCompletionCreateParamsStreaming = { ...completion({ messages: QUESTION, max_tokens: 12 }), stream: true };
    let streamed = "";
    let finish: string | null = null;
    for await (const chunk of await openai.chat.completions.create(streaming)) {
      const choice = chunk.choices[0];
      if (choice) {
        streamed += choice.delta.content ?? "";
        finish = choice.finish_reason ?? finish;
      }
    }
    assert.ok(streamed.trim());
    assert.ok(finish === "stop" || finish === "length");

    const called = await openai.chat.completions.create(
      completion({
        messages: [{ role: "user", content: "What is the weather in Izmir?" }],
        tools: [WEATHER_TOOL],
        tool_choice: "required",
        max_tokens: 64,
      }),
    );
    const call = called.choices[0]?.message.tool_calls?.[0];
    assert.ok(call && call.type === "function");
    assert.equal(call.function.name, "get_weather");
    assert.match(call.function.arguments, /city/);
  }));

test("a person's session outlives an idle connection", () =>
  withClient(async (client) => {
    await client.login(setting("ANET_TEST_PERSON"), setting("ANET_TEST_PASSWORD"));
    assert.ok(Number((await client.status())["threads"]) >= 1);
    // undici closes an idle connection after four seconds by default, which
    // would end the person's session.
    await sleep(6_000);
    assert.ok(Number((await client.status())["threads"]) >= 1);
    const answered = await client.openai().chat.completions.create(completion({ messages: QUESTION, max_tokens: 4 }));
    assert.ok(answered.choices.length > 0);
    await client.logout();
  }));

test("refusals are AntinetErrors with the service code", () =>
  withClient(async (client) => {
    const wrongPassword = await client.login(setting("ANET_TEST_PERSON"), "not the password").catch((error: unknown) => error);
    assert.ok(wrongPassword instanceof AntinetError);
    assert.equal(wrongPassword.status, 401);
    const unknownTask = await client.loadTask("no-such-task").catch((error: unknown) => error);
    assert.ok(unknownTask instanceof AntinetError);
    assert.ok(unknownTask.status === 404 || unknownTask.status === 503);
    assert.ok(unknownTask.code);
  }));

test("an idle client does not keep the process alive", () => {
  const index = new URL("../../src/index.ts", import.meta.url).href;
  const script = `import { connect } from ${JSON.stringify(index)}; const client = connect(); await client.status(); console.log("answered");`;
  const child = spawnSync(process.execPath, ["--input-type=module", "--eval", script], {
    encoding: "utf8",
    timeout: 20_000,
  });
  assert.equal(child.error, undefined, "the child process did not exit by itself within 20 s");
  assert.equal(child.status, 0, child.stderr);
  assert.match(child.stdout, /answered/);
});

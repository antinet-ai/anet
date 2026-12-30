/** LangChain.js's chat model over the service (specs/0056, NODE-9). */
import assert from "node:assert/strict";
import { test } from "node:test";
import { ChatAntinet } from "../../src/langchain.ts";
import { NO_THINKING, setting } from "../settings.ts";

const WEATHER_TOOL = {
  type: "function" as const,
  function: {
    name: "get_weather",
    description: "The current weather in a city",
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  },
};

function chatModel(maxTokens: number): ChatAntinet {
  return new ChatAntinet({ model: setting("ANET_TEST_MODEL_NAME"), temperature: 0, maxTokens, modelKwargs: NO_THINKING });
}

test("ChatAntinet invokes, streams and binds tools", async () => {
  const model = chatModel(12);
  const reply = await model.invoke("Describe a boiler feed pump in one sentence.");
  assert.ok(String(reply.content).trim());

  let streamed = "";
  for await (const chunk of await model.stream("Name one kind of valve.")) {
    streamed += String(chunk.content);
  }
  assert.ok(streamed.trim());

  const called = await chatModel(64).bindTools([WEATHER_TOOL], { tool_choice: "required" }).invoke("What is the weather in Izmir?");
  assert.equal(called.tool_calls?.[0]?.name, "get_weather");
  assert.ok("city" in (called.tool_calls?.[0]?.args ?? {}));
});

<h1 align="center">antinet</h1>

<p align="center">
  <img src="https://raw.githubusercontent.com/antinet-ai/anet/main/docs/images/antinet-logo-black.svg" alt="antinet logo" width="140">
</p>

<p align="center">
  <b>Local AI agents in Node.js and TypeScript.</b><br>
  Chat, tool calls, embeddings and answers from your files, on open weight models.
</p>

<h2 align="center">get started</h2>

```bash
curl -fsSL https://antinet.co/install.sh | bash
anet pull qwen3:4b
npm install antinet openai
```

```ts
import { connect } from "antinet";

const client = connect();
const reply = await client.openai().chat.completions.create({
  model: "qwen3-4b",
  messages: [{ role: "user", content: "Write a haiku about rain." }],
});
console.log(reply.choices[0]?.message.content);
```

<h2 align="center">ask your files</h2>

```ts
await client.connectPath("contracts", "/home/sam/contracts");

const answer = await client.openai().chat.completions.create({
  model: "qwen3-4b",
  messages: [{ role: "user", content: "When does the office lease end?" }],
});
```

<h2 align="center">build agents with LangChain.js</h2>

```bash
npm install @langchain/core @langchain/openai
```

```ts
import { ChatAntinet } from "antinet/langchain";

const stock = {
  type: "function" as const,
  function: {
    name: "stock",
    description: "How many of a part are in the warehouse",
    parameters: { type: "object", properties: { part: { type: "string" } }, required: ["part"] },
  },
};

const model = new ChatAntinet({ model: "qwen3-4b" }).bindTools([stock]);
const message = await model.invoke("Do we have any seals left?");
console.log(message.tool_calls);
```

<h2 align="center">stream</h2>

```ts
const stream = await client.openai().chat.completions.create({
  model: "qwen3-4b",
  messages: [{ role: "user", content: "Plan a week in Izmir." }],
  stream: true,
});
for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta.content ?? "");
}
```

<h2 align="center">rank documents</h2>

```bash
anet pull reranker
```

```ts
const ranked = await client.rerank("How often is the oil filter replaced?", [
  "Every 1,000 hours.",
  "The frame is welded steel.",
]);
console.log(ranked.results[0]?.index, ranked.results[0]?.relevanceScore);
```

<h2 align="center">demos</h2>

<p align="center">
  <a href="https://github.com/antinet-ai/anet#demos"><img src="https://raw.githubusercontent.com/antinet-ai/anet/main/docs/images/demo-completion.svg" alt="a local model completes code as it is typed" width="49%"></a>
  <a href="https://github.com/antinet-ai/anet#demos"><img src="https://raw.githubusercontent.com/antinet-ai/anet/main/docs/images/demo-invoices.svg" alt="a local model turns eight invoices into a table" width="49%"></a>
</p>

<h2 align="center">benchmarks</h2>

| LFM2 8B CPU | anet | Ollama |
|---|---|---|
| Single request | **59 t/s** | 33 t/s |
| Batch requests | **60 t/s** | 31 t/s |
| Prompt latency | **11 s** | 37 s |
| Batch latency | **65 s** | 163 s |

- [documentation](https://antinet.co/docs)
- [all SDKs](https://github.com/antinet-ai/anet/blob/main/docs/sdks.md)
- [anet, the engine](https://github.com/antinet-ai/anet)

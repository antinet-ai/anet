<h1 align="center">antinet</h1>

<p align="center">
  <img src="https://raw.githubusercontent.com/antinet-ai/anet/main/docs/images/antinet-logo-black.svg" alt="antinet logo" width="140">
</p>

<p align="center">
  <b>Local AI agents in Python.</b><br>
  Chat, tool calls, embeddings and answers from your files, on open weight models.
</p>

<h2 align="center">get started</h2>

```bash
curl -fsSL https://antinet.co/install.sh | bash
anet pull qwen3:4b
pip install 'antinet[openai]'
```

```python
import antinet

client = antinet.connect()
reply = client.openai().chat.completions.create(
    model="qwen3-4b",
    messages=[{"role": "user", "content": "Write a haiku about rain."}],
)
print(reply.choices[0].message.content)
```

<h2 align="center">ask your files</h2>

```python
client.connect_path("contracts", "/home/sam/contracts")

reply = client.openai().chat.completions.create(
    model="qwen3-4b",
    messages=[{"role": "user", "content": "When does the office lease end?"}],
)
```

<h2 align="center">build agents with LangChain</h2>

```bash
pip install 'antinet[langchain]'
```

```python
from antinet.integrations.langchain import ChatAntinet
from langchain_core.tools import tool

@tool
def stock(part: str) -> int:
    """How many of a part are in the warehouse."""
    return {"bearing": 12, "seal": 0}[part]

model = ChatAntinet(model="qwen3-4b").bind_tools([stock])
print(model.invoke("Do we have any seals left?").tool_calls)
```

<h2 align="center">stream</h2>

```python
stream = client.openai().chat.completions.create(
    model="qwen3-4b",
    messages=[{"role": "user", "content": "Plan a week in Izmir."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

<h2 align="center">rank documents</h2>

```bash
anet pull reranker
```

```python
ranked = client.rerank(
    "How often is the oil filter replaced?",
    ["Every 1,000 hours.", "The frame is welded steel."],
)
print(ranked.results[0].index, ranked.results[0].relevance_score)
```

<h2 align="center">async</h2>

```python
async with antinet.connect_async() as client:
    reply = await client.openai().chat.completions.create(
        model="qwen3-4b",
        messages=[{"role": "user", "content": "Hello"}],
    )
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

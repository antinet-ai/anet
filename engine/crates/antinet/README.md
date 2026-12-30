<h1 align="center">antinet</h1>

<p align="center">
  <img src="https://raw.githubusercontent.com/antinet-ai/anet/main/docs/images/antinet-logo-black.svg" alt="antinet logo" width="140">
</p>

<p align="center">
  <b>Local AI agents in Rust.</b><br>
  Chat, tool calls, embeddings and answers from your files, on open weight models.
</p>

<h2 align="center">get started</h2>

```bash
curl -fsSL https://antinet.co/install.sh | bash
anet pull qwen3:4b
cargo add antinet
cargo add tokio --features macros,rt-multi-thread
```

```rust
use antinet::{AntinetError, ChatRequest, Client, ConnectOptions, Message};

#[tokio::main]
async fn main() -> Result<(), AntinetError> {
    let mut client = Client::connect(&ConnectOptions::default()).await?;
    let request = ChatRequest::new("qwen3-4b", vec![Message::user("Write a haiku about rain.")]);
    let reply = client.chat(&request).await?;
    println!("{}", reply.text().unwrap_or_default());
    Ok(())
}
```

<h2 align="center">stream</h2>

```rust
let request = ChatRequest::new("qwen3-4b", vec![Message::user("Plan a week in Izmir.")]);
let mut stream = client.chat_stream(&request).await?;
while let Some(chunk) = stream.next().await {
    for choice in chunk?.choices {
        print!("{}", choice.delta.content.unwrap_or_default());
    }
}
```

<h2 align="center">build agents with tools</h2>

```bash
cargo add serde_json
```

```rust
let mut request = ChatRequest::new("qwen3-4b", vec![Message::user("Do we have any seals left?")]);
request.tools = Some(vec![Tool::function(
    "stock",
    "How many of a part are in the warehouse",
    serde_json::json!({
        "type": "object",
        "properties": { "part": { "type": "string" } },
        "required": ["part"]
    }),
)]);
let reply = client.chat(&request).await?;
for call in reply.choices[0].message.tool_calls.iter().flatten() {
    println!("{} {}", call.function.name, call.function.arguments);
}
```

<h2 align="center">rank documents</h2>

```bash
anet pull reranker
```

```rust
let documents = vec!["Every 1,000 hours.".into(), "The frame is welded steel.".into()];
let request = RerankRequest::new("How often is the oil filter replaced?", documents);
let ranked = client.rerank(&request).await?;
println!("{} {}", ranked.results[0].index, ranked.results[0].relevance_score);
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

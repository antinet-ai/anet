# SDKs

Every SDK talks to the local service over its Unix socket, or its named pipe on Windows, and covers chat, the decision loop, typed decisions and reranking. Each is published with every engine release at version `0.<n>.0`.

| Path | SDK |
|---|---|
| `sdk/python` | `anet` (`pip install antinet`): the OpenAI SDK and LangChain |
| `sdk/node` | `antinet` (`npm install antinet`): the `openai` client and LangChain.js |
| `sdk/dotnet` | `Anet` (`dotnet add package Antinet`): Microsoft.Extensions.AI's chat and embedding interfaces and the OpenAI client |
| `engine/crates/anet-client` | The Rust SDK (`cargo add anet-client`): chat, streaming, embeddings and reranking; the `anet` command uses it |
| `engine/crates/anet-client-c`, `sdk/cpp` | The C interface of the Rust SDK (`libanet_client`, `anet_client.h`) and its C++17 wrapper `anet_client.hpp` |

## First call

Python:

```python
import anet
client = anet.connect()
reply = client.openai().chat.completions.create(model="qwen3", messages=[{"role": "user", "content": "Hello"}])
```

Node:

```ts
import { connect } from "antinet";
const client = connect();
const reply = await client.openai().chat.completions.create({ model: "qwen3", messages: [{ role: "user", content: "Hello" }] });
```

.NET:

```csharp
await using var client = Anet.AnetClient.Connect();
var reply = await client.ChatClient("qwen3").GetResponseAsync("Hello");
```

Rust:

```rust
let mut client = anet_client::Client::connect(&anet_client::ConnectOptions::default()).await?;
let reply = client.chat(&anet_client::ChatRequest::new("qwen3", vec![anet_client::Message::user("Hello")])).await?;
```

C++ (build with `g++ app.cpp -lanet_client`, see [install.md](install.md)):

```cpp
auto client = anet::Client::connect();
std::string reply = client.chat(R"({"model":"qwen3","messages":[{"role":"user","content":"Hello"}]})");
```

## Which service a client reaches

With no setting, every SDK connects to your personal site when its service is running (see [install.md](install.md#install-for-yourself)), and otherwise to the machine's system service. To reach another one, give `connect` its socket or pipe, or set `ANET_SOCKET`; `anet serve` prints where it listens. A site you keep in a folder of your own, with `--home` or `ANET_HOME`, is reached the same way.

On Windows, an SDK keeps to your personal site while its service is stopped and reports that nothing answers there; set `ANET_SOCKET` to `\\.\pipe\anet` to reach a system service instead.

## Reranking

Each SDK scores documents against a query with the site's reranker (see [engine.md](engine.md#reranking)); only the query and the documents are needed.

```python
ranked = client.rerank("How often is the oil filter replaced?", ["Every 1,000 hours.", "The frame is welded steel."])
```

```ts
const ranked = await client.rerank("How often is the oil filter replaced?", ["Every 1,000 hours.", "The frame is welded steel."]);
```

```rust
let ranked = client.rerank(&anet_client::RerankRequest::new("How often is the oil filter replaced?", vec!["Every 1,000 hours.".into(), "The frame is welded steel.".into()])).await?;
```

```csharp
var ranked = await client.RerankAsync(new Anet.RerankRequest("How often is the oil filter replaced?", ["Every 1,000 hours.", "The frame is welded steel."]));
```

```cpp
std::string ranked = client.rerank(R"({"query":"How often is the oil filter replaced?","documents":["Every 1,000 hours.","The frame is welded steel."]})");
```

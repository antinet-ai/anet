# SDKs

Every SDK talks to the local service over its Unix socket, or its named pipe on Windows, and covers chat, the decision loop and typed decisions. Each is published with every engine release at version `0.<n>.0` (specs/0079).

| Path | SDK |
|---|---|
| `sdk/python` | `anet` (`pip install antinet`): the OpenAI SDK and LangChain (specs/0055) |
| `sdk/node` | `antinet` (`npm install antinet`): the `openai` client and LangChain.js (specs/0056) |
| `sdk/dotnet` | `Anet` (`dotnet add package Antinet`): Microsoft.Extensions.AI's chat and embedding interfaces and the OpenAI client (specs/0057) |
| `engine/crates/anet-client` | The Rust SDK (`cargo add anet-client`): chat, streaming and embeddings; the `anet` command uses it (specs/0059) |
| `engine/crates/anet-client-c`, `sdk/cpp` | The C interface of the Rust SDK (`libanet_client`, `anet_client.h`) and its C++17 wrapper `anet_client.hpp` (specs/0059) |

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

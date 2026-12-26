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

## Setting a site up

The Python, Node, .NET and C++ SDKs also set up what answers rest on. Connect a folder once, and every later question to a model of the site can be answered from the files in it.

```python
client.connect_path("notes", "/home/sam/notes")
reply = client.openai().chat.completions.create(model="qwen3", messages=[{"role": "user", "content": "What is the deposit for the flat?"}])
```

```ts
await client.connectPath("notes", "/home/sam/notes");
const reply = await client.openai().chat.completions.create({ model: "qwen3", messages: [{ role: "user", content: "What is the deposit for the flat?" }] });
```

```csharp
await client.ConnectPathAsync("notes", "/home/sam/notes");
var reply = await client.ChatClient("qwen3").GetResponseAsync("What is the deposit for the flat?");
```

```cpp
client.connect_path("notes", "/home/sam/notes");
std::string reply = client.chat(R"({"model":"qwen3","messages":[{"role":"user","content":"What is the deposit for the flat?"}]})");
```

The methods have the same names in each language's own style: `connect_path` in Python and C++, `connectPath` in Node, `ConnectPathAsync` in .NET. In C++, names, paths and passwords are plain text, and lists and objects are JSON text.

| Methods | What they do | Site |
|---|---|---|
| `connections`, `connect_path`, `connect_program`, `connected_program`, `approve_connection`, `remove_connection` | Connect a folder, a database file or a program for a model to answer from, for yourself, for named people or for everyone. A program is shown with its fingerprint and answers once that fingerprint is approved. | Any |
| `judge_model_context`, `set_model_limits`, `reset_model_limits` | See what a context size would take of the site's memory, give one model its own context, answer length, message and tool limits, and go back to the site's. | Any |
| `unload_idle_model`, `remove_model` | Unload a model unless it is answering, and remove a stored model. | Any |
| `people`, `add_person`, `set_person_roles`, `remove_person` | The people of a site and the roles each holds: `operator`, `engineer` or `admin`. | Company |
| `programs`, `add_program`, `remove_program` | The programs that sign in by the account they run as. | Company |
| `open_editor_address`, `close_editor_address` | Open an address on your own machine for a code editor, with a key, move it to another port, replace the key, and close it. | Personal |

The service decides who may call each one. On a company site the caller logs in first with `login`, as a person who holds the role for it; on your personal site you are the owner and nothing more is needed.

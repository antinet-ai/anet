# 0056 The Node SDK

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | MVP item 10 in TODO.md, its Node half: the surface of the Python SDK (specs/0055) for vendors who build in Node. AGENTS.md section 3 (the operator decides, and overriding takes one call), section 2 (every caller authenticates) |
| Affects | `sdk/node` (new package `anet`); `anet-serve/tests` (the ignored tests that run the SDK's suites against a real service, and one shared runner for every SDK's suites); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16 ("Approve both") |

## Problem and outcome

A vendor's Node developer has the same problem the Python developer had before specs/0055:
- The service listens on a Unix socket or a Windows named pipe, not on TCP.
- A person's session lives only on the connection that logged in.
- A program is known by its operating-system account, not by a key.

The stock `openai` package and LangChain.js expect a URL and a key. Node's built-in `fetch` has no option for a socket path, and its connection pool closes an idle connection after four seconds, which silently ends a person's session. The decision loop and the typed-decision calls would have to be written by hand from the route tables.

Outcome: `npm install anet`, then

```ts
import { connect } from "anet";

const client = connect();
const reply = await client.openai().chat.completions.create({ model: "qwen3", messages });
const decision = await client.decide("inspection", item);
```

and `new ChatAnet({ model: "qwen3" })` in a LangChain.js chain. All of it works on Linux and Windows, with errors that say what the service refused and why.

## Intent

A small TypeScript package gives Node vendors the local service the way the Node ecosystem expects it: the official `openai` package and LangChain.js over the socket or pipe, plus typed calls for what only Antinet has. The surface is the Python SDK's, in Node's conventions.

## Context

- **The service and the Python SDK.** The facts about the service in specs/0055 Context hold unchanged:
  - the routes and their bodies;
  - program binding by peer account;
  - person tokens valid only on the connection that logged in;
  - the three error shapes.

  Since specs/0055 the Python SDK has existed. Its surface, its single pinned connection, its credential stripping and its route table are the design this spec follows.
- **The embeddings route.** It answers both `float` and `base64` encodings. Read from source, `anet-serve/src/api/embeddings.rs`, 2026-11-16.
- **The `openai` package.** Read from source, `vendor/openai-node` at commit a0719fc (2026-11-13), npm 7.57.0, on 2026-11-16:
  - The client takes `fetch`, a custom fetch function, and `fetchOptions`, extra `RequestInit` fields such as an undici `dispatcher`. Its own documentation shows undici's `fetch` with an undici `Agent` (`client.d.ts`).
  - Without a key it refuses to start ("Missing credentials"). It reads `OPENAI_API_KEY`, `OPENAI_ADMIN_KEY`, `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID` from the environment unless they are passed (`client.ts`). It retries twice by default (`maxRetries`).
  - It requires Node 22 or later.
- **undici.** Read from source, `vendor/undici` at commit 02c4f8c (2026-11-13), npm 8.12.4, on 2026-11-16:
  - An `Agent` with `connect.socketPath` opens each connection with `net.connect({ path })` (`lib/core/connect.js`).
  - `connections` limits connections per origin.
  - `keepAliveTimeout` defaults to 4 s and must be finite and positive. A server's keep-alive hint can override it, up to `keepAliveMaxTimeout`, which defaults to 600 s (`lib/dispatcher/client.js`, `docs/docs/api/Client.md`).
  - `headersTimeout` and `bodyTimeout` default to 300 s.
  - It unreferences an idle socket: it calls `socket.unref()` when a connection has no requests (`resumeH1` in `lib/dispatcher/client-h1.js`).
  - It requires Node 22.19 or later.
  - Node's built-in `fetch` is an older undici bundled with Node. A dispatcher from the npm undici is only guaranteed to work with that package's own `fetch`.
- **Named pipes in Node.** Cited, Node.js `net` documentation ("Identifying paths for IPC connections"): on Windows, `net.connect({ path })` takes a named pipe path such as `\\.\pipe\anet`. Whether libuv waits when every pipe instance is busy is to be confirmed on the Windows pass.
- **LangChain.js.** Read from source, `vendor/langchainjs` at commit 7704471 (2026-11-13), `@langchain/openai` 1.8.4, on 2026-11-16:
  - `ChatOpenAI` and `OpenAIEmbeddings` spread their `configuration` field into the `openai` client's options (`chat_models/base.ts`, `embeddings.ts`), so `fetch` and `baseURL` pass through unchanged.
  - Both build their client with `maxRetries: 0` and retry in their own caller, whose `maxRetries` field the caller sets.
  - `OpenAIEmbeddings` sends text in batches, never token ids, two batches at a time by default (`maxConcurrency: 2`).
  - `ChatOpenAI` uses the chat-completions route unless the caller asks for the Responses API or uses OpenAI's built-in tools. The service answers both (specs/0050).
  - It requires Node 22 or later and `openai` ^7.47.
- **Package shapes.** Read from source, 2026-11-16:
  - LanceDB's Node package (`vendor/lancedb/nodejs`) has one `connect` entry point and integrations under subpath exports (`./embedding/openai`), and requires Node 22 or later.
  - ollama-js (`vendor/ollama-js` at commit c276d07) is a small pure-TypeScript client over `fetch` whose constructor takes a custom `fetch`.
- **Node support.** Cited, the Node.js release schedule: Node 20 reached end of life on 2026-04-30, and Node 22 and 24 are the supported LTS lines.

## Scope

In:
- The package `anet` under `sdk/node`.
- `connect()`, finding the socket or pipe the way the CLI does.
- Logging a person in and out on the client's one connection, and program identity with no login.
- `client.openai()`, returning the official OpenAI client over that connection.
- Models and status.
- The decision loop: tasks, decide, explanation, act and records.
- Typed decisions: models, load, unload, decide and act, with helpers for the three question types.
- One error class for every error.
- LangChain.js's `ChatAnet` and `AnetEmbeddings` under the subpath `anet/langchain`.
- A locked development environment, and tests against a real service.

Out:
- An Anthropic SDK helper, as in specs/0055.
- Administration: importing models, settings and vision, which is done with the CLI.
- Publishing to npm, a release step. Whether the name `anet` is free on npm is decided then.
- Browsers, Deno and Bun. A browser cannot open a socket, and the other two are not vendor targets yet.
- A CommonJS build. Node 22.12 and later load ES modules from `require`.
- Synchronous calls. Node has no blocking I/O idiom, so every call returns a promise.

## Requirements

| ID | Requirement |
|---|---|
| NODE-1 | `connect({ socket })` SHALL connect to `socket`, else `$ANET_SOCKET`, else `/var/run/anet/anet.sock` on Unix and `\\.\pipe\anet` on Windows. Each client SHALL hold exactly one connection. While the client is open, that connection SHALL be closed only by the service, never by the client for being idle, so a person's session lives as long as the client. `client.close()` SHALL close it. |
| NODE-2 | `await client.login(name, password)` SHALL log the person in on the client's connection. Every later request through the client SHALL carry that person's token and no other credential, including the requests of the clients it hands out (NODE-3, NODE-9). Without a login, requests SHALL carry no credential, so the service knows the caller by its bound account. `await client.logout()` SHALL end the session. |
| NODE-3 | `client.openai()` SHALL return an `OpenAI` client whose requests go to `/v1` through the client's connection, with retries off. |
| NODE-4 | The client SHALL offer these calls, each returning a promise: `models()`, `loadModel(name)`, `unloadModel(name)`, `status()`, `tasks()`, `loadTask(task)`, `unloadTask(task)`, `decide(task, case)`, `explanation(task, decisionId)`, `act(task, decisionId, action, { assignee, comment })` and `records({ fromSeq, toSeq })`. |
| NODE-5 | The client SHALL offer `typedModels()`, `loadTyped(name)`, `unloadTyped(name)`, `decideTyped(model, state, questions)` and `actTyped(model, decisionId, action, { assignee, comment })`. The package SHALL export `choice(...)`, `score(...)` and `yesOrNo(...)`, which build the three question types the service accepts. |
| NODE-6 | `decide` SHALL resolve to a `Decision`, `decideTyped` to a `TypedDecision` and `explanation` to an `Explanation`, with the fields of specs/0055 PY-6 in camelCase. Each SHALL be read strictly from the service's JSON: a field the service always sends is required, and IF it is missing or the route, outcome or question type is unknown, THEN the call SHALL reject. |
| NODE-7 | WHEN the service answers with a status other than 2xx, the SDK SHALL reject with an `AnetError` carrying the status, the service's code and its message, read from whichever error shape the route uses. WHEN a connection to the socket or pipe fails, it SHALL reject with an `AnetError` naming the path and the cause. No call SHALL resolve to a default value in place of an answer. |
| NODE-8 | `act` and `actTyped` SHALL accept only `confirm`, `dismiss` and `reassign`. They SHALL require `assignee` for `reassign` and refuse it otherwise, before anything is sent. |
| NODE-9 | `anet/langchain` SHALL export `ChatAnet` and `AnetEmbeddings`, LangChain.js chat and embedding models built on `@langchain/openai`'s `ChatOpenAI` and `OpenAIEmbeddings`. Each SHALL use a given client, or else a program connection of its own, with LangChain's retries off. `AnetEmbeddings` SHALL send text, never token ids. |
| NODE-10 | WHERE the platform is Windows, the client SHALL reach the named pipe through the same undici `Agent`, with the pipe path as its socket path. |
| NODE-11 | The package SHALL be TypeScript compiled to ES modules with type declarations, and SHALL require Node 22.19 or later. Its one runtime dependency SHALL be `undici` 8. `openai` 7 SHALL be an optional peer dependency, and so SHALL `@langchain/openai` 1 with `@langchain/core` 1. Every source file SHALL be 500 lines or fewer. An idle client SHALL NOT keep the Node process alive. |
| NODE-12 | The SDK's tests SHALL run against a real service started by the service's own test suites, covering the cases specs/0055 PY-12 covers: chat, streaming, tool calls and embeddings through `client.openai()` and LangChain.js; the decision loop with an Operator acting; typed decisions with an Operator acting; and the refusals. The development environment SHALL be locked by `package-lock.json` and installed with `npm ci`. |
| NODE-13 | `security/threat-model.md` SHALL describe the Node SDK as a client entry point. TODO.md SHALL list what this spec left out. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| NODE-1 | `connection.test.ts`: as a logged-in person, two requests 6 s apart succeed, which undici's 4 s default would break. Unit tests: `ANET_SOCKET` is honoured, and a missing socket rejects with an `AnetError` naming the path. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `a person's session outlives an idle connection` (two `status()` calls 6 s apart as the logged-in Engineer, then an OpenAI call as the person). Unit: `the socket is the argument, then the variable, then the default` and `a missing socket is an AnetError naming it` (status null, the path in the message, the system error as `cause`). |
| NODE-2 | `connection.test.ts`: after `login`, `status()` and an OpenAI call succeed as the person. A wrong password rejects with status 401. As the bound program, `decide` works and `act` is refused with 403. Unit test: the fetch wrapper sends only the logged-in person's token. | Run 2026-11-16 on macOS arm64 against a real service on the test models: the same test logs in and out; `refusals are AnetErrors with the service code` (a wrong password is 401); in the decision loop the bound program decides and its `act` is refused with 403. Unit: `the fetch sends only the logged-in person's token` and `the fetch refuses a Request, whose own headers would pass unchecked`. |
| NODE-3 | `chat.test.ts`: through `client.openai()`, a completion, a stream to its finish reason, and a required tool call. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `the program chats, streams and calls a tool` (a completion within 12 tokens, a stream to its finish reason, a required `get_weather` call). |
| NODE-4 | `decisions.test.ts`: the task is listed and loaded, a case goes to a person, its explanation is written, an Operator reassigns it, and an Observer's `records()` holds the decision and the action. | Run 2026-11-16 on macOS arm64 against a real service on the test models, the sensor task and the explanation model (`cargo test -p anet-serve --test sdk_decisions -- --ignored`): `a case goes to a person who acts, and the records hold it` lists and loads the task, a calm case goes to a person, its explanation is written, an Operator reassigns it to "night shift", and an Observer's `records()` holds the decision with `sent_to_person` and the action. |
| NODE-5 | `typed.test.ts`: a choice, a yes-or-no and a score, built with the helpers, are answered. An Operator confirms one answer, while the program is refused with 403. The model is unloaded. Unit test: the helpers build what the service reads. | Run 2026-11-16 on macOS arm64 against a real service on the test models and Largha (`--test typed -- --ignored the_node_sdk_decides_typed`): `three questions are answered and one answer is acted on` (a choice, a yes-or-no and a score built with the helpers; the program refused 403; an Operator confirms; the model unloaded). Unit: `questions are built as the service reads them`. |
| NODE-6 | The same tests read every field of `Decision`, `Explanation` and `TypedDecision`. Unit tests: a missing field or an unknown route, outcome or type is refused. | The decision and typed tests read every field. Unit: `answers missing a field or naming an unknown value are refused`. Found while running: a score's `legend` is an object of three entries, not a list; the test reads it as the API sends it. |
| NODE-7 | Unit tests on the four error bodies the Python SDK's tests use, and on a plain body. Integration test: an unknown task gives the service's code and message. | Run 2026-11-16: unit `every error shape gives the service code and message` (the OpenAI, Responses, Messages and typed shapes, and a plain body). Integration: `refusals are AnetErrors with the service code` (an unknown task gives its status and the service's code). |
| NODE-8 | Unit tests: `reassign` without an assignee, an assignee with `confirm` and an unknown action are each refused, with no request sent. | Run 2026-11-16: unit `actions are checked before anything is sent` and `names in paths are escaped`. |
| NODE-9 | `langchain.test.ts`: `ChatAnet` invoke, stream and `bindTools` with a required call. `AnetEmbeddings` `embedDocuments` and `embedQuery` agree with `/v1/embeddings` to a cosine of at least 0.9999, and related texts are closer than unrelated ones. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `ChatAnet invokes, streams and binds tools` (invoke, stream, `bindTools` with a required call) and `LangChain embeddings match the route and mean something` (`embedDocuments` and `embedQuery` agree with `/v1/embeddings` to a cosine above 0.9999; related texts are closer). |
| NODE-10 | Written for Windows. The run is owed on the Windows pass and listed under "Not yet verified" in TODO.md. | Written (`openConnection` passes the pipe path as undici's `socketPath`). The run is owed on the Windows pass (TODO.md, "The Node and .NET SDKs on Windows"). |
| NODE-11 | `npm pack` produces a package with `engines`, the dependency and the optional peers as stated. `tsc --noEmit` is clean. `wc -l` on every source file. Unit test: a child Node process connects, makes one call and exits without calling `close()`. | Run 2026-11-16 with Node 22.22.2 and TypeScript 7.0.2: `npm pack --dry-run` gives `anet` 0.1.0, 9,052 bytes, `dist` only, with `engines.node >=22.19.0`, the one dependency `undici` ^8.12.4 and the three optional peers; `tsc -p tsconfig.json` finds no errors; the longest source file is `src/types.ts`, 234 lines. Integration: `an idle client does not keep the process alive` (a child process connects, calls `status()`, never closes and exits by itself). Node 22.22 stripped the tests' types with no flag, which settles the Risks item. |
| NODE-12 | Ignored tests in the service suite: `the_node_sdk_chats_and_embeds` (`--test embeddings`), the decision loop in its own test binary (the decision runtime loads once per process), and `the_node_sdk_decides_typed` (`--test typed`). Each runs `npm ci` and the SDK's tests for its area. | Run 2026-11-16 on macOS arm64: `the_node_sdk_chats_and_embeds` (5 chat and 1 embedding test), `the_node_sdk_decides_typed` (1) and `the_sdks_run_the_decision_loop` (the Node area, 1) pass, each after `npm ci`; `node --test test/unit.test.ts`: 9. `package-lock.json` is committed. |
| NODE-13 | The diffs of the threat model and of TODO.md. | `security/threat-model.md` (2026-11-16): way in 17 now names the three SDKs, and the token threat names NODE-2. TODO.md: item 10 done, the Windows run listed. |

## Design

**One thin package, as in specs/0055.** The reasons specs/0055 gives for not using LanceDB's Rust core hold unchanged: every model, record and rule lives in the service, and the SDK only carries requests. The protocol is spoken by OpenAI's own `openai` package and by LangChain.js. Our code covers only the transport, the credentials, and the calls that only Antinet has.

**The transport is a `fetch`.** The client builds one undici `Agent` with these settings:
- `connect.socketPath` set to the socket or pipe;
- `connections: 1`;
- `connectTimeout` of 10 s;
- `headersTimeout` and `bodyTimeout` of 600 s, the Python SDK's bound for generation and blocking explanations on the CPU floor;
- `keepAliveTimeout` and `keepAliveMaxTimeout` of 2 147 483 647 ms. That is about 24.8 days, the longest delay a Node timer holds; undici refuses an infinite value, and a larger one would overflow Node's timer and fire at once.

Around undici's own `fetch` the client builds one function. It removes `authorization` and `x-api-key`, adds the logged-in person's bearer token if there is one, and passes the `Agent` as the dispatcher. That function is the whole transport:
- the client's own calls use it;
- `client.openai()` hands it to `new OpenAI({ baseURL: "http://anet/v1", apiKey: "anet", fetch, maxRetries: 0 })`;
- the LangChain.js classes pass it through `configuration`.

The placeholder key `anet` satisfies the `openai` package's demand for a key, and never leaves the process, because the function strips it. The function strips any key the package reads from the environment, such as `OPENAI_ADMIN_KEY`, in the same way, so a vendor's cloud key can never reach the socket. undici's `fetch` is used rather than Node's built-in one, because a dispatcher from npm undici is only guaranteed to work with its own `fetch`.

**One connection per client.** Requests on one client queue on its one connection. A program that wants parallel calls opens more clients, and each costs one connection. If the service closes the connection, undici reconnects. A person's next request is then refused with 401 and rejects as an `AnetError`; it is never retried. undici unreferences an idle socket, so a script that forgets `close()` still exits (NODE-11).

**Routes once.** Each route is one function that returns a `Call`: the method, the path with its segments percent-encoded, the body, and a reader for the answer. The client's methods each send a `Call`, so the route table exists once, as in `anet/_routes.py`.

**Strict results.** `Decision`, `Explanation`, `TypedDecision` and `TypedAnswer` are read-only TypeScript types. Each is built by a reader that checks every required field and every enumerated value, and throws on anything else. A typed answer's `value` is a `string` for a choice and a `number` for a score or a yes-or-no, as the API's own types define it.

**Errors.** `AnetError extends Error` with `status`, `code` and `message`. The error-shape reader is a line-for-line port of `anet/_errors.py`. A failure of undici's `fetch` ("fetch failed", with the system error as its cause) is wrapped in an `AnetError` that names the socket path and the cause. Errors from inside `client.openai()` stay the `openai` package's own errors, as in Python.

**LangChain.js.** `ChatAnet extends ChatOpenAI`, and `AnetEmbeddings extends OpenAIEmbeddings`. Each constructor takes an optional `client` and the usual LangChain fields. It then fills `configuration` with the base URL, the placeholder key and the client's `fetch`, and sets `maxRetries: 0`. Tool binding, structured output and streaming are LangChain's own code. The subpath export keeps `@langchain/*` out of the import graph of a vendor that does not use them.

**Build and tests.** These choices keep the development dependencies to TypeScript itself; no bundler and no test framework is installed:
- `tsc` compiles `src` to `dist` with declarations.
- `tsconfig` sets `erasableSyntaxOnly` and `rewriteRelativeImportExtensions`, so the tests run on the source through Node's own type stripping, with `node --test`.
- `package-lock.json` is committed.

The service suite's helper that runs an SDK's tests (`run_python_sdk` in `anet-serve/tests/common`) becomes one `run_sdk` for Python, Node and .NET (specs/0057). That is one function rather than three copies; the Python suites run as before.

**Alternatives considered:**
- *Node's `http` module with `socketPath` and our own `fetch` adapter.* Not chosen. It would reimplement `Response`, streaming bodies and abort handling, which undici's `fetch` already does correctly.
- *Node's built-in `fetch` with an npm undici dispatcher.* Refused, because of the version mismatch described above.
- *A native core through napi-rs, as LanceDB has.* Not chosen, for the reasons in specs/0055.
- *Our own chat model on `BaseChatModel`.* Not chosen. It would reimplement message conversion, tool calls and streaming that `@langchain/openai` already does against the same protocol.
- *A connection per request.* Not chosen. A person's session would never survive, and every request would write a program login event.

**Reversible:** the CommonJS build and support for other runtimes can be added later behind the same exports.

## Risks and open questions

- Windows pipes are untested here (NODE-10). Whether libuv waits for a busy pipe instance is the first thing to check on the Windows pass.
- `ChatAnet` depends on `@langchain/openai` continuing to pass `configuration` to its client. The peer dependency pins major version 1.
- Node 22.19 is the floor because undici 8 needs it. A vendor on an older Node 22 must upgrade, a minor release within the same LTS line.
- The npm name is undecided until publishing.
- The tests rely on Node 22.18 and later stripping TypeScript types with no flag. This is from memory, not read, so it is confirmed on the first run. If it is wrong, the tests run on the compiled `dist` instead.

## Status log

- 2026-11-16: Drafted after reading `openai-node`, undici, LangChain.js's OpenAI provider, ollama-js and LanceDB's Node package, all cloned into `vendor/` for this spec (the commits are in Context).
- 2026-11-16: Approved by Ibrahim Rayamah ("Approve both").
- 2026-11-16: Implemented as the evidence rows record. Decisions in implementation: TypeScript 7.0.2 (the current release) with `rewriteRelativeImportExtensions`, so the tests run on the source; `client.openai()` passes `adminAPIKey`, `organization` and `project` as null, so the OpenAI client reads no key from the environment; the shared runner `anet-serve/tests/common/sdk.rs` replaces `run_python_sdk`, and the decision loop runs all three SDKs on one service in `sdk_decisions.rs` (formerly `python_sdk_decisions.rs`). Owed: the Windows run.
- 2026-11-17: First Windows run (NODE-10), on the MSI PC (Windows 11 Pro 22631, Intel Core i5-11400H), over the named pipe through the service's Rust suites with `--ignored`, Node.js 22.23.5 LTS (the official Windows zip, its SHA-256 checked against nodejs.org's SHASUMS256.txt): chat 6 of 6, embeddings 1, typed 1 and the decision loop pass. The service's runner called `npm`, which on Windows is the batch file `npm.cmd` that Rust's `Command` runs only by its full name; `tests/common/sdk.rs` now names it so there. New test `test/chat/busy.test.ts`: 24 clients, each with a connection of its own, ask for the status at once, and all are served, so libuv's pipe connect waits for a busy instance (it was not instrumented to show how many waited). `unit.test.ts` failed on Windows because it built a regular expression from a path whose backslashes became escapes; it now compares the text. `npm run check` and `npm run test:unit` (9 of 9) pass.

# 0057 The .NET SDK

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | MVP item 10 in TODO.md, its C# half: the surface of the Python SDK (specs/0055) for vendors who build on .NET. AGENTS.md section 3 (the operator decides, and overriding takes one call), section 2 (every caller authenticates) |
| Affects | `sdk/dotnet` (new projects `Anet` and `Anet.Tests`); `anet-serve/tests` (the ignored tests that run the SDK's suites against a real service, through the shared runner of specs/0056); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16 ("Approve both") |

## Problem and outcome

Much of the industrial and data-sensitive software Antinet's vendors ship runs on Windows and is written in C#. A .NET developer meets the same wall as the Python and Node developers:
- the service speaks over a named pipe or a Unix socket, not TCP;
- a person's session lives on one connection;
- a program is known by its account, not a key.

.NET adds two traps of its own. `HttpClient` drops an idle pooled connection after one minute, which ends a person's session. Every request times out at 100 seconds, which a long generation or a blocking explanation on the CPU floor can exceed.

Outcome: `dotnet add package Anet`, then

```csharp
using Anet;

await using var client = AnetClient.Connect();
IChatClient chat = client.ChatClient("qwen3");
var reply = await chat.GetResponseAsync("Summarise this shift's report.");
Decision decision = await client.DecideAsync("inspection", item);
```

`IChatClient` and `IEmbeddingGenerator` are what Semantic Kernel, Microsoft's agent frameworks and most .NET AI code consume. `client.OpenAI()` gives the official OpenAI client for anything else. All of it works on Windows and Linux, with errors that say what the service refused and why.

## Intent

A small .NET library gives vendors the local service the way .NET expects it: Microsoft.Extensions.AI's chat and embedding interfaces and the official OpenAI client over the pipe or socket, plus typed calls for what only Antinet has. The surface is the Python SDK's, in .NET conventions.

## Context

- **The service and the Python SDK.** The facts about the service in specs/0055 Context hold unchanged. The Python SDK's surface, single pinned connection, credential stripping and route table are the design this spec follows, as specs/0056 does for Node.
- **The OpenAI .NET library.** Read from source, `vendor/openai-dotnet` at commit 08f6467 (2026-11-11), NuGet 2.15.0, on 2026-11-16:
  - It targets `net10.0`, `net8.0` and `netstandard2.0`, on System.ClientModel 1.16.0.
  - `OpenAIClientOptions` derives from System.ClientModel's `ClientPipelineOptions`. It adds `Endpoint`, and inherits `Transport`, `RetryPolicy` and `NetworkTimeout`.
  - Each client has constructors that take an `ApiKeyCredential`, and constructors that take an `AuthenticationPolicy` instead of a key (`OpenAIClient`, `ChatClient`, and the others).
  - Measured 2026-11-16, building against 2.15.0: the `AuthenticationPolicy` constructors are marked experimental (diagnostic `OPENAI001`, "for evaluation purposes only and is subject to change or removal"), so a build that treats warnings as errors refuses them. The `ApiKeyCredential` constructors are stable.
  - Its README gives an `HttpClient` to the library with `Transport = new HttpClientPipelineTransport(httpClient)`.
- **`AuthenticationPolicy`.** Cited, Microsoft's System.ClientModel 1.16.0 API reference: it is a public abstract `PipelinePolicy` with a public constructor, so a library may supply its own.
- **Microsoft.Extensions.AI.** Read from source, `vendor/extensions` at commit e29d20a (2026-11-12), Microsoft.Extensions.AI.OpenAI 11.0.0, built against OpenAI 2.14.0, on 2026-11-16:
  - `OpenAIClientExtensions` turns OpenAI clients into the shared interfaces: `AsIChatClient(this ChatClient)`, `AsIChatClient(this ResponsesClient)` and `AsIEmbeddingGenerator(this EmbeddingClient, int? defaultModelDimensions)`.
  - These interfaces are .NET's counterpart to LangChain's chat and embedding models.
- **A model for the shape.** Read from source, `vendor/OllamaSharp` at commit a82dd46 (2026-11-11), NuGet 5.5.2, on 2026-11-16. It is a widely used client for a local model service: one client class implements `IChatClient` and `IEmbeddingGenerator` beside its own service-specific calls, the split this SDK needs for the decision loop and typed decisions.
- **.NET's HTTP stack.** Cited, Microsoft's .NET API reference and its guide "Inter-process communication with gRPC":
  - `SocketsHttpHandler.ConnectCallback` returns the stream for each new connection. The guide uses it with a `UnixDomainSocketEndPoint`, and with a `NamedPipeClientStream` on Windows.
  - `NamedPipeClientStream.ConnectAsync(timeout)` waits while every instance of the pipe is busy.
  - `MaxConnectionsPerServer` limits connections.
  - `PooledConnectionIdleTimeout` defaults to one minute, and accepts `Timeout.InfiniteTimeSpan`.
  - `HttpClient.Timeout` and `ClientPipelineOptions.NetworkTimeout` each default to 100 s.
- **.NET support.** Cited, the Microsoft .NET blog (2026-06-29): .NET 8 and .NET 9 reached end of support on 2026-11-10. .NET 10 is the current LTS, supported to 2028-11-14.
- **Here.** Measured, 2026-11-16: the .NET 10 SDK 10.0.404 is installed in `~/.dotnet` on this Mac and builds and runs a console app.

## Scope

In:
- The library `Anet` under `sdk/dotnet`.
- `AnetClient.Connect()`, finding the pipe or socket the way the CLI does.
- Logging a person in and out on the client's one connection, and program identity with no login.
- `client.ChatClient(model)` and `client.EmbeddingGenerator(model)` as Microsoft.Extensions.AI interfaces.
- `client.OpenAI()`, returning the official OpenAI client.
- Models and status.
- The decision loop: tasks, decide, explanation, act and records.
- Typed decisions with question helpers.
- One exception type.
- A locked restore, and tests against a real service.

Out:
- **.NET Framework 4.x and `netstandard2.0`.** Neither has `SocketsHttpHandler.ConnectCallback`, so neither can carry HTTP over a pipe without our own HTTP/1.1 client; see Risks.
- **A Semantic Kernel package.** Semantic Kernel consumes `IChatClient` directly.
- **An Anthropic helper**, as in specs/0055.
- **Administration**, which is done with the CLI.
- **Publishing to NuGet**, a release step.
- **Synchronous calls.** .NET I/O APIs and Microsoft.Extensions.AI are asynchronous.
- **Native AOT and trimming support.**

## Requirements

| ID | Requirement |
|---|---|
| CS-1 | `AnetClient.Connect(string? socket = null)` SHALL connect to `socket`, else `ANET_SOCKET`, else `\\.\pipe\anet` on Windows and `/var/run/anet/anet.sock` elsewhere. Each client SHALL hold exactly one connection. While the client is open, that connection SHALL be closed only by the service, never by the client for being idle, so a person's session lives as long as the client. The client SHALL implement `IDisposable` and `IAsyncDisposable`. Disposing it SHALL close the connection. |
| CS-2 | `LoginAsync(name, password)` SHALL log the person in on the client's connection. Every later request through the client SHALL carry that person's token and no other credential, including requests from the objects the client hands out (CS-3, CS-4). Without a login, requests SHALL carry no credential, so the service knows the caller by its bound account. `LogoutAsync()` SHALL end the session. |
| CS-3 | Withdrawn 2026-11-16, replaced by CS-15: the key-less constructor it needed is experimental in OpenAI 2.15.0. |
| CS-4 | `client.ChatClient(model)` SHALL return an `IChatClient`, and `client.EmbeddingGenerator(model)` an `IEmbeddingGenerator<string, Embedding<float>>`, both over the client's connection and built with Microsoft.Extensions.AI.OpenAI's adapters. |
| CS-5 | The client SHALL offer `ModelsAsync`, `LoadModelAsync`, `UnloadModelAsync`, `StatusAsync`, `TasksAsync`, `LoadTaskAsync`, `UnloadTaskAsync`, `DecideAsync(task, case)`, `ExplanationAsync(task, decisionId)`, `ActAsync(task, decisionId, action, assignee, comment)` and `RecordsAsync(fromSeq, toSeq)`. Every method SHALL take a `CancellationToken`. |
| CS-6 | The client SHALL offer `TypedModelsAsync`, `LoadTypedAsync`, `UnloadTypedAsync`, `DecideTypedAsync(model, state, questions)` and `ActTypedAsync(model, decisionId, action, assignee, comment)`. `Question.Choice(...)`, `Question.Score(...)` and `Question.YesOrNo(...)` SHALL build the three question types the service accepts. |
| CS-7 | `DecideAsync` SHALL return a `Decision`, `DecideTypedAsync` a `TypedDecision` and `ExplanationAsync` an `Explanation`, as immutable records with the fields of specs/0055 PY-6 in .NET naming. Each SHALL be read strictly from the service's JSON. IF a required field is missing, or the route, outcome or question type is unknown, THEN the call SHALL throw. `Action` SHALL be an enum of `Confirm`, `Dismiss` and `Reassign`. |
| CS-8 | WHEN the service answers with a status other than 2xx, the SDK SHALL throw an `AnetException` carrying the status, the service's code and its message, read from whichever error shape the route uses. WHEN a connection to the pipe or socket fails, it SHALL throw an `AnetException` naming the path, with the cause as its inner exception. No call SHALL return a default value in place of an answer. |
| CS-9 | `ActAsync` and `ActTypedAsync` SHALL require `assignee` for `Reassign` and refuse it otherwise, before anything is sent. |
| CS-10 | WHERE the platform is Windows, the client SHALL reach the named pipe through `ConnectCallback` with a `NamedPipeClientStream`, waiting up to the connect timeout while every instance is busy. |
| CS-11 | Every request SHALL be bounded by 600 s by default, and connecting by 10 s, matching the Python SDK. Both SHALL be settable in `AnetClientOptions`. |
| CS-12 | The library SHALL target `net10.0` with nullable reference types on and warnings treated as errors. Its only direct package dependencies SHALL be `OpenAI` 2.15 and `Microsoft.Extensions.AI.OpenAI` 11.0. Every source file SHALL be 500 lines or fewer. Restores SHALL use committed `packages.lock.json` files in locked mode. |
| CS-13 | The SDK's tests SHALL run against a real service started by the service's own test suites, covering the cases specs/0055 PY-12 covers: chat, streaming, tool calls and embeddings through `IChatClient`, `IEmbeddingGenerator` and `client.OpenAI()`; the decision loop with an Operator acting; typed decisions with an Operator acting; and the refusals. |
| CS-14 | `security/threat-model.md` SHALL describe the .NET SDK as a client entry point. TODO.md SHALL mark item 10 done once this spec and specs/0056 are both implemented, and SHALL list what they left out. |
| CS-15 | `client.OpenAI()` SHALL return an `OpenAIClient` built only with stable (non-experimental) constructors, whose requests go to `/v1` through the client's connection, with retries off. It SHALL be given the placeholder key `anet`, and no key, placeholder or real, SHALL reach the service. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CS-1 | `ConnectionTests`: as a logged-in person, two requests 61 s apart succeed, which the one-minute default would break. Unit tests: `ANET_SOCKET` is honoured, and a missing socket throws an `AnetException` naming the path. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `APersonsSessionOutlivesAnIdleConnection` (two `StatusAsync` calls 61 s apart as the logged-in Engineer, then a chat as the person). Unit: `TheSocketIsTheArgumentThenTheVariableThenTheDefault` and `AMissingSocketIsAnAnetExceptionNamingIt` (status null, the path in the message, the `HttpRequestException` inside). |
| CS-2 | `ConnectionTests`: after `LoginAsync`, `StatusAsync` and a chat call succeed as the person. A wrong password throws with status 401. The bound program decides, and its `ActAsync` is refused with 403. Unit test: the credential handler sends only the logged-in person's token. | Run 2026-11-16 on macOS arm64 against a real service on the test models: the same test logs in and out; `RefusalsAreAnetExceptionsWithTheServiceCode` (a wrong password is 401); in the decision loop the bound program decides and its `ActAsync` is refused with 403. Unit: `OnlyTheLoggedInPersonsTokenReachesTheWire`. |
| CS-3 | Withdrawn; see CS-15. | None. |
| CS-4 | `ChatTests`: through `IChatClient`, `GetResponseAsync`, `GetStreamingResponseAsync` to its finish reason, and a required tool call. `EmbeddingTests`: `GenerateAsync` agrees with `/v1/embeddings` to a cosine of at least 0.9999, and related texts are closer than unrelated ones. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `TheProgramChatsStreamsAndCallsAToolThroughTheChatClient` (`GetResponseAsync` within 12 tokens, `GetStreamingResponseAsync` to its finish reason, a required `get_weather` call as `FunctionCallContent`) and `TheGeneratorMatchesTheRouteAndMeansSomething` (`GenerateAsync` agrees with the OpenAI client's embeddings to a cosine above 0.9999; related texts are closer). The first run found the service dropping the bound the .NET client sends (`max_completion_tokens`): 43 s for a 12-token request. specs/0058 fixed it, and the rerun took 7.3 s within the bound. |
| CS-5 | `DecisionTests`: the task is listed and loaded, a case goes to a person, its explanation is written, an Operator reassigns it, and an Observer's `RecordsAsync` holds the decision and the action. | Run 2026-11-16 on macOS arm64 against a real service on the test models, the sensor task and the explanation model (`--test sdk_decisions -- --ignored`): `ACaseGoesToAPersonWhoActsAndTheRecordsHoldIt` lists and loads the task, a calm case goes to a person, its explanation is written, an Operator reassigns it, and an Observer's `RecordsAsync` holds the decision and the action. |
| CS-6 | `TypedTests`: a choice, a yes-or-no and a score, built with the helpers, are answered. An Operator confirms one answer, while the program is refused with 403. The model is unloaded. Unit test: the helpers serialise to what the service reads. | Run 2026-11-16 on macOS arm64 against a real service on the test models and Largha (`--test typed -- --ignored the_dotnet_sdk_decides_typed`): `ThreeQuestionsAreAnsweredAndOneAnswerIsActedOn` (the three helpers, the program refused 403, an Operator confirms, the model unloaded). Unit: `QuestionsAreBuiltAsTheServiceReadsThem`. |
| CS-7 | The same tests read every field of `Decision`, `Explanation` and `TypedDecision`. Unit tests: a missing field or an unknown route, outcome or type is refused. | The decision and typed tests read every field. Unit: `AnswersMissingAFieldOrNamingAnUnknownValueAreRefused` (a missing optional number reads as null, never 0). Found while running: a score's `Legend` is an object of three entries. |
| CS-8 | Unit tests on the four error bodies the Python SDK's tests use, and on a plain body. Integration test: an unknown task gives the service's code and message. | Run 2026-11-16: unit `EveryErrorShapeGivesTheServiceCodeAndMessage`. Integration: `RefusalsAreAnetExceptionsWithTheServiceCode`. |
| CS-9 | Unit tests: `Reassign` without an assignee, and an assignee with `Confirm`, are each refused with no request sent. | Run 2026-11-16: unit `ActionsAreCheckedBeforeAnythingIsSent` (and an undefined enum value is refused) and `NamesInPathsAreEscaped`. |
| CS-10 | Written for Windows. The run is owed on the Windows pass and listed under "Not yet verified" in TODO.md. | Written (`Transport.ConnectAsync` with `NamedPipeClientStream`; the platform analyzer passes on the guarded calls). The run is owed on the Windows pass (TODO.md, "The Node and .NET SDKs on Windows"). |
| CS-11 | Unit test: the options' defaults, and that both bounds reach the handler and the pipeline. | Run 2026-11-16: unit `TheBoundsDefaultToThoseOfTheOtherSdks`; integration `ARequestPastItsBoundIsAnAnetException` (a 1 ms bound throws "did not answer within"). The OpenAI pipeline receives the bound as `NetworkTimeout`; its effect on one long stream was not separately measured. |
| CS-12 | `dotnet pack` produces a package whose dependencies are as stated. `dotnet build -warnaserror` is clean. `dotnet restore --locked-mode` succeeds. `wc -l` on every source file. | Run 2026-11-16 with the .NET SDK 10.0.404 (pinned in `global.json`): `dotnet pack` gives `Anet.0.1.0.nupkg`, 28,148 bytes, for `net10.0`, depending only on `OpenAI` 2.15.0 and `Microsoft.Extensions.AI.OpenAI` 11.0.0; the build treats warnings as errors with the `latest-recommended` analyzers and is clean; restores run in locked mode against the committed `packages.lock.json` files (a `win-x64` restore was refused for want of that runtime in the lock, as intended); the longest source file is `Results.cs`, 209 lines. |
| CS-13 | Ignored tests in the service suite: `the_dotnet_sdk_chats_and_embeds` (`--test embeddings`), the decision loop in its own test binary, and `the_dotnet_sdk_decides_typed` (`--test typed`). Each runs `dotnet test` with that area's trait. | Run 2026-11-16 on macOS arm64: `the_dotnet_sdk_chats_and_embeds` (5 chat and 1 embedding test), `the_dotnet_sdk_decides_typed` (1) and `the_sdks_run_the_decision_loop` (the .NET area, 1) pass; `dotnet test --project Anet.Tests --filter-trait Category=unit`: 9. xUnit v3 4.x runs on Microsoft.Testing.Platform, which the .NET 10 SDK requires (`global.json`). |
| CS-14 | The diffs of the threat model and of TODO.md. | `security/threat-model.md` (2026-11-16): way in 17 names the three SDKs, and the token threat names CS-2 and CS-15. TODO.md: item 10 done, the Windows run and the thinking finding listed. |
| CS-15 | `ChatTests`: a completion through `client.OpenAI()`. Unit test: the credential handler removes the placeholder key, and a program's request reaches the inner handler with no `Authorization` and no `x-api-key`. `dotnet build -warnaserror` is clean, so no experimental API is in use. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `TheOpenAiClientCompletesWithItsPlaceholderKeyStripped`. Unit: `OnlyTheLoggedInPersonsTokenReachesTheWire` (the placeholder `Authorization` and `x-api-key` are removed). The warnings-as-errors build is clean, so no experimental API is in use. |

## Design

**One thin library, as in specs/0055 and 0056.** The protocol is spoken by OpenAI's own .NET library and by Microsoft's adapters. Our code covers only the transport, the credentials, and the calls that only Antinet has.

**The transport is one `HttpClient`.** It is built on a `SocketsHttpHandler` with these settings:
- `ConnectCallback` opens the pipe (`NamedPipeClientStream`, asynchronous) or the socket (`Socket` on a `UnixDomainSocketEndPoint`);
- `MaxConnectionsPerServer = 1`;
- `PooledConnectionIdleTimeout` and `PooledConnectionLifetime` set to `Timeout.InfiniteTimeSpan`;
- `ConnectTimeout` from the options.

Every request goes through that one handler:
- the client's own calls;
- `client.OpenAI()`, through `HttpClientPipelineTransport`;
- the Microsoft.Extensions.AI adapters, which are built on that same `OpenAIClient`.

**Credentials in one handler.** A `DelegatingHandler` sits between the `HttpClient` and the `SocketsHttpHandler`. On every request it removes `Authorization` and `x-api-key` and adds the logged-in person's bearer token if there is one. Because it is the last code before the wire, no credential added above it reaches the service.

`client.OpenAI()` is constructed with the placeholder key `anet`, as in the Python and Node SDKs. The credential handler removes it before the wire, so it never leaves the process (CS-15).

**One connection per client.** As in the other SDKs: requests on one client queue on its connection, and a program that wants parallel calls opens more clients. If the service closes the connection, the handler reconnects. A person's next request is then refused with 401 and thrown as an `AnetException`; it is never retried. Retries are switched off in the OpenAI pipeline (`ClientRetryPolicy` with no retries), and the SDK adds none of its own.

**Timeouts.** `HttpClient.Timeout` is infinite, so that `HttpClient` never cuts a stream off at its 100 s default. The bound lives in one place for each path:
- for the client's own calls, a linked `CancellationTokenSource` of 600 s;
- for the OpenAI pipeline, `NetworkTimeout`.

How `NetworkTimeout` treats a long stream is not yet read from System.ClientModel's source. CS-4's streaming test and CS-11 show the behaviour.

**Routes once.** Each route is one static method that returns a `Call<T>`: the method, the path with percent-encoded segments, the body, and a reader. The client sends a `Call<T>`, so the route table exists once.

**Strict results.** The results are `sealed record` types read from `JsonElement` by explicit readers. Each reader checks every required property and every enumerated value, and throws on anything else. A typed answer's value carries `Label` (`string`) for a choice and `Number` (`double`) for a score or a yes-or-no. Exactly one is set, matching the API's own types. JSON serialisation uses System.Text.Json, which is part of .NET.

**Errors.** `AnetException` has `Status`, `Code` and `Message`. The error-shape reader is a port of `anet/_errors.py`. An `HttpRequestException` or `IOException` from connecting becomes an `AnetException` that names the path and keeps the original as its inner exception. Errors from inside `client.OpenAI()` stay `ClientResultException`. Microsoft.Extensions.AI surfaces them unchanged, as it does for every provider.

**Tests.** `Anet.Tests` uses xUnit v3. Each area's tests carry a trait (`chat`, `decisions`, `typed`), and the service suite runs `dotnet test --filter Category=<area>` through the `run_sdk` runner that specs/0056 introduces. Unit tests run with no service.

**Alternatives considered:**
- *Supporting .NET Framework with our own HTTP/1.1 client over a pipe stream, as Docker.DotNet does.* Not chosen for now. It would be a hand-written HTTP client to maintain. It is the first thing to build if vendors on .NET Framework turn out to matter; see Risks.
- *A community LangChain port for .NET.* Not chosen. Microsoft.Extensions.AI is the abstraction Microsoft's own frameworks and the wider ecosystem share.
- *Our own `AuthenticationPolicy`, so that no key exists even in the process.* First chosen, then withdrawn (CS-3). OpenAI 2.15.0 marks those constructors experimental and subject to removal. The stable key constructor with a placeholder gives the same result on the wire.
- *A separate `Anet.Extensions.AI` package.* Not chosen. It would mean two packages for one audience, and the adapters are a small dependency.
- *Targeting .NET 8 as well.* Not chosen. It lost support on 2026-11-10.

**Reversible:**
- A `netstandard2.0` build for .NET Framework.
- Native AOT support through source-generated JSON.

Both can come later behind the same API.

## Risks and open questions

- **.NET Framework 4.x.** A vendor whose product still runs on .NET Framework 4.x cannot use this SDK, because the service has no TCP listener for such a product to reach. The reviewer should decide whether that is acceptable for the MVP. The alternative is a `netstandard2.0` build with its own pipe HTTP client, as weighed in Design.
- **Windows pipes untested here (CS-10).** This matters most for .NET, whose vendors are mostly on Windows.
- **Version gap.** Microsoft.Extensions.AI.OpenAI 11.0 was built against OpenAI 2.14. We pin OpenAI 2.15, a minor release above, and the tests show whether the adapters still hold.
- **The 61-second check.** The CS-1 check makes that test take over a minute. It is the only way to show the one-minute default is beaten.

## Status log

- 2026-11-16: Drafted after reading `openai-dotnet`, Microsoft.Extensions.AI's OpenAI adapters and OllamaSharp, all cloned into `vendor/` for this spec (the commits are in Context), and Microsoft's references on `SocketsHttpHandler` and the .NET support dates.
- 2026-11-16: Approved by Ibrahim Rayamah ("Approve both"). .NET Framework 4.x stays out of scope for the MVP, as Risks proposes.
- 2026-11-16: In implementation, the key-less `AuthenticationPolicy` constructor of OpenAI 2.15.0 turned out to be experimental (`OPENAI001`). CS-3 is withdrawn and CS-15 replaces it: the stable constructor with the placeholder key, which the credential handler strips. Approved by Ibrahim Rayamah ("Placeholder key").
- 2026-11-16: Implemented as the evidence rows record. Decisions in implementation: xUnit v3 on Microsoft.Testing.Platform, which the .NET 10 SDK requires for it, with `global.json` pinning SDK 10.0.404; locked restore turns on once a lock file exists; a request past its bound is an `AnetException`, as the Python and Node SDKs raise for theirs; the .NET tests cannot switch thinking off, because the only way to add `chat_template_kwargs` is experimental (`SCME0001`), which TODO.md records as a finding. The chat test found the dropped response bound that specs/0058 fixed. Owed: the Windows run.
- 2026-11-17: First Windows run (CS-10), on the MSI PC (Windows 11 Pro 22631, Intel Core i5-11400H), over the named pipe through the service's Rust suites with `--ignored`, .NET SDK 10.0.404 installed by Microsoft's `dotnet-install.ps1` (Authenticode signature valid) into a folder of its own: chat 6 of 6, embeddings 1, typed 1 and the decision loop pass. Two test defects found there and fixed: `TheProgramChatsStreamsAndCallsAToolThroughTheChatClient` gave the tool call 64 tokens, which the test model spent thinking (finish `length`, no call), since the Microsoft.Extensions.AI chat client cannot pass `enable_thinking` false as the other SDKs' tests do, so the call now has 512; and `ARequestPastItsBoundIsAnAnetException` timed a status call against a 1 ms bound, which Windows' timer, ticking about every 15.6 ms, let the answer beat, so it now times a load of the unloaded model. New test `ClientsThatFindEveryPipeInstanceBusyAreStillServed`: 24 clients at once, all served through `NamedPipeClientStream.ConnectAsync`.

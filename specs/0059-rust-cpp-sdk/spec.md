# 0059 The Rust and C++ SDKs

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The SDK surface of specs/0055 for vendors who build in Rust and C++, starting with the first customer. AGENTS.md section 3 (the operator decides, and overriding takes one call), section 2 (every caller authenticates) |
| Affects | New crates `anet-client` (the Rust SDK) and `anet-client-c` (its C interface); new `sdk/cpp` (the C header, the C++ wrapper and their tests); `anet-cli` (moves onto `anet-client`; `src/client.rs` is removed); `anet-serve/tests` (the Rust and C++ suites against a real service); `engine/Cargo.toml`; `security/threat-model.md`; `TODO.md`; `README.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16, by delegation ("rust and c++", after "make the decisions as a principal engineer and senior product manager, don't ask me questions") |

## Problem and outcome

The first customer's product is written in Rust and C++. Neither has a way into the service today:
- A Rust developer would have to copy the CLI's private client: one pinned HTTP connection over the socket or pipe. They would then add the routes, the person's login, streaming and the error shapes by hand.
- A C++ developer would have to write an HTTP/1.1 client over a Unix socket or a named pipe, the hardest part of the job, before writing a line of their own feature.

The Python, Node and .NET SDKs do not help either of them.

Outcome:
- In Rust: `anet_client::Client::connect(&ConnectOptions::default())`, then `client.chat(&request)`, `client.decide(task, &case)`, and the rest of the surface the other SDKs have, typed.
- In C++: `#include "anet_client.hpp"`, then `anet::Client::connect()` and the same calls, with RAII and exceptions.
- Both work on Linux and Windows, and every error says what the service refused and why.

## Intent

One Rust crate speaks to the service, and a thin C interface over it gives C and C++ the same client, so the socket, the pipe, the login and the error handling exist once.

## Context

- **The service and the other SDKs.** The facts in specs/0055 Context hold: the routes, program binding by peer account, person tokens valid only on the connection that logged in, and the error shapes. specs/0056 and specs/0057 add that `max_completion_tokens` is read since specs/0058.
- **The CLI's client.** Read from source, `anet-cli/src/client.rs` (210 lines), 2026-11-16. It holds one hyper HTTP/1.1 connection over `tokio::net::UnixStream` or a named pipe, sends the person's token, and streams chat. It has three faults:
  - Windows: it gives up at once when every pipe instance is busy.
  - Error bodies: it turns an error body that is not JSON into `null`.
  - Connection errors: it prints them from library code with `eprintln!`.

  `anet-test-support::connect_local` already waits for a busy pipe (`ERROR_PIPE_BUSY`, 231) by retrying.
- **The answers.** Read from source, `anet-serve/src/api/types.rs`, 2026-11-16:
  - Chat answers carry `id`, `model`, `choices[{index, message{role, content, tool_calls}, finish_reason}]` and `usage`.
  - Stream chunks carry `choices[{index, delta{role, content, tool_calls}, finish_reason}]` and an optional `usage`, and the stream ends with `data: [DONE]`.
  - Embeddings answer `data[{index, embedding}]`.
- **hyper.** Read from source, the workspace's pinned version. A client connection made with `http1::handshake` has no idle timeout of its own: it stays open until either side closes it, so a person's session lives as long as the client.
- **A C interface.** Rust exports `extern "C"` functions from a `cdylib`. A panic must not unwind across that boundary, so each export runs inside `catch_unwind`. The first customer's C++ code already builds with CMake and C++17, which is read from their imported vision tier (`vision/`).

## Scope

In:
- The crate `anet-client`:
  - connect, login and logout;
  - typed chat, streaming chat and embeddings;
  - models, status and tasks;
  - the decision loop with typed results;
  - typed decisions with the question builders;
  - raw JSON and raw-byte requests for any other route;
  - one error type.
- The CLI moved onto `anet-client`.
- The crate `anet-client-c`: a shared library `anet_client` with the hand-written C header `sdk/cpp/include/anet_client.h`.
- The header-only C++17 wrapper `sdk/cpp/include/anet_client.hpp`.
- Tests of both against a real service, and unit tests.

Out:
- **Shipping the C library and headers in the signed engine release.** The release's file list belongs to specs/0054. It is recorded in TODO.md.
- **Publishing the crate to crates.io.**
- **A synchronous Rust API.** Rust callers use tokio, as the engine does; the C interface is the blocking form.
- **Typed C++ result structs.** The C++ wrapper hands back JSON that the Rust layer has already checked. It brings no JSON library of its own, so the vendor parses with theirs.
- **The in-process engine API**, which stays as it is.

## Requirements

| ID | Requirement |
|---|---|
| RS-1 | `Client::connect(&ConnectOptions)` SHALL connect to the options' socket, else `ANET_SOCKET`, else `/var/run/anet/anet.sock` on Unix and `\\.\pipe\anet` on Windows. Connecting SHALL be bounded by 10 s and each request by 600 s by default, both settable. Each client SHALL hold exactly one connection, which the client never closes for being idle. WHERE the platform is Windows, connecting SHALL wait while every pipe instance is busy, until the connect bound. |
| RS-2 | `login(name, password)` SHALL log the person in on the client's connection, and every later request SHALL carry that person's token and no other credential. Without a login, requests SHALL carry no credential. `logout()` SHALL end the session. |
| RS-3 | `chat(&ChatRequest)` SHALL return a typed `ChatCompletion`, and `chat_stream(&ChatRequest)` a `ChatStream` whose `next()` yields typed chunks until the service's `[DONE]`. A `ChatRequest` SHALL carry messages, `max_tokens`, sampling settings, stop strings, a seed, a response format, tools, a tool choice and template settings. IF a stream ends before `[DONE]`, THEN `next()` SHALL return an error, never a silent end. |
| RS-4 | `embeddings(model, texts)` SHALL return one `f32` vector per text, in the order given. |
| RS-5 | The client SHALL offer `models`, `load_model`, `unload_model`, `status`, `tasks`, `load_task`, `unload_task` and `records` as JSON values, and `request_json` and `request_bytes` for any other route. |
| RS-6 | `decide(task, case)` SHALL return a `Decision`, and `explanation(task, id)` an `Explanation` that is either written, with its text, or failed, with the error. `act(task, id, action, comment)` SHALL take an `Action` of `Confirm`, `Dismiss` or `Reassign { assignee }`, so that an assignee can be given only with a reassignment. |
| RS-7 | The client SHALL offer `typed_models`, `load_typed`, `unload_typed`, `decide_typed(model, state, questions)` returning a `TypedDecision`, and `act_typed(model, id, action, comment)`. `Question::choice`, `Question::score` and `Question::yes_or_no` SHALL build the three question types. A typed answer's value SHALL be a label for a choice and a number for a score or a yes-or-no. |
| RS-8 | WHEN the service answers with a status other than 2xx, the call SHALL return `AnetError::Refused` with the status, the service's code and its message, read from whichever error shape the route uses, or the body's text when it is not JSON. A failed connection, a request past its bound and an answer that is not the documented shape SHALL each be an error naming what failed. No call SHALL return a default value in place of an answer, and the library SHALL print nothing. |
| RS-9 | The CLI SHALL use `anet-client` for every call to the service, and `anet-cli/src/client.rs` SHALL be removed. The CLI's existing tests SHALL pass unchanged. |
| CPP-1 | `anet-client-c` SHALL build a shared library `anet_client` whose functions are declared in `sdk/cpp/include/anet_client.h`. Every function SHALL report failure through its return value and an `AnetError` out-parameter carrying the status, the code and the message. No panic SHALL cross the boundary, and a null argument or text that is not UTF-8 SHALL be refused with an error. |
| CPP-2 | The C interface SHALL offer: connect, free, login, logout, a raw request, chat, streaming chat, embeddings, decide, explanation, act, typed decide and typed act, plus the functions that read and free an error and free a returned string. Requests and answers SHALL be JSON text. A typed operation's answer SHALL be the Rust type serialised again after the strict read, so C and C++ receive only answers that passed the checks. |
| CPP-3 | Streaming chat SHALL call a C function pointer once per chunk, on the calling thread, with the chunk's JSON. |
| CPP-4 | `anet_client.hpp` SHALL wrap the C interface for C++17 with no dependency beyond the standard library. `anet::Client` SHALL free its handle when it goes out of scope, and every failure SHALL throw `anet::Error`, carrying the status and the code. An exception thrown by the vendor's stream callback SHALL NOT cross the C boundary: it SHALL be caught and rethrown once the stream has ended. |
| CPP-5 | A C client SHALL be safe to use from any thread, with calls on one client serialised on its connection. |
| RC-1 | The Rust SDK's tests SHALL run against a real service in `anet-serve`'s suites, covering what specs/0055 PY-12 covers: chat, a stream, a tool call and embeddings; a person's session across an idle gap; the decision loop with an Operator acting; typed decisions; and the refusals. The C++ tests SHALL be compiled with warnings as errors and run against a real service for the same areas. |
| RC-2 | `security/threat-model.md` SHALL describe the two SDKs as client entry points and the C boundary. TODO.md SHALL list what this spec left out. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| RS-1 | Real service: a person's two requests 6 s apart. Unit tests: where the socket is found; a missing socket gives `Connect` naming the path; a 1 ms request bound gives `Timeout`. | Not yet run. |
| RS-2 | Real service: after `login`, `status` and a chat run as the person; a wrong password is 401; the bound program's `act` is 403. | Not yet run. |
| RS-3 | Real service: a completion within its bound, a stream to `[DONE]` with a finish reason, and a required tool call. | Not yet run. |
| RS-4 | Real service: the vectors agree with `/v1/embeddings` read as JSON to a cosine of at least 0.9999, and related texts are closer than unrelated ones. | Not yet run. |
| RS-5 | Real service: `models`, `status` and `tasks` answer, and the CLI's routes run through `request_json` and `request_bytes` (RS-9). | Not yet run. |
| RS-6 | Real service: the decision loop: a case goes to a person, the explanation is written, an Operator reassigns it, and an Observer reads the records. Unit tests: the readers refuse a missing field or an unknown route or outcome. | Not yet run. |
| RS-7 | Real service: a choice, a yes-or-no and a score are answered; an Operator confirms one; the model is unloaded. Unit tests: the question builders. | Not yet run. |
| RS-8 | Unit tests on the four error shapes and a plain body. Real service: an unknown task gives its code. | Not yet run. |
| RS-9 | `anet-cli`'s tests pass; `client.rs` is gone. | Not yet run. |
| CPP-1 | C++ test: a null argument and a missing socket each give an error with a message, and nothing crashes. | Not yet run. |
| CPP-2 | The C++ tests call every function in the header against a real service. | Not yet run. |
| CPP-3 | C++ test: a stream gives chunks with text and ends with a finish reason. | Not yet run. |
| CPP-4 | C++ test: a refusal throws `anet::Error` with status 401; an exception thrown inside the stream callback reaches the caller after the stream. | Not yet run. |
| CPP-5 | C++ test: two threads chat on one client at once, and both succeed. | Not yet run. |
| RC-1 | Ignored tests in `anet-serve`: the Rust and C++ areas of `embeddings`, `typed` and `sdk_decisions` pass. | Not yet run. |
| RC-2 | The diffs of the threat model and of TODO.md. | Not yet run. |

## Design

**One implementation.** `anet-client` holds everything:
- the connection;
- the credentials;
- the routes;
- the strict readers;
- the error shapes.

`anet-client-c` is a thin layer of `extern "C"` functions over it. Each owns a single-threaded tokio runtime and blocks on the Rust call. The C++ wrapper is a header over the C functions. The pipe, the busy-pipe wait, the token and the error parsing therefore exist once, and a fix reaches Rust, C and C++ together.

**The connection.** The CLI's client is the base:
- hyper `http1::handshake` over `UnixStream`, or over a named pipe opened with the busy-pipe wait of `anet-test-support`;
- one connection per client.

Methods take `&mut self`, so the borrow checker enforces what the other SDKs document: one request at a time on a client. A program that wants parallel calls opens more clients. If the connection ends, the task that drives it keeps its error, and the next request reports it. The library writes nothing to the terminal.

**Types.** The chat and embedding types are the OpenAI subset the service reads and answers (SRV-10, VEN-12). They are written for the client, rather than shared with `anet-serve`, so that a server change which breaks the wire breaks the client's tests instead of compiling silently on both sides. `Action` is an enum whose `Reassign` variant carries the assignee, so the rule that PY-8 checks at run time is checked by the compiler here. The C layer checks the action name it receives against the same enum.

**JSON across the C boundary.** Structs with fields across a C boundary freeze their layout forever. JSON text with documented fields can grow, which is what an API that will live five years under the Cyber Resilience Act needs. Typed operations still pass through the Rust readers first, so C++ never sees an answer that failed the checks.

**Threads in C.** Each `AnetClient` holds its Rust client behind a mutex. Calls from several threads therefore queue on the one connection instead of racing.

**Streaming in C++.** The wrapper's trampoline catches any exception from the vendor's callback, keeps the first, and ignores later chunks. It rethrows that exception after the stream ends, so the connection is left clean and no C++ exception unwinds through Rust.

**Alternatives considered:**
- *A C++ client of its own on libcurl.* Not chosen. It would be a second implementation of the pipe, the busy wait, the login and the error shapes, maintained twice. curl also has no named-pipe transport.
- *Generating the header with cbindgen.* Not chosen. It adds a build tool under the MPL for about fifteen declarations. The C++ tests call every declared function, so a mismatch fails a test.
- *Typed C structs.* Not chosen, for the layout reason above.
- *Sharing the request and answer types with `anet-serve`.* Not chosen, for the reason under Types.

**Reversible:** typed C++ structs can be added in the header over the same JSON, and a synchronous Rust API can wrap the async one.

## Risks and open questions

- Nothing here has run on Windows. The pipe path is the one `anet-test-support` uses, and it is owed on the Windows pass with the other SDKs.
- Vendors get the C library by building the crate until releases ship it (TODO.md).

## Status log

- 2026-11-16: Written after the first customer's stack turned out to be Rust and C++. Approved by Ibrahim Rayamah by delegation, as the header records.

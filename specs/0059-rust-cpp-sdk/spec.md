# 0059 The Rust and C++ SDKs

| Field | Value |
|---|---|
| Status | Implemented |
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
| RS-1 | Real service: a person's two requests 6 s apart. Unit tests: where the socket is found; a missing socket gives `Connect` naming the path; a 1 ms request bound gives `Timeout`. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `the_rust_client_chats_and_embeds` (a person's two `status` calls 6 s apart, then a chat as the person; a 1 ms request bound gives `AnetError::Timeout`). Unit: `the_socket_is_the_option_then_the_variable_then_the_default` and `a_missing_socket_is_an_error_naming_it`. The busy-pipe wait is owed on Windows. |
| RS-2 | Real service: after `login`, `status` and a chat run as the person; a wrong password is 401; the bound program's `act` is 403. | Run 2026-11-16 on macOS arm64 against a real service on the test models: the same test logs the Engineer in and out; a wrong password is 401; in `the_sdks_run_the_decision_loop` the bound program decides and its `act` is 403, while the Operator's succeeds. |
| RS-3 | Real service: a completion within its bound, a stream to `[DONE]` with a finish reason, and a required tool call. | Run 2026-11-16 on macOS arm64 against a real service on the test models: a completion within 12 tokens, a stream read to `[DONE]` with a finish reason, and a required `get_weather` call. The first run found that a stream ended at `[DONE]` without reading the body to its end, which made hyper close the connection, so the next request failed with "operation was canceled". `ChatStream` now reads to the end (`read_to_end`), and the rerun passes. The CLI's old client had the same flaw in a multi-turn `anet run`. |
| RS-4 | Real service: the vectors agree with `/v1/embeddings` read as JSON to a cosine of at least 0.9999, and related texts are closer than unrelated ones. | Run 2026-11-16 on macOS arm64 against a real service on the test models: the three vectors agree with `/v1/embeddings` read as JSON to a cosine above 0.9999, and related texts are closer. Unit: `embeddings_come_back_in_the_order_asked`. |
| RS-5 | Real service: `models`, `status` and `tasks` answer, and the CLI's routes run through `request_json` and `request_bytes` (RS-9). | Run 2026-11-16 on macOS arm64 against a real service on the test models: `models` lists the test model and `tasks` answers; the CLI's routes run through `request_json` and `request_bytes` (RS-9). |
| RS-6 | Real service: the decision loop: a case goes to a person, the explanation is written, an Operator reassigns it, and an Observer reads the records. Unit tests: the readers refuse a missing field or an unknown route or outcome. | Run 2026-11-16 on macOS arm64 against a real service on the test models, the sensor task and the explanation model: the Rust area of `the_sdks_run_the_decision_loop` (a calm case to a person, the explanation written, the program refused 403, an Operator's `Action::Reassign` with a comment, an Observer's records holding both). Unit: `answers_missing_a_field_or_naming_an_unknown_value_are_refused` and `actions_are_checked_before_anything_is_sent`. |
| RS-7 | Real service: a choice, a yes-or-no and a score are answered; an Operator confirms one; the model is unloaded. Unit tests: the question builders. | Run 2026-11-16 on macOS arm64 against a real service on the test models and Largha: `the_rust_client_decides_typed` (a choice, a yes-or-no and a score built with `Question`; probabilities keyed "0" to "2"; the program refused 403; an Operator confirms with a comment; unloaded). Unit: `questions_are_built_as_the_service_reads_them` and `typed_answers_are_read_strictly`. |
| RS-8 | Unit tests on the four error shapes and a plain body. Real service: an unknown task gives its code. | Run 2026-11-16: unit `every_error_shape_gives_the_service_code_and_message` (four shapes and a plain body, `status()`, `code()` and the display). Integration: an unknown task gives 404 or 503 and the service's code. The library has no `println!` or `eprintln!`. |
| RS-9 | `anet-cli`'s tests pass; `client.rs` is gone. | Run 2026-11-16: `anet-cli/src/client.rs` is removed; `cargo test -p anet-cli` passes (14 unit, `cli` 1, `service` 3, `setup` 4) on the test model. The chat command now streams through `ChatStream`. |
| CPP-1 | C++ test: a null argument and a missing socket each give an error with a message, and nothing crashes. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `the C interface refuses null and a missing socket` (a null name, a null client and `/nowhere/anet.sock` each give an error whose message names the argument or the socket, status 0, and nothing crashes). |
| CPP-2 | The C++ tests call every function in the header against a real service. | Run 2026-11-16 on macOS arm64 against a real service on the test models: the four C++ areas call all 18 exports (`nm` lists 18 `anet_` symbols, and the header declares 18 functions): chat 6 tests, embeddings 1, decisions 1, typed 1. A chat request with a field the client does not read (`stream`) is refused naming it. |
| CPP-3 | C++ test: a stream gives chunks with text and ends with a finish reason. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `the program chats, streams and calls a tool` streams text to a finish reason. |
| CPP-4 | C++ test: a refusal throws `anet::Error` with status 401; an exception thrown inside the stream callback reaches the caller after the stream. | Run 2026-11-16 on macOS arm64 against a real service on the test models: a wrong password throws `anet::Error` with status 401 and an unknown task its code; `an exception in the stream callback reaches the caller` (a `std::domain_error` thrown in the callback is rethrown after the stream, and the next chat on the client answers). |
| CPP-5 | C++ test: two threads chat on one client at once, and both succeed. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `two threads share one client` (two threads chat on one client at once; both answer). |
| RC-1 | Ignored tests in `anet-serve`: the Rust and C++ areas of `embeddings`, `typed` and `sdk_decisions` pass. | Run 2026-11-16 on macOS arm64: `the_rust_client_chats_and_embeds`, `the_cpp_sdk_chats_and_embeds` (C++ chat 6 and embeddings 1), `the_rust_client_decides_typed`, `the_cpp_sdk_decides_typed` (1) and `the_sdks_run_the_decision_loop` (Rust, Python, Node, .NET and C++ on one service) pass; the C++ tests compile with `-std=c++17 -Wall -Wextra -Werror` (and pass `-pedantic` too) with Apple clang 17. `cargo test -p anet-client`: 11 unit tests and the doc example. Clippy with `-D warnings` is clean on `anet-client`, `anet-client-c`, `anet-cli` and `anet-serve`. Because this spec adds two crates, `cargo test --workspace` ran with every test setting: 621 passed and 13 ignored. Five tests failed only for want of their model settings, `ANET_TEST_VISION_MODEL` and `ANET_TEST_F16_GGUF`; they passed when rerun with them (`media` 2, `anet-explain` `vision` 2, `anet-convert` `cli` 5). `cargo deny check`: advisories, bans, licenses and sources ok. |
| RC-2 | The diffs of the threat model and of TODO.md. | `security/threat-model.md` (2026-11-16): way in 17 names the Rust and C++ SDKs, way in 18 is the C interface, and two threats name RS-2 and CPP-1, CPP-4 and CPP-5. TODO.md: the Rust and C++ SDKs done, the release shipping and the Windows run listed. |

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
- 2026-11-16: Implemented as the evidence rows record. Decisions in implementation: the Rust tests run without `--ignored`, because they need no package download; the C library is built into its own target directory (`target/cpp-sdk`) by the C++ runner, so it never waits on the lock of the suite that runs it; the C interface's helpers moved to `support.rs` to keep each file under 500 lines. The tests found the stream-drain bug described under RS-3. Owed: the Windows run, and shipping the library in releases.
- 2026-11-17: First Windows run (RS-1), on the MSI PC (Windows 11 Pro 22631, Intel Core i5-11400H), over the named pipe through the service's Rust suites with `--ignored`, MSVC 19.44: the Rust client passes `the_rust_client_chats_and_embeds`, now with 24 clients connecting at once, all served, and `the_rust_client_decides_typed`. The C++ tests had never been built with MSVC: `tests/common/sdk.rs` now compiles them on Windows with `cl /std:c++17 /EHsc /W4 /WX` against the import library `anet_client.dll.lib`, the program beside `anet_client.dll`, with `_CRT_SECURE_NO_WARNINGS` because MSVC alone deprecates the standard `getenv` the tests read their settings with. The first run found a defect in `anet_client.hpp`: every wrapper passed the C call and its `error` out-parameter as two arguments of `detail::check` or `detail::take`, whose evaluation order C++ leaves open, and MSVC read `error` before the call had written it, so each refusal arrived as status 0 with "the anet library reported a failure without an error" (a wrong password was not 401). Both helpers now take `error` by reference. Chat 6 of 6, embeddings 1, typed 1 and the decision loop pass.

# 0055 The Python SDK

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | MVP item 9 in TODO.md: the socket or pipe transport and login, LangChain chat and embedding classes, typed decisions and the decision loop, for vendors who build in Python. AGENTS.md section 3 (the operator decides, and overriding takes one call), section 2 (every caller authenticates) |
| Affects | `sdk/python` (new package `anet`); `anet-serve/tests` (the ignored tests that run the SDK's suites against a real service); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16, by delegation ("finish steps 7-9 of the mvp ... for the sdk we decided to copy how lancedb made theirs but you feel there a better options go for it with rapt attention") |

## Problem and outcome

A vendor's Python developer who wants a local model inside their product meets a service that does not speak TCP. It listens on a Unix socket or a Windows named pipe, a person's session lives only on the connection that logged in, and a program is known by its operating-system account rather than a key. Stock OpenAI and LangChain clients assume a URL and a key. Getting them to work today means:
- copying the transport trick from our own test script;
- discovering that httpx closes idle connections after five seconds, which silently ends a person's session;
- writing the decision loop and the typed-decision calls by hand from the route tables.

Outcome: `pip install anet`, then

```python
import anet
client = anet.connect()
reply = client.openai().chat.completions.create(model="qwen3", messages=[...])
decision = client.decide("sensor-pattern", case)
```

and `ChatAnet(model="qwen3")` in a LangChain chain. All of it works on Linux and Windows, with errors that say what the service refused and why.

## Intent

A small Python package gives vendors the local service as the Python ecosystem expects it: the official OpenAI SDK and LangChain over the socket or pipe, plus typed calls for what only Antinet has.

## Context

- Read from source, LanceDB (`vendor/lancedb`, commit 2ab103d, 2026-11-15), 2026-11-16. LanceDB is a widely used, well-reviewed project whose Python SDK the user named as the model to follow:
  - The heavy work happens on the client's side: an embedded columnar database, its indexes and its file formats. That work lives in one Rust crate. The Python package is a PyO3 extension built with maturin, `abi3-py310` (`python/Cargo.toml`), with a Python layer on top. The Node package is the same crate through napi-rs. Even the remote client goes through the Rust core.
  - Its Python surface is one entry point, `lancedb.connect(...)`, and its twin `connect_async(...)`. The package is typed (`py.typed`), integrations live under `lancedb.integrations`, extras such as `lancedb[embeddings]` pull in optional dependencies, and it requires Python 3.10 or later.
- Read from our code and tests, 2026-11-16:
  - The service already speaks the OpenAI chat-completions, Responses and embeddings APIs and the Anthropic Messages API. The official OpenAI 3.51.0 SDK reads them over the socket through `httpx.HTTPTransport(uds=...)` with a person's token as `api_key` (`anet-serve/tests/sdk/check_sdks.py`, specs/0050).
  - A program sends no credential. The service binds the connection to the program from its peer account (`login_bound`). A person's token, sent as `Authorization: Bearer` or `x-api-key`, is valid only on the connection that logged in. Each new connection of a program writes a `login_succeeded` event.
  - httpx's default pool keeps an idle connection for five seconds.
  - The embeddings route refuses token-id input. LangChain's `OpenAIEmbeddings` sends token ids unless `check_embedding_ctx_length=False`.
  - The decision loop: `POST /v1/tasks/{task}/decisions` (product program), `GET .../{id}/explanation` (blocks until written), `POST .../{id}/actions` (Operator or Supervisor; programs are always refused) and `GET /v1/records`.
  - Typed decisions are `POST /v1/typed/decide` with questions of type `choice`, `score` and `noul`, acted on at `/v1/typed/decisions/{id}/actions`.
  - Three error body shapes exist: the OpenAI family's `{"error": {"message", "type": <service code>, "code": <status>}}`, the Messages and Responses shapes, and the typed routes' `{"error": <message>, "code": <CODE>}`.
- Read from source, httpx 0.28.1 and httpcore 1.0.9, 2026-11-16:
  - `HTTPTransport` takes `uds=` on Unix.
  - For any other stream, httpcore's `ConnectionPool` and `AsyncConnectionPool` take a `network_backend` whose `connect_*` returns a stream with `read`, `write` and `close`.
  - A Windows named pipe opens as a file (`CreateFile`). `_winapi.WaitNamedPipe` waits for a free instance. asyncio's Proactor loop has `create_pipe_connection`.
- Read from source, langchain-openai 1.8.0, 2026-11-16: `ChatOpenAI` and `OpenAIEmbeddings` take `base_url`, `api_key`, `http_client` and `http_async_client`. `ChatOpenAI` brings tool binding, structured output, streaming and async.

## Scope

In:
- The package `anet` under `sdk/python`.
- `anet.connect()` and `anet.connect_async()`, the socket or pipe found as the CLI finds it.
- Login and logout of a person on the client's one connection, and program identity with no login.
- `client.openai()` returning the official OpenAI client over that connection.
- Models and status.
- The decision loop: tasks, decide, explanation, act, records.
- Typed decisions: models, load, unload, decide, act, with helpers for the three question types.
- Errors as one exception type.
- LangChain's `ChatAnet` and `AnetEmbeddings`.
- A locked development environment and tests against a real service.

Out:
- The Anthropic SDK helper. Anthropic's SDK 2.x takes a client from a different HTTP library, `httpx2`. Vendors who want it pass their own client as `check_sdks.py` does.
- Importing models, settings and vision, which are administration done with the CLI.
- Publishing to a package index, which is a release step (specs/0054's script does not do it yet).
- Node and C# (item 10).

## Requirements

| ID | Requirement |
|---|---|
| PY-1 | `anet.connect(socket=None)` and `anet.connect_async(socket=None)` SHALL connect to `socket`, else `$ANET_SOCKET`, else `/var/run/anet/anet.sock` on Unix and `\\.\pipe\anet` on Windows. Each client SHALL hold exactly one connection, kept open with no idle expiry, so a person's session lives as long as the client. |
| PY-2 | `client.login(name, password)` SHALL log the person in on the client's connection. Every later request through the client, including those of the clients it hands out (PY-3, PY-9), SHALL carry that person's token and no other credential. Without a login, requests SHALL carry no credential, so the service knows the caller by its bound account. `client.logout()` SHALL end the session. |
| PY-3 | `client.openai()` SHALL return an `openai.OpenAI` (an `openai.AsyncOpenAI` from the async client) whose requests go through the client's connection to `/v1`, with retries off. |
| PY-4 | The client SHALL offer `models()`, `load_model(name)`, `unload_model(name)` and `status()`. For the decision loop it SHALL offer `tasks()`, `load_task(task)`, `unload_task(task)`, `decide(task, case)`, `explanation(task, decision_id)`, `act(task, decision_id, action, assignee=None, comment=None)` and `records(from_seq=None, to_seq=None)`. |
| PY-5 | The client SHALL offer `typed_models()`, `load_typed(name)`, `unload_typed(name)`, `decide_typed(model, state, questions)` and `act_typed(model, decision_id, action, assignee=None, comment=None)`. The package SHALL offer `anet.choice(...)`, `anet.score(...)` and `anet.yes_or_no(...)`, which build the three question types the service accepts. |
| PY-6 | `decide` SHALL return a `Decision` with the decision's id, label, attributes, assignee, confidence, threshold, whether it went to a person, and the model and runtime that made it. `decide_typed` SHALL return a `TypedDecision` whose answers carry each question's value, confidence and probabilities where the service gives them, and each answer's decision id. `explanation` SHALL return an `Explanation` that is either written, with its text, or failed, with the error. |
| PY-7 | WHEN the service answers with a status other than 2xx, the SDK SHALL raise `anet.AnetError` carrying the status, the service's code and its message, read from whichever of the service's error shapes the route uses. WHEN a connection to the socket or pipe fails, it SHALL raise `anet.AnetError` naming the path and the cause. No call SHALL return a default value in place of an answer. |
| PY-8 | `act` and `act_typed` SHALL accept only `confirm`, `dismiss` and `reassign`. They SHALL require `assignee` for `reassign` and refuse it otherwise, before sending anything. |
| PY-9 | `anet.integrations.langchain.ChatAnet` and `AnetEmbeddings` SHALL be LangChain chat and embedding models over the service, built on `langchain-openai`'s classes. They SHALL use a given client, or else one program connection of their own for each of sync and async. `AnetEmbeddings` SHALL send text, never token ids. |
| PY-10 | WHERE the platform is Windows, the client SHALL reach the named pipe through httpcore's network-backend interface, sync and async, waiting for a free pipe instance when all are busy. |
| PY-11 | The package SHALL require Python 3.11 or later and depend only on `httpx` 0.28. `openai` SHALL be an extra (`anet[openai]`), and `langchain-openai` and `openai` another (`anet[langchain]`). Every source file SHALL stay at 500 lines or fewer, and the package SHALL be typed (`py.typed`). |
| PY-12 | The SDK's tests SHALL run against a real service started by the service's own test suites: chat, streaming, tool calls and embeddings through `client.openai()` and LangChain; the decision loop with an Operator acting; typed decisions with an Operator acting; and the refusals. The development environment SHALL be locked with `uv`. |
| PY-13 | `security/threat-model.md` SHALL describe the SDK as a client entry point. TODO.md SHALL mark item 9 done and list what this spec left out. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| PY-1 | `test_connection.py`: two requests 6 s apart as a logged-in person succeed, which the five-second default would break. `ANET_SOCKET` is honoured. A missing socket raises `AnetError` naming the path. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `test_a_persons_session_outlives_an_idle_connection` (two calls 6 s apart as a logged-in Engineer, then an OpenAI call as the person); `test_the_socket_is_the_argument_then_the_variable_then_the_default` and `test_a_missing_socket_is_an_anet_error_naming_it` (unit). |
| PY-2 | `test_connection.py`: after `login`, `status()` and an OpenAI call succeed as the person. A wrong password raises `AnetError` with status 401. As the bound program (no login), `decide` works, while `act` is refused with 403 because programs never act. | Run 2026-11-16 on macOS arm64 against a real service on the test models: the same test logs in and out; `test_refusals_are_anet_errors_with_the_service_code` (a wrong password is 401); in the decision loop the bound program decides and its `act` is refused with 403. Unit: `test_the_transport_sends_only_the_logged_in_persons_token`. |
| PY-3 | `test_chat.py`: a chat completion, a stream to its end and a tool call through `client.openai()`; the async twins through `connect_async().openai()`. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `test_the_program_chats_streams_and_calls_a_tool` (a completion, a stream to its finish reason, a required `get_weather` call) and `test_the_async_client_chats`. |
| PY-4 | `test_decisions.py`: tasks listed, the sensor task loaded, a calm case goes to a person, its explanation is written, an Operator confirms it, and `records()` as an Observer holds the decision and the action. | Run 2026-11-16 on macOS arm64 against a real service on the test models, the sensor task and the explanation model (`cargo test -p anet-serve --test python_sdk_decisions -- --ignored`): `test_a_case_goes_to_a_person_who_acts_and_the_records_hold_it` lists and loads the task, a calm case goes to a person, its explanation is written, an Operator reassigns it to "night shift", and an Observer's `records()` holds the decision with `sent_to_person` and the action. |
| PY-5 | `test_typed.py`: a typed model loaded, three questions built with the helpers and answered, an Operator confirms one answer, and the model unloaded. | Run 2026-11-16 on macOS arm64 against a real service on the test models and Largha (`cargo test -p anet-serve --test typed -- --ignored the_python_sdk`): `test_three_questions_are_answered_and_one_answer_is_acted_on` lists, loads, asks a choice, a yes-or-no and a score built with the helpers, has an Operator confirm the choice (the program is refused 403) and unloads. Unit: `test_questions_are_built_as_the_service_reads_them`. |
| PY-6 | The same tests check every field of `Decision`, `TypedDecision` and `Explanation` against the service's JSON. | The same two tests read every field of `Decision`, `Explanation` and `TypedDecision`. Found while running: a yes-or-no (`noul`) answer is a number from 0 to 1, not a boolean, and a score's probabilities are keyed by level; `TypedAnswer.value` and the docs follow the API's own types (`anet-typed-api` `NoulAnswer`, `ScoreAnswer`). |
| PY-7 | Unit tests on the three error shapes, from bodies the service's own tests record. Integration: an unknown task gives the service's code and message. | Run 2026-11-16: unit `test_every_error_shape_gives_the_service_code_and_message` (the OpenAI, Responses, Messages and typed shapes, and a plain body). Integration: `test_refusals_are_anet_errors_with_the_service_code`; the first decision run showed `404 task_not_ready: ... no explanation model is set` raised as `AnetError`. |
| PY-8 | Unit tests: `reassign` without an assignee, an assignee with `confirm`, and an unknown action are refused, with no request sent. | Run 2026-11-16: unit `test_actions_are_checked_before_anything_is_sent`. |
| PY-9 | `test_langchain.py`: `ChatAnet` invoke, stream, `bind_tools` and `ainvoke`; `AnetEmbeddings` `embed_documents` and `embed_query` agree with `/v1/embeddings`. | Run 2026-11-16 on macOS arm64 against a real service on the test models: `test_chat_anet_invokes_streams_and_binds_tools` (invoke, stream, `bind_tools` with a required call), `test_chat_anet_runs_under_asyncio`, and `test_langchain_embeddings_match_the_route_and_mean_something` (`embed_documents` and `embed_query` agree with `/v1/embeddings` to a cosine of 0.9999, and related texts are closer). |
| PY-10 | Written for Windows. The run is owed on the Windows pass, under "Not yet verified" in TODO.md. | Written (`anet/_pipe.py`). The run is owed on the Windows pass (TODO.md). |
| PY-11 | `uv build` makes a pure wheel whose metadata lists the dependencies and extras. `wc -l` on every source file. | Run 2026-11-16: `uv build --wheel` gives `anet-0.1.0-py3-none-any.whl` (12.5 KB) with `Requires-Python >=3.11`, `httpx>=0.28.1,<0.29` and the extras `openai` and `langchain`; `py.typed` is in it. The longest source file is 284 lines. |
| PY-12 | The ignored tests `the_python_sdk_chats_and_embeds` (`--test embeddings`), `the_python_sdk_runs_the_decision_loop` (`--test python_sdk_decisions`, its own process because the decision runtime loads once per process) and `the_python_sdk_decides_typed` (`--test typed`) with the test settings; each runs `uv run --locked --all-extras pytest` on its area and passes. | Run 2026-11-16 on macOS arm64: the three ignored service tests pass (`embeddings` `the_python_sdk_chats_and_embeds`: 6 chat and 1 embedding test; `python_sdk_decisions`: 1; `typed` `the_python_sdk_decides_typed`: 1), and `uv run --locked --all-extras pytest tests/test_unit.py`: 7. `uv.lock` is committed. |
| PY-13 | The threat model's and TODO's diffs. | `security/threat-model.md` (2026-11-16), way in 17 and the token threat; TODO.md, item 9 done. |

## Design

**Why not LanceDB's Rust core.** LanceDB's architecture fits LanceDB. Its client is the database: indexes, file formats and queries run in the caller's process, so one Rust core shared by Python, Node and Java is where its value lies. Antinet's SDK is the opposite case: every model, budget, record and rule lives in the service, and the SDK only carries requests over a socket or a pipe. A Rust core here would add:
- a native build per platform and Python version;
- wheels to sign;
- a second HTTP stack beside the one the OpenAI SDK and LangChain already use;
- a larger SBOM;

and would not remove a line of what vendors call. The transport each language needs is a few dozen lines on its standard HTTP stack:
- httpx with `uds=`, or an httpcore network backend for the pipe;
- Node's `http` with `socketPath`;
- .NET's `SocketsHttpHandler.ConnectCallback`.

So each SDK is a thin native package over the official OpenAI and LangChain clients. The OpenAI protocol is then implemented by OpenAI's own SDK, the most authoritative client there is, and our code covers only the transport and what only Antinet has. What we keep from LanceDB is the surface: one `connect()` with a `connect_async()` twin, typed results, integrations under `anet.integrations`, optional extras, and a recent Python (3.11 or later here, see PY-11). This is reversible: if item 10 shows the three SDKs drifting, a shared core can come later behind the same surface.

**One connection per client.** Every `Client` wraps one `httpx.Client` limited to one connection with `keepalive_expiry=None`, so a person's token stays valid for the client's life. Requests on one client queue on that connection; a program that wants parallel calls opens more clients, each a cheap connection. If the service closes the connection, httpx reconnects. A person's next request is then refused with 401, raised as `AnetError`, never retried silently.

**Credentials in the transport.** The transport wraps the inner httpx transport and, on every request, removes `Authorization` and `x-api-key` and adds the person's bearer token if one is logged in. The OpenAI SDK insists on an API key, so `client.openai()` gives it the placeholder `anet`, which never leaves the process. A program's requests therefore carry no credential even through the OpenAI SDK, and a person's token can never be sent to the wrong connection, because only the client that logged in holds it.

**Sync and async without duplicated logic.** Each route is one function in `anet/_routes.py` that returns a `Call` (method, path, body, how to read the answer). `Client` and `AsyncClient` hold one-line methods that send a `Call`, so the route table exists once.

**The pipe.**
- The sync backend opens `\\.\pipe\anet` with `open(..., "r+b", buffering=0)`. When all instances are busy (`ERROR_PIPE_BUSY`), it waits with `_winapi.WaitNamedPipe` and retries once.
- The async backend uses the Proactor loop's `create_pipe_connection` with a `StreamReader`.
- A pipe read has no timeout of its own. The service's own bounds end every request, and the limitation is stated in the docstring.

**LangChain.**
- `ChatAnet` subclasses `ChatOpenAI`. A before-validator fills `base_url`, the placeholder key, `max_retries=0` and the two HTTP clients from the given `anet` clients, or from new program clients. Tool binding, structured output and streaming are therefore LangChain's own code.
- `AnetEmbeddings` subclasses `OpenAIEmbeddings` with `check_embedding_ctx_length=False` and `tiktoken_enabled=False`, so text is sent as text.

**Tests are real.** Each area's test is an ignored test in the service suite that already builds that area's site:
- the chat model in `model.rs`;
- the embedding model in `embeddings.rs`;
- the sensor task in `decisions.rs`;
- the typed runner in `typed.rs`.

Each starts the service, then runs `uv run --locked pytest tests/<area>` in `sdk/python` with the socket, the person names and the model names in the environment. Nothing is mocked. The unit tests of error parsing and argument checks run on their own.

**Alternatives considered:**
- *LanceDB's Rust core with PyO3* (above).
- *Our own chat and embedding classes on `BaseChatModel`.* Not chosen. That would reimplement message conversion, tool calls and streaming that `langchain-openai` already does against the same protocol.
- *A connection per request.* Not chosen. A person's session would never survive, and every request would write a program login event.
- *Retrying refused requests.* Refused. A decision must never be made twice, and errors stay explicit.

## Risks and open questions

- Windows pipes are untested here (PY-10). The first run on the Windows pass may change the backend.
- `ChatAnet` depends on `langchain-openai`'s internals staying compatible. The extra pins its major version.
- The SDK is not on a package index yet. Vendors install the wheel the release carries until a publishing step exists.

## Status log

- 2026-11-16: Drafted after reading LanceDB's Python and Node packages, the service's routes and authentication, httpx and httpcore, and langchain-openai. Approved by Ibrahim Rayamah by delegation ("finish steps 7-9 of the mvp ... for the sdk we decided to copy how lancedb made theirs but you feel there a better options go for it"). LanceDB's surface is kept and its Rust core is not, for the reasons in Design, so the user can veto that choice.
- 2026-11-16: Implemented as the evidence rows record. Decisions in implementation: Python 3.11 or later, since `langchain-openai` 1.8 requires it; the chat tests run on the embedding suite's site, which holds both models; the decision suite's site moved into `anet-serve/tests/decision_site` so the SDK's check runs in a process of its own. Owed: the Windows run of the pipe transport.
- 2026-11-16: The decision-loop check moved from `python_sdk_decisions.rs` to `sdk_decisions.rs`, which runs the Python, Node and .NET suites on one service (specs/0056, specs/0057), and `run_python_sdk` became the shared `run_sdk`. Rerun the same day through the new runner: `the_python_sdk_chats_and_embeds` (6 chat and 1 embedding test), `the_python_sdk_decides_typed` (1) and the Python area of `the_sdks_run_the_decision_loop` (1) pass.
- 2026-11-17: First Windows run (Windows 11 Pro 22631, Intel Core i5-11400H, Python 3.12.16 from uv), through the service's suites over the named pipe: `the_python_sdk_chats_and_embeds` and `the_python_sdk_decides_typed` pass (`cargo test -p anet-serve -- --ignored python`). PY-10 found a defect: a sync client that met a busy pipe failed with "[Errno 22] Invalid argument" instead of waiting, because Python's `open` reports `ERROR_PIPE_BUSY` as `EINVAL` and keeps no `winerror`, so the check for the busy error never matched. Fixed within PY-10: the sync backend opens the pipe with `_winapi.CreateFile`, which keeps the Windows error, and waits with `WaitNamedPipe` again until a ten-second deadline, since another client can take the instance the wait reported free. The async backend's wait needed no change: asyncio's own `connect_pipe` (`asyncio/windows_events.py`) retries a busy pipe, so the client's wait is a fallback. New tests `tests/chat/test_busy_pipe.py`: 24 clients, each with a connection of its own, ask for the status at once, sync and async; on Windows the sync test also requires that at least one client waited. Both pass, with the rest of the chat area (8 passed) and the embeddings area. `tests/test_unit.py` failed twice on Windows, before this change as after it: its default-socket check expected the Unix path, and a missing pipe raised Python's `FileNotFoundError` instead of `AnetError`, since the backends let `OSError` through. Both backends now raise `httpcore.ConnectError` naming the pipe, as httpcore's own backends do, so the client's "could not reach the service at" error covers Windows, and the check expects `\.pipenet` there; 7 of 7 pass. The run uses the service's single free pipe instance, so the busy case arises from the burst itself.

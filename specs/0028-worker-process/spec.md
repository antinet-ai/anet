# 0028 Language models in a worker process

| Field | Value |
|---|---|
| Status | Approved |
| Implements | TODO.md "A model worker in its own process" under the serve layer goals; specs/0015 SRV-20 (the engine boundary) and its recorded reversible bet; TODO.md "Operating-system enforcement of the budget" for the language-model part; AGENTS.md section 2 (cap the engine's memory; verify every model before loading it; log every model change) |
| Affects | `anet-host` (new `process.rs`: a process identity and an exit watch); `anet-serve` (`engine.rs` split into shared bookkeeping and two runtimes; new `worker/` module; new binary `anet-worker`; `config.rs`; `service.rs`); `anet-explain` (`llm.rs`: `get_model` split into its authorisation, its load and its record); `anet-trust` (`bundle.rs`: handing a verified bundle's files to a worker; `security_log.rs`: two event kinds); `anet-cli` (`serve --worker`); `anet-audit`; `security/threat-model.md`; `TODO.md`; `README.md` |
| Approved by | Ibrahim Rayamah, 2026-11-10, in reply to the revised draft, with the design and decisions 1 to 4 of Risks as drafted |

## Problem and outcome

A site's language models run inside the service process. That process also holds the site data key, the site signing key once unwrapped, the security log's evolving MAC key, every session token and the decision records' day keys. The code that reads a model file and every prompt is llama.cpp, a large C++ library. A memory fault in it, driven by a signed but malformed model or by a prompt, lands in the address space that holds those keys. A crash in it, or the operating system killing the process for memory, takes logins, the security log and the decision loop down with the model. And nothing outside the engine enforces the memory budget of specs/0004: the engine refuses what its estimate says will not fit, but a wrong estimate is paid for by the vendor's software on the same machine.

The outcome: a site can run its language models in a second process that holds none of those keys and opens none of the engine's state files. Killing that process in the middle of an answer leaves the service answering `GET /health` and logins; the interrupted request gets a 503; the security log holds a record of the exit with its status; and the next request is served by a new worker. Where the operating system offers an unprivileged cap (a Windows job object, a Linux cgroup the site delegated), the worker runs under the engine's memory budget, so an estimate that is wrong ends the worker and not the vendor's software. The load integrity of specs/0002 holds across the process boundary: the worker reads the bytes the service verified, never a path it opens again.

## Intent

Put the language-model runtime behind the engine boundary of SRV-20 in a child process that is given verified files and requests and nothing else, supervised by the service, with the same results as the in-process engine.

## Context

Each fact says whether it was measured, read from source, read from our code, cited or decided. All were checked on 2026-11-10.

### Our code

- Read from our code: `Engine` (`anet-serve/src/engine.rs`) is the one way the service reaches language models: `models`, `load`, `unload`, `unload_idle`, `complete`, `embed`, `pin`, `unpin`, `loaded`. `InProcessEngine` is its only implementation outside the tests; `Service::open_with` takes a constructor for another. About 250 of its lines are bookkeeping that does not touch a model: the catalogue, the estimate of a load, making room, pins, in-flight counts, the keep-alive and the unload record.
- Read from our code: `get_model` (`anet-explain/src/llm.rs`) does five things in one function on a `VerifiedBundle`: it authorises the session for `LoadModel` through the bundle's access control, refuses and records a bundle that is not a base language model, reads the headers and reserves the estimate from the budget, loads the model and its projector through llama.cpp, and records `ModelLoaded` in the bundle's security log. A `VerifiedBundle` carries the store's `Arc<SecurityLog>` and `Arc<AccessControl>`.
- Read from our code: `verify_bundle_file` (`anet-trust/src/store.rs`) gives a language-model file a different guard per platform (specs/0002). On Linux it is a sealed in-memory copy (`memfd` with the shrink, grow, write and seal seals), hashed after sealing and reached through `/proc/self/fd`. On Windows it is the stored file opened with read-only sharing, checked for reparse points and extra links, hashed through that handle, and loaded through it with `load_from_file_ptr`. On macOS it is the stored path, hashed, with only the store directory's privacy keeping it unchanged.
- Read from our code: a completion reaches the API as `anet_explain::chat::Completion`: a one-shot receiver of `Result<CompletionStart, RequestError>` and a `TokenStreamAsync` over an unbounded channel of `WriteOutput` (`Token`, `Done`, `Refused`). Both are public, so another engine can build one. A request carries decoded media (`MediaItem`: RGB bytes or f32 samples), a `SamplerConfig` (serde) with any grammar, template variables and the response cap.
- Read from our code: inference inside one process is serialised by `GLOBAL_INFERENCE_LOCK`, which is what keeps the thread budget of specs/0004 true when two models are loaded.
- Read from our code: the security log has one writer per directory, with an evolving key held in memory (specs/0003), so a second process cannot record into the same chain.
- Read from our code: `anet-host` already holds the engine's operating-system facts (the budget, the private-memory measure, the CPU floor); `rustix`, `libc` and `windows-sys` are already in the workspace.

### Operating systems

- Cited (`proc(5)`, `/proc/[pid]/stat` field 22, `starttime`; `pidfd_open(2)`, Linux 5.3; `poll(2)`): a process ID alone names whichever process holds it now. The ID together with the start time names one process for the life of the boot, and a pidfd becomes readable when that process exits.
- Cited (macOS `libproc.h`, `proc_pidinfo` with `PROC_PIDTBSDINFO`; `kqueue(2)`, `EVFILT_PROC` with `NOTE_EXIT`): the same pair exists on macOS as the start time in `proc_bsdinfo`, and a kqueue reports the exit.
- Cited (the Windows API documentation: `GetProcessTimes`, `OpenProcess`, `WaitForSingleObject`, "Job Objects", `DuplicateHandle`): a process handle gives the creation time and becomes signalled at exit. A process may create a job object without privileges, limit its committed memory with `JOB_OBJECT_LIMIT_JOB_MEMORY`, have it end its processes when the last job handle closes with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, and duplicate one of its own handles into a child it created.
- Cited (Linux kernel `Documentation/admin-guide/cgroup-v2.rst`, "Memory Ownership"): a memory area is charged to the cgroup that instantiated it and stays charged there until it is released. A sealed copy the service creates is therefore charged to the service's cgroup even while only the worker maps it.
- Cited (`unix(7)`, `SCM_RIGHTS`; `memfd_create(2)`, `fcntl(2)` `F_ADD_SEALS`): a descriptor sent over a Unix socket refers to the same open file, and seals belong to the file, so a sealed copy stays sealed in the receiver.
- Read from the Rust standard library documentation: `Stdio: From<OwnedFd>`, so one end of a Unix socket pair can be the child's standard input, and nothing has to tell the child a descriptor number.

### Decided

- Decided by Ibrahim Rayamah, 2026-11-10: the process watch and the worker's lifetime are the engine's own code, written here from the operating systems' documentation.
- Decided 2026-11-04 (specs/0015): llama-server as a child is not adopted; our own runtime in a child is the reversible option behind SRV-20.
- Decided by the author, for the reviewer to confirm or change (Risks, 1 to 4): the service verifies and hands descriptors to the worker; the worker is opt-in; the Linux cap needs a cgroup the site delegated; decision models stay in the service process.

## Scope

In scope: a second `Engine` whose models live in a child process; the worker executable; the channel, its framing and its fuzzing; the hand-over of verified files on Linux, Windows and macOS; supervision in both directions (the service notices the worker's exit, the worker notices the service's); the operating-system cap where it needs no privilege; the security-log records; parity with the in-process engine on the existing engine tests.

Out of scope: decision models on OpenVINO, which stay in the service process (a later spec may move them); sandboxing the worker's file and system-call access (seccomp, Landlock, a restricted token or an AppContainer), which this spec makes possible and does not do; one worker per model; a worker that outlives a service restart; mutual TLS; the in-process Rust API of a vendor's product, which keeps `InProcessEngine`; making the worker the default.

## Requirements

Written in EARS form. **The service** is the process that runs `Service`. **The worker** is the child it starts from the `anet-worker` executable.

| ID | Requirement |
|---|---|
| WRK-1 | `ServeConfig` SHALL name the engine: in process, as today and by default, or a worker with the absolute path of its executable and an optional cgroup directory; `anet serve` SHALL take `--worker <path>` and `--worker-cgroup <directory>`. IF the worker path is relative or is not a regular file, THEN `Service::open` SHALL refuse to start. |
| WRK-2 | WHEN the first language model is loaded, the service SHALL start the worker with a private channel it inherits (one end of a Unix socket pair as its standard input on Unix; its standard input and output pipes on Windows), an environment holding only the tracing variables of specs/0016, and no argument naming a store, a key or a log. No endpoint with a name SHALL exist. |
| WRK-3 | The worker SHALL open no file of the model store, the access store, the security log or the decision records, SHALL receive no site key, session token or password, and SHALL read models only through what the service hands it (WRK-5). |
| WRK-4 | WHEN a load is asked for, the service SHALL do in its own process everything `get_model` does before and after llama.cpp runs: authorise the session, refuse and record a bundle that is not a base language model, check the CPU floor and the thread budget, read the headers, reserve the estimate from the one budget of specs/0004, verify the bundle through the store, and, once the worker reports the model loaded, record `ModelLoaded` with the same fields as today plus the worker's process ID. IF the worker reports a failure, THEN the service SHALL release the reservation and return the failure. |
| WRK-5 | The service SHALL hand the worker the verified files and never a store path it must open again: on Linux the sealed copies, as descriptors sent with `SCM_RIGHTS`; on Windows the pinned handles, duplicated into the worker, which SHALL load through them as specs/0002 WIN-10 requires; on macOS, where the store gives no guard, the verified path. The service SHALL keep its `VerifiedBundle` alive until the worker reports the model unloaded or exits. |
| WRK-6 | Every operation of `Engine` SHALL behave through the worker as it does in process: the listing and its estimates, making room, pins, the keep-alive, completions with history, media, grammars, tools, template variables, the response cap, `fresh_context` and early stop, and embeddings. The refusals of specs/0018 and specs/0026 SHALL arrive as the same `Refusal` values. |
| WRK-7 | The channel SHALL carry frames of at most 64 KiB, each with a request number, a kind and a length checked before the payload is read; a message larger than a frame SHALL span frames and be bounded by the site's `max_request_bytes` and, for media, the bounds of specs/0026. The first frame each way SHALL carry a protocol version, and a mismatch SHALL end the worker. IF the service reads a frame or a message that is malformed, oversized or out of sequence, THEN it SHALL end the worker, fail the requests in flight and record it (WRK-10), because the worker is the less trusted side. |
| WRK-8 | The worker SHALL keep one lifetime state, moving only forward through awaiting the service, serving, draining and stopped, and SHALL admit work only while serving. WHEN the channel closes or a shutdown message arrives, it SHALL stop every generation, wait for the work it admitted to release its models, and exit; IF no service attaches within ten seconds of its start, THEN it SHALL exit. |
| WRK-9 | The worker SHALL watch the identity of the service, sent in the first frame and checked against the operating system (WRK-14), and WHEN the service has exited it SHALL exit within two seconds, whether or not the channel is still open. |
| WRK-10 | WHEN the worker exits or is ended while the service runs, the service SHALL fail every request in flight with 503 `worker_exited`, release every reservation the worker's models held, record `worker_exited` with the exit status, the reason and the models that were loaded, and keep serving. WHEN a later request names a model that was loaded at that moment, the service SHALL start a new worker and load the model again, with its pins, before serving the request. |
| WRK-11 | WHEN a worker starts, the service SHALL record `worker_started` with the process ID, the creation stamp, the SHA-256 of the executable and the cap applied. |
| WRK-12 | WHERE the platform is Windows, the service SHALL place the worker in a job object that limits committed memory to the engine's memory budget and ends the worker when the service's handle closes, before the worker loads anything. WHERE the platform is Linux and the site named a cgroup directory, the service SHALL create a child cgroup there, write the memory budget to its `memory.max`, and move the worker into it before the worker loads anything; IF any of those writes fails, THEN the worker SHALL not be used and the load SHALL be refused naming the file. WHERE no cap applies, `worker_started` SHALL say so. |
| WRK-13 | The worker SHALL run inference under the thread budget and the idle scheduling class of specs/0004, received in the first frame, and SHALL keep its own budget of the same size as a second line behind the service's accounting. |
| WRK-14 | `anet-host` SHALL give a process identity made of the process ID and the operating system's creation stamp for it, and a watch on an identity that reports its exit from the operating system's own notification (a pidfd on Linux, a kqueue on macOS, the process handle on Windows). The watch SHALL read the stamp again after it has acquired its observer, so it never binds to a later process that reused the ID. IF the identity names no process, or a process with another stamp, THEN the watch SHALL refuse it as stale, and SHALL never report a stale identity as an observed exit. |
| WRK-15 | `security/threat-model.md` SHALL describe the worker as a process boundary inside the engine: what it holds, what it can reach under the engine's account, and what a compromised worker can still do. |
| WRK-16 | The in-process engine SHALL keep its behaviour: `get_model` SHALL remain one call with the same signature and records, and the workspace's existing tests SHALL pass unchanged. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| WRK-1 | Unit tests of the configuration and the command line; a relative path and a directory are refused. | None; not implemented. |
| WRK-2 | A test reads the worker's command line and environment from the operating system after a load; on Linux it lists `/proc/<pid>/fd` and finds the socket and no listening socket. | None. |
| WRK-3 | On Linux a test resolves every entry of `/proc/<pid>/fd` of a worker with a loaded model and finds none under the store, the access store, the log or the records; read from the code: the worker's `main` takes no path. | None. |
| WRK-4 | The security log is read back after a worker load and holds the same `access_permitted`, `bundle_verified` and `model_loaded` records as an in-process load, the last with the worker's process ID; a load the budget refuses leaves the budget at its earlier figure and starts no worker. | None. |
| WRK-5 | On Linux a test removes the bundle's stored entry file after the service verified it and before the worker loads, and the worker still loads and answers; the worker's `/proc/<pid>/maps` shows the model mapped from a `memfd`. On Windows the same load is owed to the Windows pass. | None. |
| WRK-6 | The engine tests of `anet-serve/tests/model.rs`, `embeddings.rs` and `media.rs` run once per engine, and a completion with a fixed seed gives the same text from both. | None. |
| WRK-7 | Unit tests of the framing; a fuzz target on the frame and message decoder; a test worker that writes a bad frame is ended and the request fails with the record written. | None. |
| WRK-8 | Unit tests of the lifetime's transitions, including that no state is ever left backwards; a test starts the worker executable alone with a closed standard input and sees it exit; another starts it with an open channel that never says hello and sees it exit after the deadline. | None. |
| WRK-9 | A test starts a service in a child process, lets it load a model, kills the service with `SIGKILL` while a grandchild keeps the channel's other end open, and sees the worker gone within two seconds. | None. |
| WRK-10 | A test kills the worker during a streamed answer: the stream ends with the error, `GET /health` and a login still answer, the budget is back at its earlier figure, the log holds `worker_exited`, and the next request is answered by a worker with another process ID. | None. |
| WRK-11 | The log is read back after a load. | None. |
| WRK-12 | On Linux in Docker with a writable cgroup: the worker's `cgroup.procs` membership and `memory.max` are read back, and a worker made to allocate past the cap is ended while the service stays up; an unwritable cgroup directory refuses the load. On Windows the job object's limit is read back with `QueryInformationJobObject`; owed to the Windows pass. | None. |
| WRK-13 | On Linux the worker's compute threads are read from `/proc/<pid>/task/*/sched` as in specs/0004 CAP-6. | None. |
| WRK-14 | Unit tests in `anet-host`: the current process's identity reads the same twice; a watch on a spawned child reports nothing while it runs and its exit after it is killed; an identity with the right ID and a wrong stamp is refused as stale; the identity of a child that was reaped is refused as stale. On macOS and Linux here; the Windows half is owed to the Windows pass. | None. |
| WRK-15 | The threat model's diff. | None. |
| WRK-16 | `cargo test --workspace` with every test setting before and after, the same counts passing. | None. |
| All | `cargo fmt --all`; clippy with `-D warnings` natively and for Windows with cargo-xwin; `cargo test --workspace` on macOS and in the Linux container. | None. |

## Design

**Shape.** The service keeps everything that decides and records. The worker keeps everything that touches llama.cpp. The line between them is the middle of today's `get_model`.

**`anet-explain`.** `get_model` becomes three public steps it still calls in order (WRK-16): `authorize_load(session, &bundle)` (the permit and the role refusal), `load_files(files, device, threads, budget) -> Model` (the headers, the reservation, llama.cpp, the projector), and `record_loaded(&bundle, &facts)`. `load_files` takes a small trait, `ModelFiles`, in place of the bundle: the entry's path, its handle on Windows, a named file's path, and whether the copy is sealed. `VerifiedBundle` implements it; so does `HandedFiles`, which the worker builds from what it received. `Model` keeps the files alive through the trait object where it keeps the bundle today.

**`anet-trust`.** `VerifiedBundle::worker_files()` lends the entry and the projector as descriptors (Linux), handles (Windows) or paths (macOS), without consuming the bundle, so the service holds the verification for as long as the worker holds the model (WRK-5). Two event kinds are added: `WorkerStarted` and `WorkerExited`.

**`anet-host`.** `process.rs` holds `ProcessIdentity { process_id, creation_stamp }` with `current()` and `of_child(&Child)`, and `ProcessWatch::new(identity)` with `has_exited()` and `wait_until(deadline)` (WRK-14). The stamp is field 22 of `/proc/<pid>/stat` on Linux, parsed from after the last closing parenthesis because a process name may hold spaces and parentheses; the start time of `proc_bsdinfo` on macOS; the creation `FILETIME` on Windows. The observer is a pidfd, a kqueue registered for `NOTE_EXIT`, or the process handle. `new` reads the stamp, acquires the observer, and reads the stamp again. Errors are a typed `ProcessWatchError` with `Stale`, `Unsupported` and `Observation` kinds, so a caller can tell "that process is gone" from "this machine cannot say".

**`anet-serve`.** `engine.rs` is split: `ManagedEngine<R: ModelRuntime>` holds the bookkeeping both engines share, `InProcessRuntime` holds today's llama.cpp calls, and `InProcessEngine` becomes `ManagedEngine<InProcessRuntime>` with the same constructor. A new `worker/` module holds `protocol.rs` (the messages and the framing, with no I/O, which is what the fuzz target reads), `transport.rs` (the socket pair or the pipes, `SCM_RIGHTS` and `DuplicateHandle`), `lifetime.rs` (the worker's four states behind one mutex, with a guard each piece of admitted work holds, WRK-8), `supervisor.rs` (start, the cap, exit detection, the records, restart), `runtime.rs` (`WorkerRuntime: ModelRuntime`, which builds a `Completion` from the worker's frames) and `child.rs` (the worker's loop: one reader thread, the chat and embedding workers of `anet-explain`, the lifetime and the watch). The binary `anet-worker` is `child::run()`.

**Messages.** Service to worker: `Hello` (version, budget, threads, the service's identity), `Load` (name, role, device, repack, context size, the files), `Unload`, `Complete`, `Stop`, `Embed`, `Shutdown`. Worker to service: `Ready` (version, the worker's identity), `Loaded` (the projector's facts and the placement) or `LoadFailed`, `Started` or `StartFailed` (a `Refusal` or a text), `Token`, `Done`, `Refused`, `Embedded` or `EmbedFailed`. Bodies are `serde_json`, which both sides already depend on; media and vectors travel as raw frames after their message, not as JSON.

**Trust between the two.** The worker trusts the service: it is started by it and can be reached by nothing else. The service does not trust the worker beyond its answers: every frame is length-checked, every text is bounded, and a fact the worker reports (a projector type, a placement) is recorded as reported and decides nothing.

**Alternatives considered.**

- *The worker opens the store and verifies for itself.* Rejected: it would need the access store and the security log, which have one writer, and it would put the keys back in the process that parses models.
- *The worker seals and hashes its own copy from a store path, against digests the service sends.* It needs no descriptor passing and, on Linux, charges the weights to the worker's cgroup. Not chosen: the worker would need to read the store for ever, which rules out running it later with no file access at all, and every load would hash twice. The reviewer may prefer it (Risks, 1).
- *One worker per model.* It gives a cap per model and returns all memory on unload. Not chosen now: two workers inferring at once break the thread budget unless the service serialises them, which the in-process lock does today. Reversible later behind the same runtime trait.
- *The watch and the lifetime in C++.* Not chosen: the serve layer has no C++ of its own, and a few hundred lines would add a foreign-function seam and a second set of lint and sanitizer rules to it. Rust keeps one toolchain there and reaches the same system calls through `rustix`, `libc` and `windows-sys`.
- *A named endpoint the worker listens on.* Rejected: an inherited channel cannot be found or connected to by any other process, so there is nothing to authenticate.

**Trade-offs made on purpose.** Each token crosses a pipe, which costs microseconds against tens of milliseconds per token. A load sends descriptors and waits for a second process. The Windows half is written from documentation and cannot run here.

**Reversible later.** The engine is a configuration choice, so a site returns to the in-process engine by removing one option. One worker per model, a worker for decision models and a sandbox all attach to `ModelRuntime` and the supervisor without changing the API.

## Risks and open questions

1. **Who makes the sealed copy** is the reviewer's decision. As drafted the service makes it and sends the descriptor, so on Linux the weights are charged to the service's cgroup and the worker's cap covers contexts, caches, compute buffers and repack copies only. The alternative above charges the weights to the worker and costs it permanent read access to the store.
2. **Opt-in or default.** Drafted as opt-in until the Windows pass and an x86 Linux run exist, since nothing of the Windows half can run here.
3. **The Linux cap needs the site.** An unprivileged service cannot create a cgroup unless one was delegated to it (systemd `Delegate=yes` or a directory the site owns). Drafted as: applied when the site names the directory, refused loudly when the directory does not work, absent and recorded as absent otherwise.
4. **Decision models stay in the service process.** The OpenVINO runtime, its signed library bundle and the image check of specs/0005 would need their own hand-over, so the cap does not wrap them yet.
5. **This is the largest change to the engine so far**, an estimated 4,000 lines, and it moves the load path that specs/0002, 0004, 0012, 0022 and 0026 rest on. It competes for time with the checks that are still owed: an x86 run, the Windows pass, continuous integration and the five threat-model findings.
6. **A compromised worker still runs under the engine's account.** It cannot read the keys out of the service's memory, but it can read any file that account can read until a sandbox spec removes that.
7. **Linux 5.3 or later** is needed for the watch (`pidfd_open`); Ubuntu 22.04 and Debian 12 are above it. An older kernel refuses the worker and the site keeps the in-process engine.

## Status log

- 2026-11-10: Draft written from our code (`engine.rs`, `service.rs`, `llm.rs`, `chat.rs`, `bundle.rs`, `store.rs`, `security_log.rs`) and the cited kernel, manual-page and Windows documentation, after Ibrahim Rayamah's instruction to do the worker process first. Reading the load path showed that the watch and the lifetime are a small part of the work and that the rest redraws the load path across three crates, so the draft was stopped here for review instead of being approved by that instruction. Decisions 1 to 4 under Risks are the author's and await the reviewer.
- 2026-11-10: Revised on Ibrahim Rayamah's instruction: the watch and the lifetime are the engine's own code, written in Rust in `anet-host` and `anet-serve`. WRK-8, WRK-9 and WRK-14 and their verification rows changed while the spec is still a draft, the foreign-function crate left the design, and the estimate fell with it.
- 2026-11-10: Approved by Ibrahim Rayamah as the header states ("Approve, build it"). Decisions 1 to 4 under Risks stand as drafted: the service makes the sealed copy and hands the descriptor over, the worker is opt-in, the Linux cap needs a cgroup the site delegated, and decision models stay in the service process. Implementation may start.

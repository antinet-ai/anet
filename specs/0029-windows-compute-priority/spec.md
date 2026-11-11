# 0029 Compute thread priority on Windows

| Field | Value |
|---|---|
| Status | Draft |
| Implements | The rule of specs/0004 that inference never slows the vendor's software, for the compute threads llama.cpp creates on Windows |
| Affects | `engine/patches/llama-cpp-2` (a threadpool on the context); `anet-explain` (`chat.rs`, `budget.rs`); `anet-explain` tests |
| Approved by | Not yet |

## Problem and outcome

A factory PC runs the vendor's software beside the engine. On Linux every compute thread llama.cpp creates for a chat runs in the idle class (specs/0004, CAP-7), so the vendor's software always gets the CPU first. On Windows only the chat worker thread enters background mode (CAP-6); the compute threads llama.cpp creates for each decode run at normal priority, the same as the vendor's software, so a long answer competes with it for the CPU.

Outcome: on Windows every compute thread llama.cpp creates for a chat runs below normal priority, read back from the operating system during a decode, and answers stay what they were.

## Intent

Give llama.cpp's compute threads on Windows the lowest priority llama.cpp can set, through llama.cpp's own threadpool, and prove it by reading the threads' priorities during a decode.

## Context

- Measured on Windows 11 Pro 22631, Intel Core i5-11400H, 2026-11-11 (specs/0004's status log): during `chat::tests::test_context_shift`, sampled every 20 ms, all 9 threads of the test process ran at priority level Normal, base priority 8, including llama.cpp's compute threads.
- Read from llama.cpp at the pinned `llama-cpp-sys-2` 0.1.154 (`ggml/include/ggml.h`): `struct ggml_threadpool_params` has `enum ggml_sched_priority prio`, whose values are `GGML_SCHED_PRIO_LOW` (-1), `NORMAL`, `MEDIUM`, `HIGH` and `REALTIME`; `ggml_threadpool_params_default(n_threads)` fills the rest. `ggml/include/ggml-cpu.h`: `ggml_threadpool_new(params)` creates a pool. `include/llama.h`: `llama_attach_threadpool(ctx, threadpool, threadpool_batch)` makes a context decode on it.
- Read from `ggml/src/ggml-cpu/ggml-cpu.c` at the same version: on Windows each pool thread calls `SetThreadPriority(GetCurrentThread(), p)` with `GGML_SCHED_PRIO_LOW` mapped to `THREAD_PRIORITY_BELOW_NORMAL`; a comment there notes that the process priority class is the application's to set. ggml offers nothing lower than below normal on Windows (no `THREAD_PRIORITY_IDLE`).
- Read from `engine/patches/llama-cpp-2` (the engine's patched copy of 0.1.154): it exposes neither the threadpool nor `llama_attach_threadpool`.
- specs/0004 CAP-7 already holds on Linux and Android through `SCHED_IDLE` inheritance, so this spec does not change those platforms.

## Scope

In: Windows compute threads of the chat runtime (`anet-explain`), in process and in the worker process of specs/0028, which runs the same runtime.

Out: OpenVINO's threads (specs/0005 DEC-11 and its Windows read, which is a separate check); the process priority class, which belongs to the vendor's service configuration; macOS, where whether ggml's threads inherit `QOS_CLASS_BACKGROUND` is unmeasured and is TODO.md's own item; a priority lower than below normal, which ggml does not offer.

## Requirements

| ID | Requirement |
|---|---|
| PRI-1 | WHERE the engine runs on Windows, WHEN a chat context is created, the chat runtime SHALL create a ggml threadpool of the context's thread count with `prio` `GGML_SCHED_PRIO_LOW` and attach it to the context before the first decode, and IF the pool cannot be created or attached, THEN the context SHALL NOT be used for inference. |
| PRI-2 | WHERE the engine runs on Windows, every thread the attached pool creates SHALL run at `THREAD_PRIORITY_BELOW_NORMAL` or lower while it decodes. |
| PRI-3 | The pool SHALL live exactly as long as its context, and its threads SHALL end when the context is dropped. |
| PRI-4 | The answers of the runtime's existing tests SHALL be unchanged by the pool (the greedy sampler gives the same tokens). |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| PRI-1 | A unit test creates a context on Windows and checks the pool is attached; a fault injected into pool creation refuses the context. | Not run. |
| PRI-2 | A Windows test decodes while it enumerates the process's threads (`CreateToolhelp32Snapshot`, `GetThreadPriority` on each thread it did not create before the decode) and finds every new thread at below normal or lower. | Not run. |
| PRI-3 | The same test counts the threads after the context is dropped and finds the pool's threads gone. | Not run. |
| PRI-4 | `test_greedy_sampler_produces_deterministic_output` and every chat test pass on Windows. | Not run. |

## Design

- **The patch.** `engine/patches/llama-cpp-2` gains a safe `LlamaThreadpool` (created from `ggml_threadpool_params_default(n_threads)` with `prio` set, freed with `ggml_threadpool_free` on drop) and `LlamaContext::attach_threadpool(&LlamaThreadpool)` over `llama_attach_threadpool`, with the context holding the pool so it cannot be freed first (PRI-3). It is kept as small as the `load_from_file_ptr` patch and offered upstream the same way.
- **The runtime.** Where the chat worker builds its context (`chat.rs`), on Windows it creates the pool with the context's thread count and attaches it; failure is the same refusal as a failed idle class (CAP-6).
- **Other platforms.** Unchanged: CAP-7's inheritance already covers Linux and Android.

## Risks and open questions

1. **Below normal is the floor ggml gives.** A site that wants idle priority on Windows would need the pool threads' priority set by the engine itself after creation, which ggml does not expose; the reviewer may accept below normal or ask for that.
2. **Speed.** Below normal threads still get the CPU whenever the vendor's software does not want it; the Windows pass measured nothing slower to expect, but the N100 timing should be read again with the pool.
3. **The patch grows.** Each patch to `llama-cpp-2` must be carried until upstream has it (TODO.md, "Upstream `load_from_file_ptr`").

## Status log

- 2026-11-11: Draft written from the Windows read of specs/0004 and the pinned llama.cpp and `llama-cpp-2` sources. Awaiting review; no code changed for it.

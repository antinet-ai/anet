# 0029 Compute thread priority on Windows

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The rule of specs/0004 that inference never slows the vendor's software, for the threads that run language models on Windows |
| Affects | `anet-serve` (`worker/supervisor.rs`, `worker/cap.rs`, the `worker_started` event); `anet-serve/tests/worker.rs`; `security/threat-model.md`; the deployment guide |
| Approved by | Ibrahim Rayamah, 2026-11-12 (the choice in Risks 1 delegated to the author) |

## Problem and outcome

A factory PC runs the vendor's software beside the engine. On Linux every compute thread llama.cpp creates for a chat runs in the idle class (specs/0004, CAP-7), so the vendor's software always gets the CPU first. On Windows only the chat worker thread enters background mode (CAP-6); the compute threads that run each decode, the image encoder's threads and the embedding threads run at normal priority, the same as the vendor's software, so a long answer competes with it for the CPU.

Outcome: on Windows, wherever the site runs the worker engine of specs/0028, every thread of the worker process runs below every normal-priority thread of the vendor's software, read back from the operating system during a decode, and answers stay what they were. Where the site runs the in-process engine, the limit is stated in the deployment guide and the threat model, and the guide points sites that need the guarantee to the worker engine.

## Intent

Start the worker process in the idle priority class on Windows, so the operating system places all its threads, whoever creates them, below the vendor's software; and state plainly that the in-process engine cannot give this guarantee without lowering threads it shares with the vendor's product.

## Context

- Measured on Windows 11 Pro 22631, Intel Core i5-11400H, 2026-11-11 (specs/0004's status log): during `chat::tests::test_context_shift`, sampled every 20 ms, all 9 threads of the test process ran at priority level Normal, base priority 8, including llama.cpp's compute threads.
- Read from the engine (2026-11-12): `anet-explain` builds `llama-cpp-2` with its `openmp` feature, and `llama-cpp-sys-2` 0.1.154's `build.rs` then sets `GGML_OPENMP=ON` on every target but Android. Not read: the Windows build's `CMakeCache.txt`, to confirm MSVC's OpenMP was found there.
- Read from llama.cpp at the pinned `llama-cpp-sys-2` 0.1.154 (`ggml/src/ggml-cpu/ggml-cpu.c`): with OpenMP, a ggml threadpool creates no threads; the compute threads belong to the OpenMP runtime, which keeps them for the life of the process and shares them with any other code of the process that uses the same runtime, and ggml calls `ggml_thread_apply_priority` on every one of them, including the calling thread, at the start of every decode. On Windows that function maps `GGML_SCHED_PRIO_LOW` to `SetThreadPriority(THREAD_PRIORITY_BELOW_NORMAL)` and offers nothing lower; its comment leaves the process priority class to the application.
- Read from llama.cpp at the same version (`tools/mtmd/clip.cpp`): the image encoder computes through the CPU backend with no threadpool, so a context's threadpool does not reach its threads.
- Read from the engine: the context for chat and for embeddings is created in one place, `anet-explain/src/llm.rs`; the chat worker thread enters background mode in `chat.rs` (`enter_idle_class`, CAP-6).
- Cited, Microsoft Learn, "Scheduling Priorities" (read 2026-11-12): a thread's base priority combines its process's priority class and its own level; every thread is created at `THREAD_PRIORITY_NORMAL`; a normal-level thread has base priority 4 in `IDLE_PRIORITY_CLASS`, 7 at below normal and 8 at normal in `NORMAL_PRIORITY_CLASS`; `CreateProcess` sets a child's class.
- Cited, Microsoft Learn, `JOBOBJECT_BASIC_LIMIT_INFORMATION` (read 2026-11-12): `JOB_OBJECT_LIMIT_PRIORITY_CLASS` makes every process of the job use one class that processes and threads cannot change, and the calling process must enable `SE_INC_BASE_PRIORITY_NAME` to set it.
- Cited, the Chromium source (`base/threading/platform_thread_win.cc`): a later `SetThreadPriority` call is checked there for undoing background mode's memory priority, so the interaction between the two is not documented as harmless.
- specs/0028 starts the worker with Rust's `Command` and places it in a job object after it starts and before it loads anything (WRK-12).

## Scope

In: the worker process of specs/0028 on Windows, all its threads (OpenMP compute threads, the image encoder's, the embedding threads and the chat worker thread).

Out: the in-process engine on Windows, which keeps its behaviour and gets a stated limit (Design); OpenVINO's threads for decision models (specs/0005 DEC-11); Linux and Android, where CAP-7 and WRK-13 already hold; macOS, where whether ggml's threads inherit `QOS_CLASS_BACKGROUND` is unmeasured and is TODO.md's own item.

## Requirements

| ID | Requirement |
|---|---|
| PRI-1 | WHERE the platform is Windows, WHEN the service starts a worker, it SHALL create the process in `IDLE_PRIORITY_CLASS`, and IF the class read back from the started process is not `IDLE_PRIORITY_CLASS`, THEN the worker SHALL not be used and the load SHALL be refused naming the class read. |
| PRI-2 | WHERE the platform is Windows, WHILE a worker decodes, every thread of the worker process SHALL have a base priority of at most 4. |
| PRI-3 | WHERE the platform is Windows, `worker_started` SHALL record the worker's priority class beside its cap. |
| PRI-4 | WHERE the platform is Windows, the chat worker thread of the worker SHALL still enter background mode as CAP-6 asks, and SHALL be in it after a decode. |
| PRI-5 | The answers of the runtime's existing tests SHALL be unchanged through the worker (the greedy sampler gives the same tokens). |
| PRI-6 | `security/threat-model.md` and the deployment guide SHALL state that on Windows the in-process engine's compute threads run at normal priority, and that a site that needs inference kept below its own software runs the worker engine; the threat model SHALL also state that a compromised worker can raise its own class between two of the checks of PRI-7, and that the engine's account is not given `SeIncreaseBasePriorityPrivilege`. |
| PRI-7 | WHERE the platform is Windows, before the service sends a message to a worker and when it receives a packet from one, it SHALL read the worker's priority class from the process handle it holds, and IF the class is not `IDLE_PRIORITY_CLASS`, THEN it SHALL end the worker as for a protocol breach, record `worker_exited` naming the class read, and answer the requests in flight 503 `worker_exited`. |
| PRI-8 | The engine SHALL NOT need `SeIncreaseBasePriorityPrivilege`, and the deployment guide SHALL NOT ask a site to grant it to the engine's account. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| PRI-1 | A Windows test starts a worker and reads `GetPriorityClass` on its process handle; a unit test feeds the read-back check a normal class and sees the refusal. | Not run. |
| PRI-2 | A Windows test decodes a long answer through the worker while it enumerates the worker's threads (`CreateToolhelp32Snapshot`, then `OpenThread` and `GetThreadPriority` on each) and finds every level at or below `THREAD_PRIORITY_NORMAL` under the idle class; the count of threads read is printed so the OpenMP threads are seen to be among them. | Not run. |
| PRI-3 | The same test reads `worker_started` and finds the class. | Not run. |
| PRI-4 | The same test reads the chat worker thread's memory priority (`GetThreadInformation` with `ThreadMemoryPriority`) before and after the decode and finds it below `MEMORY_PRIORITY_NORMAL` both times, background mode's lowered memory priority; what `GetThreadPriority` reports for a thread in background mode is not documented and is recorded, not asserted. | Not run. |
| PRI-5 | `both_engines_give_the_same_answer` and the model suites with `ANET_TEST_ENGINE=worker` pass on Windows. | Not run. |
| PRI-6 | The threat model's diff and the guide's paragraph. | Not run. |
| PRI-7 | A Windows test starts, in the worker's place, an example program of `anet-serve` that answers the hello as a worker does and then calls `SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS)` and keeps the channel open: the call's success without the privilege is recorded (it confirms Risks 1 on the machine), the service ends the worker at its next message or packet, the load answers 503 `worker_exited`, the record names `HIGH_PRIORITY_CLASS`, and the service keeps answering with nothing reserved. | Not run. |
| PRI-8 | Read from the code: no call enables or checks the privilege; the guide's diff. | Not run. |

## Design

- **The worker process.** On Windows the supervisor adds `IDLE_PRIORITY_CLASS` to the worker's creation flags (`CommandExt::creation_flags`), so the class holds from the worker's first instruction, before the job object is applied and before anything loads. After the spawn it reads the class back with `GetPriorityClass` and refuses a worker that is not in it, as WRK-12 refuses a failed cap. Every thread the worker's code, the OpenMP runtime or llama.cpp creates starts at `THREAD_PRIORITY_NORMAL` in that class, base priority 4, under every normal thread of the vendor's software (base 8) and under its below-normal ones (7). No change to `llama-cpp-2` is needed, and nothing is left for a later thread to miss.
- **The class check (PRI-7).** The supervisor already has one path for every message it sends (`Connection::send`) and one for every packet it receives (`dispatch`), and both already end the worker on a channel failure. Each reads `GetPriorityClass` on the worker's process handle, which costs one system call, and treats a class other than idle as a broken worker. During an answer the worker sends a packet per token, so a raised class is caught within a token; between requests nothing is sent, which is the gap PRI-6 states.
- **ggml's own priority calls.** The worker keeps ggml's default priority (`GGML_SCHED_PRIO_NORMAL`), for which `ggml_thread_apply_priority` leaves each thread's priority as it is, so PRI-4's background mode on the chat worker thread is not touched by a decode.
- **The in-process engine.** Unchanged, by decision. The only lever inside a shared process is the thread priority of the OpenMP runtime's threads, and those threads may also run the vendor's own parallel code, so lowering them could slow the vendor's software, the opposite of specs/0004's rule. The process class is the vendor's. The engine therefore states the limit (PRI-6) and the deployment guide names the worker engine as the way to get the guarantee on Windows. This is reversible: a later spec can build the engine without OpenMP and with a ggml threadpool per context if a site needs the in-process engine to give the guarantee.
- **Alternatives not chosen.** A ggml threadpool at `GGML_SCHED_PRIO_LOW` attached to each context (the first draft of this spec): under OpenMP it creates no threads, it lowers threads shared with the vendor's code, it reaches neither the image encoder nor the threads a later llama.cpp version adds, it re-sets the chat worker thread's priority on every decode, and it needs a second patch to `llama-cpp-2`. Building without OpenMP to make the threadpool own its threads: a change to the build of every platform and to Linux's measured behaviour, for a guarantee the worker gives without it.
- **Linux, Android, macOS.** Unchanged.

## Risks and open questions

1. **A compromised worker can raise its own class.** Decided 2026-11-12: (b), with the check of PRI-7. The facts: the NT reference for `ProcessPriorityClass` says the privilege is needed only for the realtime class, so a worker running hostile code can move itself to `HIGH_PRIORITY_CLASS` (PRI-7's test confirms it on the machine). `JOB_OBJECT_LIMIT_PRIORITY_CLASS` on the worker's job would forbid that, but its caller must enable `SeIncreaseBasePriorityPrivilege`, which by default only Administrators and the Window Manager group hold. Option (a), granting that right to the engine's account, was not chosen: Microsoft's hardening guidance keeps the right with those two groups because its holder can raise any process it can write to the realtime class and deny the machine's CPU to everything else, so a compromise of the service, which holds the site key and the access store, would then reach further than the compromised worker (a) means to stop; it also adds a policy step at every site that a domain policy can overwrite. Option (b) keeps the account to the rights it needs (AGENTS.md section 2), and PRI-7 ends a worker found outside the idle class at its next message or packet. What stays open is a worker that raises its class while it has nothing to answer; a sandbox for the worker (TODO.md) is where the job limit or a restricted token would close it.
2. **Speed.** An idle-class worker on a busy machine runs only when no normal thread wants the CPU; that is the intent, but a site whose vendor software keeps every core busy gets slow answers. The deployment guide says so; the N100 timing should be read with the vendor's software loaded.
3. **Priority boosts.** Windows boosts a thread's dynamic priority after waits and for the foreground window; an idle-class thread can be boosted above 4 for a short time. Not measured; PRI-2 reads base levels only.
4. **OpenMP on MSVC.** The Context above rests on `GGML_OPENMP=ON`; if MSVC's OpenMP was not found on Windows, ggml's own pool owns the threads instead. The design holds either way, because the class covers every thread of the process; only the alternatives' reasoning changes. Read the Windows `CMakeCache.txt` on the next pass.

## Status log

- 2026-11-11: Draft written from the Windows read of specs/0004 and the pinned llama.cpp and `llama-cpp-2` sources. Awaiting review; no code changed for it.
- 2026-11-12: Reviewed by the author against the sources before approval and redrafted. The first draft attached a `GGML_SCHED_PRIO_LOW` threadpool to each chat context; with the engine's OpenMP build the pool creates no threads, the priority lands on threads the vendor's code may share, the image encoder and embedding threads are missed, and the chat worker thread's priority is re-set on every decode. The redraft starts the worker process in the idle class and states the in-process limit. Awaiting review; no code changed for it.
- 2026-11-12: Approved by Ibrahim Rayamah, who delegated the choice in Risks 1 to the author. The author chose (b) after reading Microsoft's "Increase scheduling priority" policy reference, the `SetPriorityClass` and `JOBOBJECT_BASIC_LIMIT_INFORMATION` references and the NT `ProcessPriorityClass` reference, and added PRI-7 (the class read at every message and packet, a broken worker ended), PRI-8 (the engine needs no scheduling privilege) and the threat-model wording in PRI-6. Implementation may start; PRI-1 to PRI-5 and PRI-7 run only on Windows and go to TODO.md once the code compiles and lints for `x86_64-pc-windows-msvc` here.

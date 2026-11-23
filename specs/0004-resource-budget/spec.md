# 0004 Resource budget

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The capping rule in AGENTS.md section 2: cap Antinet's CPU and memory use so it can never slow the vendor's software |
| Affects | `anet-explain` (new `budget.rs`, `llm.rs`, `chat.rs`, `memory.rs`, `errors.rs`, `lib.rs`, `Cargo.toml`, `examples/chat.rs`) |
| Approved by | Ibrahim Rayamah, 2026-11-03, who delegated the draft's review and asked for the strictest option that can be verified here |

## Intent

The vendor's product tells the engine how much memory and how many CPU threads it may use, the engine refuses any model or context that would take more, and the engine's inference threads only ever get CPU time the vendor's software is not using.

## Context

Each fact says whether it was measured, read from source, or cited. All were checked on 2026-11-03.

### Our code

- Read from our code: `get_model` takes a thread count and refuses one above the machine's core count (`validated_thread_count`), but nothing stops a caller from giving the engine every core. `plan_context` estimates the KV cache (`estimate_kv_cache_bytes`) and refuses a context whose KV cache exceeds the device's free memory as ggml reports it. Nothing accounts for the model's own memory, for llama.cpp's compute buffers, or for what the engine holds in total.
- Read from our code: the chat worker is a plain `std::thread::spawn` in `ChatHandle::new` and `ChatHandleAsync::new`, and every decode runs on it under the global inference lock, so at most one decode runs at a time and the compute threads llama.cpp uses belong to that worker.
- Read from our code: `MemoryError::InsufficientMemory` and the device-free checks stay; this spec adds a budget the vendor sets on top of them.

### Measured on the test model

Measured on 2026-11-03 on macOS arm64 with Qwen3 0.6B Q4_K_M (file 484,220,320 bytes, 461.8 MiB; `n_embd` 1024, `n_layer` 28, `n_head` 16, `n_head_kv` 8, `n_vocab` 151,936), reading llama.cpp's own log lines:

- Loading on the CPU maps the file (`CPU_Mapped model buffer size = 332.71 MiB`) and also keeps a second copy of most weights, repacked for the CPU kernels, in anonymous memory (`CPU_REPACK model buffer size = 372.40 MiB`). A CPU load therefore holds up to twice the file size: the file's pages, all of which are touched, plus the repacked copy. On Linux the file's pages are the sealed in-memory copy (spec 0002 context), which the kernel cannot reclaim; elsewhere they are page cache.
- The KV cache is exactly what `estimate_kv_cache_bytes` computes: 448.00 MiB at `n_ctx` 4096 and 112.00 MiB at 1024.
- The compute buffer is 312.76 MiB at `n_ctx` 4096 and 309.76 MiB at 1024, both with `n_ubatch` 512. It is dominated by the logits of one micro-batch, `n_ubatch × n_vocab × 4` bytes (296.75 MiB), with the rest growing with the context. The output buffer is 0.58 MiB.

### Scheduling

- Cited, [sched(7)](https://man7.org/linux/man-pages/man7/sched.7.html): `SCHED_IDLE` is for jobs at extremely low priority, below nice +19 under `SCHED_OTHER` or `SCHED_BATCH`; the nice value has no influence on it. Since Linux 2.6.39 an unprivileged thread may later leave it for `SCHED_OTHER` within `RLIMIT_NICE`. On Linux the nice value is a per-thread attribute.
- Cited, [pthread_attr_setinheritsched(3)](https://man7.org/linux/man-pages/man3/pthread_attr_setinheritsched.3.html): the default inherit-scheduler attribute is `PTHREAD_INHERIT_SCHED`, so a thread created without explicit scheduling attributes takes its policy and priority from the thread that creates it.
- Read from the ggml source pinned by `llama-cpp-sys-2` 0.1.154 (`ggml/src/ggml-cpu/ggml-cpu.c`): with the default thread priority (`GGML_SCHED_PRIO_NORMAL`) ggml keeps the inherited policy and priority on every platform, and it creates its compute threads from the thread that computes the graph, through OpenMP on Linux and Windows and through its own pthread pool on Android and macOS. On Windows ggml itself remarks that the process priority class must be set for thread priorities to take effect.
- Documented by Microsoft, [SetThreadPriority](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadpriority): all threads start at `THREAD_PRIORITY_NORMAL`, so a thread's priority is not inherited by the threads it creates. `THREAD_MODE_BACKGROUND_BEGIN` lowers the calling thread's CPU, I/O and memory scheduling priorities so it does not significantly affect foreground activity, and such a thread is never starved.
- Documented by Apple, [Prioritize Work with Quality of Service Classes](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/EnergyGuide-iOS/PrioritizeWorkWithQoS.html): `pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0)` puts the calling thread in the background class, for work that is not visible to the user. Whether a pthread created by that thread inherits the class is not documented there.

## Scope

In scope:

- A budget of memory bytes and CPU threads that the vendor's product sets once.
- Refusing a model load or a context whose predicted memory would exceed the budget, and refusing more threads than the budget allows.
- The scheduling class of the chat worker and of the compute threads it creates.

Out of scope, recorded in TODO.md as goals because they cannot be verified here:

- Enforcement by the operating system (a cgroup v2 `memory.max` and `cpu.max` for the vendor's service on Linux, a job object on Windows). The deployment guide must ask for it; the engine's own accounting is what this spec verifies.
- The scheduling class of the compute threads on Windows and macOS, where it is not inherited (Windows) or not documented (macOS). Windows needs llama.cpp's threadpool priority through `llama-cpp-2`, which 0.1.154 does not expose.
- Memory held during a GPU load (the sealed copy plus page-locked host tensors) and after it, which no GPU here can measure.
- Models other than Qwen3 0.6B for the compute-buffer bound.

## Requirements

Written in EARS form. These terms are used:

- **The budget** is an `EngineBudget` of `memory_bytes` and `threads`, created once by the vendor's product and shared by every model and worker.
- **A model reservation** is twice the entry file's size for a CPU load and the entry file's size for a GPU load.
- **A context reservation** is the KV cache estimate `2 × n_layer × n_ctx × n_head_kv × (n_embd / n_head) × 2` plus the compute bound `n_ubatch × 4 × (n_vocab + 32 × n_embd + n_ctx × n_head)` bytes.
- **The idle class** is `SCHED_IDLE` on Linux and Android, `QOS_CLASS_BACKGROUND` on macOS and background processing mode (`THREAD_MODE_BACKGROUND_BEGIN`) on Windows.

| ID | Requirement |
|---|---|
| CAP-1 | WHEN the budget is created, the engine SHALL refuse a thread count that does not leave at least one core free, and a memory size of zero, naming the core count. |
| CAP-2 | IF `get_model` is asked for more threads than the budget allows, THEN it SHALL return an error naming both counts before any llama.cpp code runs. |
| CAP-3 | WHEN `get_model` loads a model, it SHALL take the model reservation from the budget before llama.cpp opens the model and SHALL release it when the model is dropped, and IF the reservation would exceed the budget, THEN it SHALL refuse the load naming the requested, reserved and budgeted bytes. |
| CAP-4 | WHEN a chat worker creates its context, it SHALL take the context reservation from the budget before the context is created and SHALL release it when the worker ends, and IF the reservation would exceed the budget, THEN it SHALL refuse the context naming the same three sizes. |
| CAP-5 | The model reservation plus the context reservation SHALL be at least the resident memory the process gains from loading the model on the CPU, creating the context and completing a first decode. |
| CAP-6 | Withdrawn 2026-11-17 by specs/0065, whose PRI-2 and PRI-3 make the idle class the default of a site setting and no longer unconditional. As it stood: WHEN a chat worker starts, it SHALL put itself in the idle class before it creates its context or runs any decode, and IF that fails, THEN it SHALL NOT run any inference. |
| CAP-7 | WHERE the engine runs on Linux or Android, every compute thread llama.cpp creates for the worker SHALL run under `SCHED_IDLE`. |
| CAP-8 | The device-free checks of `plan_context` and `plan_gpu_offload` SHALL behave as they did before this change. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| CAP-1 | Unit tests create budgets with every core, with more threads than cores, with zero memory, and with one core free, and check the outcome. | macOS and Linux: `budget_must_leave_a_core_free_and_allow_some_memory` in `anet-explain/src/budget.rs` passes. |
| CAP-2 | A test loads the real model with one thread more than its budget and checks the error and that no model is returned. | macOS and Linux: `more_threads_than_the_budget_are_refused` (unit) and `threads_above_the_budget_are_refused` in `llm.rs`, which asks for two threads under a one-thread budget with the real bundle, checks the error and that nothing was reserved. |
| CAP-3 | A test gives a budget just below the model reservation and checks the refusal and its sizes, then a budget just above and checks the load succeeds and that dropping the model returns the bytes. | macOS and Linux: `model_reservation_is_taken_refused_and_returned` loads the real model under a budget one byte short of twice its file (968,440,640 bytes) and checks the refusal names 968,440,640 requested, 0 reserved and 968,440,639 budgeted, then loads under the exact budget and sees the bytes reserved and returned on drop. `reservations_are_counted_refused_and_returned` checks the arithmetic alone. |
| CAP-4 | A test builds a chat whose context reservation exceeds what the budget has left and checks the worker refuses, and a chat within the budget, and that ending the chat returns the bytes. | macOS and Linux: `context_reservation_is_taken_refused_and_returned` builds a chat under a budget one byte above the model reservation and finds the worker gone with nothing more reserved, then a chat within the budget with exactly the model plus the context estimate reserved, and the context's bytes returned when the chat ends. |
| CAP-5 | On Linux in Docker, a child test process reads `/proc/self/statm` before loading the real model and after a first answer, and checks the growth against the reservations. | Linux in Docker (10 cores, as root), 2026-11-03: the child process gained 673,497,088 bytes of resident memory from the sealed copy, the load, a context of 1024 and a first answer, against 1,438,989,120 bytes reserved (968,440,640 for the model and 470,548,480 for the context). `memory_growth_and_compute_threads_stay_within_the_budget` passes. |
| CAP-6 | On Linux and macOS, a test asks a chat a question, which runs only if the worker entered the idle class. On Linux the test also reads the worker's policy from `/proc`. | macOS and Linux: `worker_runs_in_the_idle_class` and every chat test answer, which needs the worker past `enter_idle_class`. On Linux the child of CAP-7 finds the worker among the `SCHED_IDLE` threads. Windows: the code compiles and lints, not run. |
| CAP-7 | On Linux in Docker, after a decode with four threads, a test reads the policy of every thread of the process from `/proc/self/task/*/stat` and finds at least four under `SCHED_IDLE`. | Linux in Docker, 2026-11-03: after a decode with 9 threads, 9 threads of the process ran under `SCHED_IDLE` (policy 5 in `/proc/self/task/*/stat`). |
| CAP-8 | The existing `anet-explain` tests pass unchanged apart from the new budget argument. | macOS: 38 unit tests and 5 doc tests of `anet-explain` pass with the real model. Linux in Docker: 40 unit tests (the two Linux-only measurement tests included) and 5 doc tests pass. |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets for macOS, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; the test suites on macOS and on Linux in Docker with the real model. | 2026-11-03: `cargo fmt --all` clean; clippy clean with `-D warnings` on all targets for macOS arm64, `x86_64-linux-android` and `x86_64-pc-windows-msvc` through `cargo-xwin` from the Vulkan-free copy. Tests as recorded in CAP-8. Nothing has run on Windows. |

## Design

- **`EngineBudget`.** A new module `budget.rs` in `anet-explain` holds the budget, a mutex-guarded count of reserved bytes, and `MemoryReservation`, a guard that returns its bytes to the budget when dropped. `reserve(bytes, purpose)` is the only way to take memory, so the accounting cannot drift. The budget is shared as an `Arc<EngineBudget>`: `get_model` takes a reference, `Model` keeps a clone and its reservation, and the worker takes its reservation through the model's budget. The thread limit is `available_parallelism − 1` at most, so the vendor's software always keeps a core.
- **Model reservation.** The entry file's size comes from the verified bundle's entry path, as `plan_gpu_offload` already reads it. The CPU factor of two covers the mapped or sealed file plus the repacked copy the measurements show; the GPU factor of one covers the sealed copy held during the load and is kept for the model's lifetime because what llama.cpp keeps on the host after offloading cannot be measured here.
- **Context reservation.** The KV estimate is the existing one. The compute bound is calibrated on the measurements above: `n_ubatch × n_vocab × 4` is the logits term that dominates, `32 × n_embd` per token covers the intermediate activations, and `n_ctx × n_head` per token covers the attention scores. At `n_ctx` 4096 it gives 489 MiB against 312.76 MiB measured, and at 1024 it gives 393 MiB against 309.76 MiB, so it is an upper bound for this model with room for others.
- **Idle class.** The worker thread calls `sched_setscheduler(0, SCHED_IDLE)` on Linux and Android, `pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0)` on macOS and `SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN)` on Windows, as its first act. ggml's compute threads are created from that thread with inherited scheduling, which on Linux and Android puts them under `SCHED_IDLE` too (CAP-7). A failure is reported through the worker's existing setup-failure path, which stops the worker before it creates a context, so every later request to the chat fails with the worker gone.
- **Dependencies.** `anet-explain` adds `libc` for Unix (already a Windows and development dependency) and `windows-sys` with `Win32_System_Threading` for Windows, both already locked.

Alternatives considered:

- **`SCHED_BATCH` with nice 19 instead of `SCHED_IDLE`.** Rejected. It still competes with the vendor's threads for CPU time in proportion to its weight, while `SCHED_IDLE` only runs when nothing else wants the CPU, which is what the rule asks for. The cost is that explanations slow down on a saturated machine, which the spec accepts.
- **Measuring llama.cpp's buffers after creation instead of bounding them beforehand.** Rejected for now. llama.cpp knows the sizes, but `llama-cpp-2` does not expose them, and creating the context first means the memory is already taken when the engine learns the number.
- **Capping the whole process with cgroups or a job object from inside the engine.** Rejected. The engine is a library inside the vendor's process, so a process-wide cap would cap the vendor's software too; the site's deployment sets the process cap and the engine stays within its share.
- **Lowering the process priority class on Windows.** Rejected for the same reason: it would slow the vendor's process.

## Risks and open questions

- The compute bound rests on one model. A model with a far larger vocabulary or an architecture whose activations exceed 32 × `n_embd` per token could exceed it; the Linux measurement test must be rerun whenever the explanation model changes, and TODO.md records this.
- `SCHED_IDLE` threads may wait indefinitely while the machine is saturated, so explanation latency has no bound under load. Operator screens must show that an explanation is pending rather than failing.
- On Windows the compute threads run at normal priority until llama.cpp's threadpool priority is reachable; only the worker thread is in background mode. On macOS inheritance of the QoS class by the compute threads is unverified. Both are TODO goals.
- Resident memory on Linux with the sealed copy includes shared memory pages that `statm` counts; the test reads the total resident figure, which is the conservative choice.

## Status log

- 2026-11-03: Draft written from reading our code and ggml, measurements on the test model, and the sched(7), pthread, Apple QoS and Windows thread priority documentation.
- 2026-11-03: Reviewed and approved by delegation from Ibrahim Rayamah, who asked for the next spec to be drafted, reviewed and implemented, with anything unverifiable recorded in TODO.md. The strictest verifiable options were taken: `SCHED_IDLE` on Linux and Android, one core always left free, and a factor of two on CPU model loads.
- 2026-11-03: Code written to match this spec and checked as recorded above. `get_model` and `get_model_async` take the budget, and `ChatBuilder` needs no change because the worker reserves through the model. The spec stays Approved, not Implemented, until CAP-6 runs on Windows; the out-of-scope items are in TODO.md under "Resource budget goals".
- 2026-11-03: `EngineBudget`, `MemoryReservation`, `enter_idle_class` and the CAP-1 and CAP-2 unit tests moved to the new `anet-host` crate so the decision runtime shares the budget (specs/0005); `anet-explain` re-exports the types and keeps the real-model tests. Behaviour unchanged, CAP-8 rerun: 35 unit tests and 5 doc tests of `anet-explain` pass.
- 2026-11-03: Implemented. Every check that can run here has run and passed, as the evidence rows record. Still owed, listed in TODO.md under "Not yet verified" and run on the Windows PC when the specs are gone over again there: CAP-6 on Windows and the priorities of the compute threads there. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-06: Amended by specs/0022. The sizes CAP-3 and CAP-4 reserve on CPU loads are no longer the factor of two on the file and the uniform-head context formula: `get_model` reserves the estimate of the weights plus the repack copies, and the worker the estimate of the caches plus the compute and output buffers, each plus 3 percent (MEM-6). GPU loads keep the factor of one. The requirements themselves (reserve before llama.cpp runs, release on drop, refuse naming the three sizes) stand and their tests rerun under the new sizes: `model_reservation_is_taken_refused_and_returned` and `context_reservation_is_taken_refused_and_returned` pass on macOS with the estimate in place of the factor.
- 2026-11-11: Windows run, native (Windows 11 Pro 22631 on an Intel Core i5-11400H (6 physical cores, 12 logical processors, 32 GB), MSVC 2022 Build Tools 14.44 with Ninja, Rust 1.99.1, Vulkan SDK 1.4.363, the OpenVINO 2026.4.1 Windows archive (`22982.07f9c262b05`, SHA-256 checked), the test models and runtime under a protected `C:\am` and `TMP` there, branch `windows-native-pass`). CAP-6: `worker_runs_in_the_idle_class` passes in `anet-explain` (54 of 54). Still owed: a read of the compute threads' priorities, which needs llama.cpp's threadpool priority (TODO.md).
- 2026-11-11: Windows, the read of the compute threads' priorities the pass owed. `chat::tests::test_context_shift` (a decode with a context shift on the Qwen3 0.6B test model) was sampled every 20 ms from outside with `Get-Process`: 9 distinct threads over the run, at most 7 at once, every one at priority level Normal, base priority 8 (current 8 or 9), the process class Normal. So llama.cpp's compute threads run at normal priority on Windows, as TODO.md expected: only the chat worker enters background mode (CAP-6, which lowers its I/O and memory priority and is not shown in the base priority), and its threads do not inherit it. CAP-7 asks the idle class of Linux and Android only, so nothing here fails a requirement; giving the compute threads a lower priority on Windows needs llama.cpp's threadpool priority through `llama-cpp-2` and a spec of its own (TODO.md, "Idle class for the compute threads on Windows").
- 2026-11-17: First GPU load, on the Windows box (Intel Core i5-11400H, NVIDIA GeForce GTX 1650 with Max-Q Design, 4 GB, driver 32.0.16.1062, Windows 11 Pro 22631; the PC's clock read 2026-11-11), with the new test `gpu_load_answers_like_the_cpu_and_keeps_its_host_memory_within_the_reservation`, which runs only where `ANET_TEST_GPU` is set and measures in a child process. llama.cpp's Vulkan backend chose `Vulkan1`, the GTX 1650, over the Intel UHD, and `Qwen_Qwen3-0.6B-Q4_K_M.gguf` (484,220,320 bytes) loaded in 1.3 to 1.8 s and answered; the GPU's free memory fell by 392 MB. Greedy answers differ by backend: "Hello! 😊" on Vulkan, "Hello!" on the CPU, so the test asks both to answer and does not compare them. The host's private memory in three runs, from 44 MB before the load: a peak of 1,155 to 1,211 MB during the load, 642 MB once loaded, 926 to 945 MB after one answer with its context dropped, and 479 MB after the model was dropped too (two runs). The GPU reservation of one file size (484 MB) therefore holds neither the peak (2.3 to 2.4 file sizes over the start) nor what stays loaded (1.24); part of what stays is the Vulkan driver's own state, which the 435 MB left after the drop bounds from above. Changing the factor is a change to CAP-3's sizes and needs its own spec (TODO.md, "GPU memory peak").
- 2026-11-17: Windows fix for CAP-6, found by the workspace run on the Windows box: `chat::constrained_answer_tests` starts two chat workers on one thread, and the second `enter_idle_class` failed with Windows error 400, "The thread is already in background processing mode", so the worker refused to start. Linux and macOS accept a repeated call, and the engine thread of specs/0063 can start more than one worker too. The Windows form now treats `ERROR_THREAD_MODE_ALREADY_BACKGROUND` as success, since the thread is in the class asked for. `cargo test -p anet-host` 12 passed; `cargo test -p anet-explain --lib constrained_answer_tests` 12 passed.
- 2026-11-23: The GPU memory peak with the driver's share measured apart (TODO.md "GPU memory peak"), on the Windows box with Qwen3 0.6B Q4_K_M (484,220,320 bytes). The GPU test now loads the model a second time in the same process after the first is dropped, so the backend's and driver's one-time state is already there. Host private memory over its start: through Vulkan, the first load peaks at 1,112 MB (2.30 file sizes) and keeps 598 MB (1.24) loaded, the drop leaves 435 MB, and the second load peaks at only 194 MB (0.40) and keeps 184 MB (0.38), back to the same 435 MB after its drop; through CUDA (specs/0085's build), 1,038 MB (2.14) and 446 MB (0.92) on the first load, 353 MB left after the drop, then 194 MB (0.40) and 184 MB (0.38) on the second. So a model's own host share is 0.4 file sizes on both backends, inside the factor of one, and the rest of the first load is the backend's setup: a one-time 350 to 435 MB that stays for the life of the process plus about 0.5 GB more while the first load runs. The GPU reservation spec takes these figures; a Linux Vulkan run is still owed.

# 0140 Fixes for what the home boxes found

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's instruction of 2026-12-09 to finish the open engine work, the home-box bugs of 2026-12-06 among it: "finsih these work and push all decsions are on you including critical ones i wont be around finsh everyting"; the findings recorded in `TODO.md` under "Home floor box findings" |
| Affects | `engine/crates/anet-explain` (`token_selection.rs`: one thinking block per budgeted answer; `memory/mod.rs`: `usable_cuda_card`; `llm.rs`: GPU loads read verified chunks; `constrained_answer_tests.rs`), `engine/crates/anet-trust` (`access/mod.rs`: `AccessConfig::with_serve_device`; `tests/access.rs`), `engine/crates/anet-serve` (`engine.rs`: `new_site_device`, GPU language-model loads ask for the chunk-verified form; `tests/sdk/check_sdks.py`), `engine/crates/anet-cli` (`setup.rs`), `engine/scripts/fuzz` (new), `docs/engine.md`, `security/threat-model.md` |
| Approved by | Ibrahim Rayamah, 2026-12-09, by the instruction quoted above, which hands every decision to Claude |
| Model change | No |

## Problem and outcome

Four faults showed up when the engine served people on the two home boxes on 2026-12-06.

- A person who switched thinking off with `reasoning_effort: "none"` got thinking anyway: LFM2.5-8B-A1B closed the empty block the budget forced and opened a second one (`<think></think>\n<think>\nThe user says`), so the answer was reasoning and no reply.
- A site set up from a CUDA build ran on the CPU until an admin found the setting, so a GTX 1650 sat idle on its first day.
- GPT-OSS 20B on the GPU with its experts in RAM was refused at an 18 GB cap that a CPU load fits in 12.5 GB, because the load held a sealed copy of the whole 12.1 GB file beside the host experts.
- No fuzz target with the engine's C++ inside linked on the Mac, so the fuzz runs that several specs owe could not run.

Outcome: a budgeted answer has one thinking block at most; a CUDA build with a usable discrete card starts its site on the GPU; an in-process GPU load holds only one 1 MiB chunk beside what it keeps; and every fuzz crate links on the Mac with one command.

## Intent

Close the four findings in the engine, without changing what a request without a budget, a CPU site or a worker process does.

## Context

- **Measured** (ASUS floor box, 2026-12-06, through cnet): with `reasoning_effort: "none"` LFM2.5-8B-A1B answered `<think></think>\n<think>\nThe user says` in 8 tokens.
- **Read from source** (`token_selection.rs` at `6c72af47`): a spent budget writes the close marker and sets the gate to `Closed`; in `Closed` the chain's choice is taken as it is, so the open marker can be chosen again.
- **Read from source** (`thinking_budget.rs`): `none` and `minimal` are a budget of 0, `low` 64, `medium` 256.
- **Measured** (GTX laptop, 2026-12-06): the first load on a new site put 0 of 25 layers on the GPU; `serve.device` defaults to `cpu` (`ServeSettings::default`).
- **Read from source** (`anet-explain/Cargo.toml`): every Linux and Windows build carries Vulkan, so an integrated GPU such as the floor box's Vega 6 is listed as a GPU by every build; only the `cuda` feature adds CUDA.
- **Measured** (GTX laptop, 2026-12-06): GPT-OSS 20B on the GPU reserved 22.8 GB to load (12.1 GB sealed copy plus 10.4 GB host experts with margin) and held 10.7 GB after.
- **Read from source** (`llm.rs` at `6c72af47`): the load through verified chunks (specs/0137) is the same `load_from_file_ptr` call for every device; only the plan refused it on a GPU.
- **Measured** (Mac, 2026-12-06 and 2026-12-09): `cargo +nightly fuzz` failed to link with `___asan_version_mismatch_check_apple_clang_1700`; the nightly toolchain is LLVM 23.1.5 and Apple clang is 17. With Homebrew clang 23.1.4 as `CC`/`CXX`, `worker_protocol` and every `anet-trust` target built and linked.

## Scope

In: the four findings above, their tests and the docs.

Out: keeping stored prefixes across an unload, which needs an encrypted store on disk and is its own spec; the worker processes' load peak (they keep sealed copies, specs/0028 WRK-5); a thinking budget for the channel format (specs/0139 follow-up).

## Requirements

| ID | Requirement |
|---|---|
| TBR-1 | WHILE an answer without a grammar has a thinking budget, the engine SHALL never choose the thinking block's open marker after the block has closed or after the answer's first token did not open it; the choice SHALL be the chain's choice over every other token. |
| TBR-2 | The repository SHALL hold one command that builds and runs any engine fuzz crate on macOS with C and C++ compiled by a clang of the nightly toolchain's LLVM major version, and that fails naming what it looked for when no such clang is found. |
| TBR-3 | WHEN `anet setup` creates a site, it SHALL set `serve.device` to `gpu` where the build has CUDA and finds a discrete NVIDIA card whose driver passes the build's check, and to `cpu` otherwise, and SHALL say which it chose and, where a card was found but not used, why. |
| TBR-4 | WHEN the engine loads a GGUF language model on a GPU in process on Linux or Android, it SHALL read it through verified chunks as specs/0137 does on the CPU, and SHALL reserve while loading no more than what it keeps plus the stream's chunk and digest list. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| TBR-1 | Test on the Qwen3 0.6B test model: a budget of 0 over three prompts and 96 tokens gives exactly one open marker; the test that a budget never reached changes no token passes, now through the path that bans the marker. Floor box: `reasoning_effort: "none"` on LFM2.5-8B-A1B gives no second block. | Passed 2026-12-09 on macOS arm64: `a_spent_budget_never_lets_the_answer_open_a_second_block`, and all 18 `constrained_answer_tests` (`a_budget_that_is_never_reached_changes_no_token` among them). Floor box run owed: the box was off the network on 2026-12-10, so it is listed in `TODO.md` under "Not yet verified". |
| TBR-2 | `engine/scripts/fuzz` builds `anet-trust`'s targets and runs `anet-serve`'s `worker_protocol` on the Mac. | Passed 2026-12-09 on macOS arm64 (nightly LLVM 23.1.5, Homebrew clang 23.1.4): `engine/scripts/fuzz engine/crates/anet-trust build` finished; `worker_protocol` built and ran 600 s (specs/0139 RSN-12). |
| TBR-3 | Test in `anet-trust`: a store created with `with_serve_device(Gpu)` holds `gpu`, one created without holds `cpu`. Code read of `usable_cuda_card`. GTX laptop: `anet setup` from a CUDA build. | Passed 2026-12-09 on macOS arm64: `a_new_site_starts_on_the_device_setup_chose`; clippy clean on `anet-explain`, `anet-serve`, `anet-cli` and `anet-trust`. Passed 2026-12-09 on the GTX laptop (CUDA build of `e6fbe03f` for compute 7.5, in the served image's container): `anet setup` on a new site printed "language models run on the GPU (NVIDIA GeForce GTX 1650 with Max-Q Design)", and the next load went to the GPU without a settings change. |
| TBR-4 | Code read of the plan; the existing `anet-explain` and `anet-serve` suites; GTX laptop: GPT-OSS 20B on the GPU loads under an 18,000 MiB cap. | Passed 2026-12-09 on the GTX laptop, same build: `anet serve --memory-mib 18000 --threads 6`, GPT-OSS 20B MXFP4 imported and loaded on the GPU with 23 layers' experts in RAM (`host_bytes` 10.37 GB, `card_bytes` 1.73 GB), `use_mmap=false`, reserved 10.68 GB at the peak against 22.8 GB on 2026-12-06, and answered `391` to "What is 17 times 23?"; `anet status` showed 11,694 MB reserved of 18,000. |

## Design

**TBR-1.** `BudgetedThinking` remembers the markers once its block is over: when the block closes, by the model or by the spent budget, or when the first token is not the open marker. From then on each token is chosen by filling the candidates from the logits, setting the open marker's logit to negative infinity, applying the chain and accepting its choice, which is what `LlamaSampler::sample` does inside llama.cpp with one entry removed. A greedy chain therefore chooses the same tokens as before wherever the model would not reopen the block, which the unchanged `a_budget_that_is_never_reached_changes_no_token` shows. Answers without a budget keep the plain chain, and answers under a grammar keep the grammar's own masking.

Alternatives: a logit-bias step in the chain from the start would forbid the first block too; refusing the answer when the model reopens would turn a fixable choice into an error for the person.

**TBR-2.** `engine/scripts/fuzz` reads the nightly's LLVM version from `rustc +nightly -vV`, finds a clang of the same major version (`ANET_FUZZ_LLVM_BIN`, else Homebrew's `llvm@N` and `llvm`, else `/usr/lib/llvm-N/bin`), and runs `cargo +nightly fuzz` with it as `CC`, `CXX` and `AR`. Pinning a nightly to Apple clang's LLVM was not chosen: Apple's LLVM lags and the pinned nightly would age.

**TBR-3.** `anet_explain::memory::usable_cuda_card` lists the backends' devices once the backend is up and returns the best GPU's description only when it is discrete and on CUDA, after the driver check; a driver that fails the check is returned as the reason. `anet_serve::new_site_device` turns that into the device and a sentence, and setup passes the device to `AccessConfig::with_serve_device`, so the store's first settings file holds it. An integrated GPU is never chosen automatically: it shares the host's memory, and on the floor box the CPU path is the measured one. A site already set up keeps its setting.

Alternative: asking at setup would stop an unattended setup (the cnet start script) and add a question most people cannot answer.

**TBR-4.** The GPU plan no longer refuses a chunk-verified entry, and `InProcessRuntime::load` asks the store for the chunk-verified form for every language model, not only for CPU loads. The split plan counts the stream's bytes beside the host experts instead of the sealed copy, the whole-model plan adds the stream's bytes to its reservation, and both read the file instead of mapping it. Embedding models and the worker processes are unchanged.

## Risks and open questions

- TBR-1 costs a copy of the logits row per token after the block is over in a budgeted answer, the same work llama.cpp's own `sample` does, so no measurable cost is expected; it is not timed.
- TBR-3's CUDA branch and TBR-4's GPU load have only been compiled and read, not run on the laptop. A GPU site on a small card can be refused where the CPU would load (the laptop's 4 GB card at 16k context); setup's message names the device and the setting so an admin can switch.
- Prefixes kept across an unload are not solved here; `TODO.md` keeps the finding with its own spec.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-09 | Draft | Claude for Ibrahim Rayamah | Written from the home-box findings of 2026-12-06. |
| 2026-12-09 | Approved | Ibrahim Rayamah | By the instruction of 2026-12-09 quoted in the header, which hands every decision to Claude. |
| 2026-12-10 | Implemented | Claude for Ibrahim Rayamah | Every check that runs here passed; the LFM2.5 run of TBR-1 on the floor box is owed in `TODO.md` under "Not yet verified" (owner's instruction of 2026-12-10 to finish the specs that need no floor box). |

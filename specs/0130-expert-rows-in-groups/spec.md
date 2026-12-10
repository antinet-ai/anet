# 0130 Expert layers read prompts four rows at a time

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | `TODO.md`, "ik_llama.cpp leads anet on CPU prompt reading and long-prompt output for expert models" (found 2026-12-02), its prompt-reading part |
| Affects | `engine/patches/llama-cpp-sys-2` (new: the runtime source the engine builds, with the changes this spec names), `engine/Cargo.toml` and `engine/Cargo.lock`, `engine/crates/anet-serve/fuzz/Cargo.toml` and its lock file, `engine/crates/anet-explain` (a kernel test), `engine/crates/anet-sbom` (test), `docs/engine.md`, `specs/0064-engine-comparison/results/`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-03, by instruction ("copy their strategy and make it … better … without spoiling other functionality, dont ask me further questions solve it") |
| Model change | No |

## Problem and outcome

A site that runs a mixture-of-experts model on a CPU waits longer for the first token of a long prompt on anet than on the fastest engine in the comparison of specs/0064. On the M4 with four threads, LFM2-8B-A1B reads a 2,302-token prompt in 26 s on anet against 20 s on ik_llama.cpp in the same sitting (14 against 11 s on 2026-12-02), and Granite 3B-A800M in 12 s against 9.2 s. On dense models anet is level or ahead (Qwen3-0.6B 4.29 s against 5.00 s), so the gap is in the expert layers alone. Expert models are the ones that fit the most capability into a CPU-only machine, which is the machine most sites have.

Outcome: on expert models anet reads a long prompt at least as fast as every other engine in the comparison on the M4, with answers that agree with today's within the rounding the dense layers already show, and no change for dense models or for single-token steps.

## Intent

Give the expert multiply the kernel the dense multiply already uses. The dense layers multiply four prompt rows against the repacked weights in one kernel call; the expert layers call the one-row kernel once for every row. Grouping the rows that are routed to one expert into fours closes the difference without a new kernel.

## Context

- **Read from source (the pinned runtime, `ggml/src/ggml-cpu/repack.cpp`):** `forward_mul_mat` turns the input rows into four-row interleaved blocks and calls `gemm` for every four rows, with `gemv` for what is left over. `forward_mul_mat_id`, the expert multiply, turns each row into a block of its own and calls `gemv` once for each row of each expert, whatever the number of rows.
- **Read from source (the fork that leads, `ggml/src/ggml.c`):** its expert multiply collects the rows of one expert and hands them to its matrix kernel together. Its kernels (about 50,000 lines) depend on data types only that fork has, so they are not taken; the strategy is.
- **Measured (`specs/0064-engine-comparison/results/comparison.md`, 2026-12-03, one sitting):** LFM2-8B-A1B long prompt first token: anet 26 s (24 to 28), ik_llama.cpp 20 s (17 to 22), llama-server 31 s, Ollama 43 s.
- **Where the runtime's source is today:** the engine builds the runtime from the `llama-cpp-sys-2` 0.1.154 package in Cargo's registry (27 MB, 1,115 files), which the repository cannot change. `engine/patches/llama-cpp-2` already holds the bindings above it as a path patch.
- **During a prompt read** an expert of LFM2-8B-A1B (32 experts, 4 used for each token) receives about an eighth of the rows of a step, several hundred in a step of 2,048 tokens, so nearly every row falls into a group of four. While writing, a step has one row for each request, so groups form only when four or more requests are routed to one expert in the same step.

## Scope

In:
- The runtime's source in the repository, as the pinned release, built through the workspace's patch table.
- The expert multiply over repacked weights: rows of one expert in groups of four.
- A kernel-level test of the grouped multiply and a model-level check on an expert model.
- The comparison's rows on LFM2-8B-A1B and Granite 3B-A800M.

Out:
- The expert multiply over weights that are not repacked (repack off, the floor default), which has no four-row kernel; its own item in `TODO.md`.
- New kernels, and the fork's own kernels.
- The memory and start-time lead of engines that do not repack (`TODO.md`, traced separately).
- Renaming the runtime's source as Antinet's (specs/0080 HWC-11), which is a larger change of its own.

## Requirements

| ID | Requirement |
|---|---|
| EXG-1 | The engine SHALL build the runtime from `engine/patches/llama-cpp-sys-2`, which holds release 0.1.154 of the package with only the changes this spec names, through the patch tables of the workspace and of the fuzz workspace. A build SHALL need no network and SHALL pass `--locked`. |
| EXG-2 | Before any change to the runtime's source, the copied tree SHALL be byte for byte the registry's package, shown by a recorded comparison, and that state SHALL be its own commit. |
| EXG-3 | Where an expert multiply runs over repacked weights and four or more rows of a step are routed to one expert, the rows SHALL be multiplied four at a time by the kernel the dense multiply uses; rows left over SHALL be multiplied one at a time as before. |
| EXG-4 | Every output row of the grouped multiply SHALL equal, within a relative difference of 1e-4 of the largest value in the row, the row computed alone, and every row SHALL be written to the place of its token and expert slot. This SHALL hold for each repacked weight type this build has a kernel for, with groups, left-over rows and experts that receive no row in one step. |
| EXG-5 | The step SHALL hold no more work memory than the plan gives it; the work size the repacked multiply asks for SHALL grow only where one input row serves several experts, by one converted row for each further expert. |
| EXG-6 | On an expert model, the logits after a prompt read in one step SHALL have the same most likely token as after the same prompt read one token at a step, and SHALL differ by no more than they do before this change plus 0.05. |
| EXG-7 | Dense models and steps of one row SHALL be unchanged: the engine's existing suites pass, and the dense rows of the comparison stay within their spread. |
| EXG-8 | On the M4 with four threads, anet's first token of the long prompt on LFM2-8B-A1B and on Granite 3B-A800M SHALL arrive no later than the fastest other engine's in the same sitting. |
| EXG-10 | The weight rows of each expert SHALL be shared out as the dense multiply shares them: cut into the same bands, with a thread taking the next band when it is free, so that one thread that falls behind does not hold the others at the end of every expert layer. |
| EXG-9 | The software bill of materials SHALL list the runtime source as a patched component with its place in the repository, as it lists the patched bindings. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| EXG-1 | `cargo build --locked --offline` of the workspace and of the fuzz workspace's metadata; `cargo metadata` shows the package's path source. | macOS arm64, 2026-12-03: `cargo test --locked --offline -p anet-explain`, `-p anet-engine -p anet-sbom` and `cargo build --locked --offline --release -p anet-coverage` build the runtime from the path; `cargo metadata --locked --offline --filter-platform aarch64-apple-darwin` in `engine/` and in `engine/crates/anet-serve/fuzz/` gives `llama-cpp-sys-2 0.1.154` with no registry source and the manifest `engine/patches/llama-cpp-sys-2/Cargo.toml`. Both lock files lost only the package's registry source and checksum lines. |
| EXG-2 | `diff -r` of the registry's package against the copied tree, run before the first change, and the commit that holds the unchanged tree. | `diff -r` of `~/.cargo/registry/src/…/llama-cpp-sys-2-0.1.154` against the copy printed one line, `.cargo-ok`, the marker Cargo writes beside an unpacked package, which is not part of the package and was not copied. 1,114 files, 27 MB, none ignored by git. The unchanged tree is commit `2b1b2c9a`; the changes since are `5601c19a` and `c4260a8b`, both in `ggml/src/ggml-cpu/repack.cpp` only. |
| EXG-3 | Code read of the changed function, and the kernel test of EXG-4 counting groups through its row counts. | `forward_mul_mat_id` in `repack.cpp`: units of four are converted with `ggml_quantize_mat_t` and multiplied with `gemm`, the rest with `from_float` and `gemv`. A profile of a prompt read on LFM2-8B-A1B (macOS `sample`, release build) shows it: with the old code the one-row kernel `ggml_gemv_q4_K_8x4_q8_K` holds 10,684 samples and the four-row kernel 2,902; with the new code the four-row kernel holds 12,231 and the one-row kernel 404. |
| EXG-4 | A test in `anet-explain` that builds an expert multiply over repacked random weights through the runtime's own functions and compares each row of a routed step with the same row computed alone, for every repacked type of this build. | `expert_rows_tests.rs`, `grouped_expert_rows_equal_rows_multiplied_alone`, macOS arm64, three threads, debug and release builds: passes for the seven types this build repacks (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, MXFP4), each with one input row for all slots and with one row for each slot; 23 tokens routed so that the experts receive 13, 10, 3, 0 and 20 rows. Q2_K has no kernel in this build, and the test asserts that the runtime and the estimator's `RepackCpu::repacks` agree on every type. It passes with the fixed bands of `5601c19a` and with the shared bands of `c4260a8b`. |
| EXG-5 | Code read of `work_size`; the kernel test run with the address sanitizer off and on is not available on this toolchain (`TODO.md`), so the bounds are asserted in the function itself. | `work_size` asks for one converted row for each pair of token and expert slot, padded, and the row map; `forward_mul_mat_id` asserts that the step's work buffer is at least that before it writes. For LFM2-8B-A1B the larger of the two expert inputs (1,792 wide, one row for each slot) already had one row for each pair, so its largest work buffer is unchanged; the smaller input (2,048 wide, one row for four slots) grows fourfold and stays the smaller. |
| EXG-6 | A test on the expert test model (`ANET_TEST_EXPERT_MODEL`), with the difference before the change measured first and recorded here. | `an_expert_model_reads_a_prompt_in_one_step_as_it_does_token_by_token`, 192 tokens, macOS arm64, debug build, Granite 3.1 1B-A400M Q4_K_M: the largest logit difference between the two readings was 1.2004633 with the unchanged runtime and is 1.1973827 with the grouped multiply, fixed or shared bands, with the same most likely token. On LFM2-8B-A1B in a release build it is 1.5406749, same most likely token. The two readings differ this much without any fault because a different order of sums can move a token to another expert, so the test asserts the same most likely token and a difference under 2.5, and the figures here carry the before-and-after comparison. The test runs where `ANET_TEST_EXPERT_MODEL` is set. |
| EXG-7 | The `anet-explain` and `anet-engine` suites on macOS arm64 and Linux arm64; the difference of the runtime source from the unchanged copy, which must touch the expert multiply and its work size only. |2026-12-03. macOS arm64: `anet-explain` 133 tests (one wall-clock test fails now and then under the suite's load, `TODO.md`), `anet-engine` 56, expert pass 4 of 4. Linux arm64 (Docker, no repacked kernels in that build, so the kernel test checks no type there): expert pass 5 of 5, `anet-engine` 56, `anet-explain` 135 of 136; the one failure, `a_sealed_cpu_load_reads_the_copy_and_lets_it_go`, fails in any whole-suite run because other test models stay mapped, and passes in the expert pass (`TODO.md`). The first Linux run showed the new model test holding a sealed copy that failed that test, so the expert-model tests now take turns and release the model. `git diff 2b1b2c9a --stat -- engine/patches/llama-cpp-sys-2`: one file, `repack.cpp`, the include, `work_size` and `forward_mul_mat_id` only. |
| EXG-8 | `run-tier1.sh` on LFM2-8B-A1B and Granite 3B-A800M, four engines in turns, 3 rounds, table and chart in `specs/0064-engine-comparison/results/`; the x86-64 floor run goes to `TODO.md`. |M4, 4 threads, 3 rounds, four engines in turns, 2026-12-03 (build `c4260a8b`). LFM2-8B-A1B, 2,045 tokens: anet 16.7 s (16.6 to 19.1), the fastest other engine 17.0 s (16.8 to 17.1); in the sitting before the change 26 s against 20 s. **Met.** Granite 3B-A800M: anet 14.5 s (13.6 to 15.0) for 2,302 tokens, the fastest other engine 14.2 s (13.7 to 14.7) for the 2,269 tokens it makes of the same prompt; in the sitting before the change 13 s against 9.8 s. **Not met by 0.4 s**, inside the spread of both. The power source changed for the last 15 minutes of the Granite sitting. A one-round check on battery the same afternoon, where every engine is faster, gave anet 10 s against 8.7 s on Granite (13 s against 9.8 s before the change), so the mains sitting understated the gap: on Granite anet is still about 15% behind. LFM2 has not been rechecked on battery. The x86-64 floor run is owed in `TODO.md`. 2026-12-10, on battery throughout (94% to 35%, Low Power Mode off), 3 rounds, engines in turns, build `b889b14f` (this spec and specs/0131), with another session's work on the machine (load average 2.1 to 4.5, the same for every engine). LFM2-8B-A1B: anet 11.18 s (8.66 to 11.18), the fastest other engine 13.83 s (13.62 to 13.89), with Ollama left out of this sitting to spare the battery (37 s on 2026-12-04). **Met.** Granite 3B-A800M: anet 11.40 s (9.37 to 11.78), the fastest other engine 11.35 s (11.20 to 11.41): level within the spread, the 15% gap of 2026-12-03 closed, but 0.05 s (0.4%) later at the median; accepted as level by the owner on 2026-12-10. **Met.** |
| EXG-9 | The `anet-sbom` test extended to the new component. | `cargo test --locked --offline -p anet-sbom`, 2026-12-03: passes with the new assertions, the component `pkg:cargo/llama-cpp-sys-2@0.1.154` carrying no registry hash and `anet:source` `patches/llama-cpp-sys-2`. |
| EXG-10 | Code read, the kernel test of EXG-4 with three threads, and a prompt read on LFM2-8B-A1B with four threads from a calling thread the system runs slower than the workers, timed with fixed bands and with shared bands. | macOS arm64, release build, LFM2-8B-A1B Q4_K_M, 2,048 tokens read in one call with four threads from a test thread, four reads each: 36.4 to 41.2 s with the old multiply, 26.8 to 27.8 s with groups and fixed bands, 15.9 to 16.7 s with groups and shared bands. The profile of the fixed-band build shows the calling thread computing in 93% of its samples and a worker in 39%, waiting at the barrier in 58%. The kernel test passes with shared bands on three threads. |

## Design

**The source.** `engine/patches/llama-cpp-sys-2` is a copy of the package as Cargo unpacked it, added to `[patch.crates-io]` beside the bindings. The first commit holds it unchanged, so every later difference from the pinned release is one `git diff` away. It lives beside the patched bindings and not under a new top-level name because it is the same pinned release with a small change; importing and renaming the runtime as HWC-11 describes is a decision for its own spec.

**The multiply.** In `forward_mul_mat_id` the first thread groups the rows by expert as today, while the others wait. After the barrier every thread works out where each expert's rows start in the work buffer (a running sum of the row counts) and takes its share of the units: a unit is four rows of one expert, or one left-over row. For a unit of four the thread copies the four input rows side by side and converts them with the dense multiply's four-row conversion into the expert's place in the work buffer; a left-over row is converted as before. After a second barrier the threads multiply. The weight rows of each expert that received rows are cut into the bands `forward_mul_mat` cuts them into (four for each thread, rounded to the kernel's column count), and a thread takes the next band of the next expert from the thread pool's shared counter when it is free. For a band it calls `gemm` for each unit of four into a small buffer of its own, from which the four rows are copied to their places in the output, and `gemv` for each left-over row, written in place as today.

A converted block of four rows takes exactly the room of four converted rows, so the work buffer needs one converted row for each pair of token and expert. Where every expert slot has its own input row this is what the plan already gives. Where one input row serves several experts, the work size the repacked multiply asks for (`work_size` in `repack.cpp`) grows to one converted row for each pair; this is the smaller of the two expert inputs of a model whose inner width is at least its outer width, so the largest work buffer of such a graph does not grow.

The buffers a thread keeps for itself (four input rows and four output bands) are a few hundred kilobytes for each thread at the widths of the models in the comparison, allocated once for the thread's life.

**Why shared bands (EXG-10, added 2026-12-03).** The first build gave every thread one fixed band of every expert, as the runtime did before. A profile of a prompt read on LFM2-8B-A1B then showed the calling thread busy 93% of the time and each worker 39%, spinning at the barrier for the rest: the system ran the calling thread slower, and every expert layer waited for it. The dense multiply does not have this weakness because its threads take chunks as they become free. On a site the engine shares its machine with other software, so a thread that falls behind is the normal case, not the exception.

**Why not convert the groups in each thread.** It needs no second barrier, but every thread would then convert every group, and with many threads on a small model the conversion would cost a third of the multiply.

## Risks and open questions

- The grouped kernel sums in a different order from the one-row kernel, so answers of expert models may differ in the last digits from today's, as answers of dense models already do between a step of one row and a step of several. EXG-4 and EXG-6 bound it.
- A sitting where the machine is warm skews every engine; EXG-8 is judged within one sitting.
- The x86-64 floor run and the AVX2 kernels are owed; the change is the same code for every repacked type, and the kernel test runs on whatever types the build has.
- The repository grows by 27 MB.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-03 | Approved | Ibrahim Rayamah | Written and approved under the owner's instruction to close the gaps to other engines without further questions; the design choices above were made under that delegation |
| 2026-12-03 | Approved | Claude | EXG-7's check changed under the same delegation: the Qwen3-0.6B file of the comparison's record is no longer on this machine, so a rerun would compare a different file; the dense multiply is shown unchanged by the source difference instead |
| 2026-12-03 | Approved | Claude | EXG-10 added under the same delegation after a profile of the first build showed worker threads waiting 58% of the time for the calling thread; the work-size wording of EXG-5 corrected to the function the repacked multiply uses |
| 2026-12-10 | Implemented | Ibrahim Rayamah | EXG-8 met on LFM2-8B-A1B and, by the owner's decision ("Accept as level"), on Granite 3B-A800M at 11.40 s against 11.35 s, inside the spread; the x86-64 floor run stays owed in `TODO.md` |

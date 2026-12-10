# 0131 Prompt reading widens 4-bit weights once for each band

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | `TODO.md`, "Where the other engine's remaining prompt-reading lead comes from" (profiled 2026-12-03) |
| Affects | `engine/patches/llama-cpp-sys-2` (the repacked multiply and a new kernel file), `engine/crates/anet-explain` (kernel and model tests), `specs/0064-engine-comparison/results/`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-03, by instruction ("Yes, build it", after the profile finding was put to him) |
| Model change | No |

## Problem and outcome

A site waits for the first token of a long prompt while the engine multiplies every prompt row against every weight. On the M4 with four threads, on battery, anet reads a 2,302-token prompt on Granite 3B-A800M in 10 s against 8.7 s for the fastest other engine (2026-12-03, one round, after specs/0130). A profile of both engines the same day shows why: anet's kernel unpacks the 4-bit weights and applies their sub-block scales again for every four prompt rows, while the other engine turns a band of weights into plain 8-bit rows once and multiplies every prompt row against them.

Outcome: when a step holds many rows, anet multiplies them against weights it widened once for the band, so a long prompt is read faster on every model stored as Q4_K, dense or expert, with answers that agree with today's within a stated bound, and with no change to steps of few rows.

## Intent

Pay the unpacking of a band of weights once for a step instead of once for every group of rows, and multiply with the plainest kernel the processor has: 8-bit dot products with nothing between them.

## Context

- **Read from source (the runtime, `ggml/src/ggml-cpu/arch/arm/repack.cpp`):** the Q4_K kernel for four rows (`ggml_gemm_q4_K_8x4_q8_K`) splits each weight byte into two 4-bit values, takes dot products for each sub-block of 32 values, multiplies each by the sub-block's 6-bit scale and corrects for the sub-block's minimum from sums the input rows carry. All of that is repeated for every four input rows.
- **Profiled (2026-12-03, Granite 3B-A800M, both servers sampled five minutes through the comparison's workloads):** anet's multiply time is in that kernel and its one-row twin; the other engine's is in an 8-bit kernel that takes eight rows at a time, fed by a conversion that costs about a tenth of the kernel's time.
- **Measured (2026-12-03, scratch benchmark on the M4, one thread, a band of 16 weight rows of 1,536 values against 512 input rows, 400 repeats):** the current four-row kernel 36.5 ms; a prototype of the widened kernel of this spec 25.7 ms, 1.42 times faster. The same day a build with the processor's int8 matrix-multiply kernels was no faster than the build anet ships, so that route is closed.
- **What widening costs:** a widened value is `d × scale × q − dmin × min`, a real number, stored as a signed 8-bit value with one scale for each row and block of 256 values. The rounding is at most 0.62 of one step in 127 of the block's largest value, about 0.5%, against the 4-bit format's own step of one in 15, about 7%.
- **Where it pays:** converting a band costs about as much as multiplying 20 to 30 input rows against it. A dense layer sees every row of a step (512 in a prompt read). An expert of Granite 3B-A800M (40 experts, 8 used) sees about 100 rows of such a step, so the gain there is smaller.

## Scope

In:
- A kernel that multiplies eight or four input rows against a band of widened weights, and the conversion of a band of repacked Q4_K weights into it, for ARM processors with the dot-product instructions.
- Its use in the dense multiply and in the expert multiply over repacked weights when a step has enough rows.
- Tests of the conversion and the kernel against the weights' real values, and of whole models.
- The comparison's rows on Granite 3B-A800M, LFM2-8B-A1B and a dense model.

Out:
- x86-64 (AVX2), which this machine cannot time; owed in `TODO.md` as its own spec, since the floor is x86-64.
- Q5_K and Q6_K weights, which keep today's kernels; a Q4_K_M file stores most of its weights as Q4_K.
- Steps of few rows (writing an answer), which keep today's kernels and today's results exactly.
- Weights that are not repacked.

## Requirements

| ID | Requirement |
|---|---|
| WWO-1 | For a band of repacked Q4_K weights the runtime SHALL be able to produce, for each row and block of 256 values, signed 8-bit values and one scale whose product differs from the weight's value by no more than 0.7 of one step in 127 of the largest magnitude in that row and block. |
| WWO-2 | A kernel SHALL multiply eight input rows, and four, against a band of widened weights, and its result SHALL equal the sum of products of the widened values and the input rows' 8-bit values within floating-point rounding. |
| WWO-3 | The dense multiply over repacked Q4_K weights SHALL use the widened kernel when a step holds at least a set number of input rows, and the expert multiply SHALL use it for an expert that receives at least that number of rows. Below it, both SHALL run today's kernels with today's results. The number SHALL be chosen from a measurement recorded here. |
| WWO-4 | The widened values SHALL live in memory a thread keeps for itself, no larger than one band, and SHALL never be written to the model's weights. |
| WWO-5 | On a dense model and on an expert model, a prompt read in one step SHALL give the same most likely token as today's kernels, and logits that differ from today's by no more than a bound measured before the change and recorded here. |
| WWO-6 | Builds for processors without the dot-product instructions, and for other architectures, SHALL be unchanged: the kernel is compiled only where it can run. |
| WWO-7 | On the M4 with four threads, in one sitting on one power source, anet's first token of the long prompt SHALL arrive sooner than with the build before this spec on Granite 3B-A800M, LFM2-8B-A1B and a dense Q4_K model, and no later than the fastest other engine's on Granite 3B-A800M. |
| WWO-8 | The engine's suites SHALL pass on macOS arm64 and Linux arm64. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| WWO-1 | A kernel-level test that widens random repacked Q4_K weights through the multiply and compares against the multiply of today's kernel on inputs that single out each weight's block. |macOS arm64, 2026-12-03: `many_rows_against_widened_weights_agree_with_rows_in_small_steps` and `many_expert_rows_against_widened_weights_agree_with_rows_alone` pass. The farthest row of the result is 0.53% (dense) and 0.60% (expert) of its length from today's kernel, bound 2%. macOS arm64, 2026-12-10: `each_widened_weight_is_within_its_step_of_the_weight` multiplies the 512 rows of an identity matrix against 64 rows of repacked Q4_K weights, so each result is one weight; the result in one step (widened) is compared with the weight decoded from its quantized bytes, and the result in steps of 47 rows (today's kernel) is checked to equal the decoded weight first. Of 32,768 weights the farthest is 0.6077 of a step off, bound 0.7. |
| WWO-2 | The same test: results of the widened multiply against today's kernel within the bound WWO-1 implies, for row counts that leave groups of eight, four and fewer. |The same two tests: 70 dense rows (eight eights, one four, two left over) and experts with 70, 33, 32 and 5 rows. |
| WWO-3 | Code read; the kernel test below and above the row number; the measurement behind the number. |Scratch benchmark on the M4, one thread, a band of 16 rows of 1,536 values, best of 300: the conversion costs 2.0 µs; at 32 rows the widened path is 0.94 times the speed of today's kernel, at 64 rows 1.15 times, at 104 rows 1.23 times and at 512 rows 1.39 times. The number is set to 48. The expert test holds an expert of 5 rows to today's result within 1e-4. |
| WWO-4 | Code read. |Code read: `widened_band` is a `thread_local` in both multiplies, sized for 16 rows; the weights are read through a `const` pointer. |
| WWO-5 | Model tests on the dense test model and the expert test model, with the difference before the change measured first. |macOS arm64, 2026-12-03, 192-token prompt, one step against token by token. Dense test model (Qwen3 0.6B): 1.1661124 with widening off, 1.2814097 with it. Expert test model (Granite 1B): 1.1973827 with it off, 1.4422426 with it. The most likely token is the same in every case; bound 2.5. |
| WWO-6 | Code read of the guards; the Linux arm64 build; the x86-64 run is owed in `TODO.md`. |Code read: the header defines `GGML_WIDENED_Q4_K` only under `__aarch64__`, `__ARM_NEON` and `__ARM_FEATURE_DOTPROD`, and `has_widened_kernel` is false elsewhere. The Linux arm64 build ran 2026-12-09 (WWO-8); the x86-64 kernel is its own spec (`TODO.md`). |
| WWO-7 | `run-tier1.sh`, anet before and after and the other engines in one sitting on battery, with the table and chart. |2026-12-10, M4 on battery throughout (94% to 29%, Low Power Mode off), four threads, three rounds, engines in turns, median (lowest to highest), with another session's work on the machine (load average 2.1 to 4.5 throughout, the same for every engine). First token of the long prompt, this spec's build (`b889b14f`) against the same build with widening off: Granite 3B-A800M 11.40 s (9.37 to 11.78) against 12.39 s (12.34 to 13.14); LFM2-8B-A1B 11.18 s (8.66 to 11.18) against 13.25 s (13.15 to 13.27); the dense model (Qwen3 0.6B, the test file `9acfc1e0…`) 4.85 s (4.19 to 4.88) against 5.47 s (5.45 to 5.48). **Gain met on all three.** Against the fastest other engine on Granite 3B-A800M, ik_llama.cpp: 11.35 s (11.20 to 11.41), so anet is level within the spread but 0.05 s (0.4%) later at the median; accepted as level by the owner on 2026-12-10 (**met**). On LFM2-8B-A1B anet is first, 11.18 s against 13.83 s. Table and chart in `specs/0064-engine-comparison/results/` (Granite with all four engines from this sitting; LFM2 with anet, ik_llama.cpp and llama-server from it and Ollama from 2026-12-04, 3× slower in both). Earlier: 2026-12-04, M4 on battery throughout, four threads, three rounds, median (lowest to highest), with other work on the machine (load average 2.3 at the first run, 4.1 to 5.9 after it). First token of the long prompt, this spec's build against the build before: LFM2-8B-A1B 11.3 s (10.9 to 12.0) against 13.7 s (13.3 to 14.0); the dense model (Qwen3 0.6B) 4.7 s (4.7 to 4.8) against 5.3 s (5.1 to 5.4); Granite 3B-A800M 12.4 s (10.4 to 12.4) against 11.5 s (10.2 to 14.9), so no gain is shown there, and the build before ran under the lighter load. Against the other engines in the same sitting anet is first on Granite 3B-A800M, 12 s against 14 s for the fastest other, and on LFM2-8B-A1B, 11 s against 14 s (`specs/0064-engine-comparison/results/comparison.md` of that day). |
| WWO-8 | The `anet-explain` and `anet-engine` suites on macOS arm64 and Linux arm64. |macOS arm64, 2026-12-03: `anet-explain` 136 passed, `anet-engine` 56 passed. Linux arm64, 2026-12-09, Docker on the M4 with the dot-product level of specs/0142, so the widened kernel is compiled in: `anet-explain` 183 of 185 (the two GPT-OSS template tests need a model file the container does not hold and pass on macOS), `anet-engine` 56 passed. |

## Design

**The widened form.** For each weight row and each block of 256 values: 256 signed bytes and one `float`. A Q4_K value is `lo + step × q` with `q` from 0 to 15, where `step = d × scale` and `lo = −dmin × min` belong to its sub-block of 32 values. The largest magnitude in the block is the largest of `|lo|` and `|lo + 15 × step|` over its eight sub-blocks; the block's scale is that over 127. Each sub-block then maps `q` to a byte with one multiply, one add and a rounding shift in 16-bit fixed point (six fraction bits), sixteen values at a time. The minimum is folded in, so the kernel needs no correction sums.

**The kernel.** Four weight rows against eight input rows at a time. The input rows are already in the runtime's four-row interleaved 8-bit form, so the kernel takes two of those groups; sixteen weight values of one row meet four input rows in four dot-product instructions. Integer sums are kept for one block, then turned into `float` with the block's two scales. A second entry takes one group of four rows. Rows left over after the groups of four use today's one-row kernel, as now.

**Where it is called.** In the dense multiply each thread takes bands of weight rows from the shared counter, as today; for a band it widens once into a buffer it keeps, then runs all groups of input rows. In the expert multiply the same happens for each band of each expert that has enough rows; the output goes through the buffer of eight rows the thread already keeps, since an expert's rows are scattered in the result.

**The code's place.** A new header beside the repacked multiply, `ggml/src/ggml-cpu/widened_q4_K.h`, holds the conversion and the kernel under the guard for ARM with dot products; `repack.cpp` calls it for the one repacked Q4_K layout that build uses (eight weight rows interleaved four bytes at a time).

**Why lossy and not exact.** An exact kernel must keep the 6-bit sub-block scales apart from the 4-bit values, which is what today's kernel does and what costs the time. The rounding added is about a fourteenth of the format's own step.

**Why not keep the widened weights.** Kept for the whole model they would double its memory. A band is 16 rows.

## Risks and open questions

- Answers to long prompts change in the last digits, since the prompt is read with rounded weights; WWO-5 bounds it. A prompt read in one step and the same prompt read token by token already differ (specs/0130, EXG-6).
- The gain on expert layers depends on rows for each expert; with few rows the path is not taken.
- x86-64, the floor, gains nothing until the AVX2 kernel exists.
- A step that reads a prompt while other requests write (few rows from each) takes the path by total rows, so the writing requests' rows in that step are also multiplied with rounded weights.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-03 | Approved | Ibrahim Rayamah | Approved in conversation after the profile finding ("Yes, build it"); design choices made under the standing delegation |
| 2026-12-10 | Implemented | Ibrahim Rayamah | Every requirement has run evidence; the Granite clause of WWO-7 (11.40 s against 11.35 s, inside the spread) accepted as level ("Accept as level"). The x86-64 kernel, Q5_K and Q6_K stay owed in `TODO.md` |

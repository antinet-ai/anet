# 0126 Mixture-of-experts language models: proven to run, lean and fast on the CPU, and split across a small GPU and host memory

| Field | Value |
|---|---|
| Status | Approved |
| Implements | Ibrahim Rayamah's request of 2026-12-02 ("our engine needs mixture of experts"; "copy, edit, adapt, test"; "CPU speed and efficiency is important too"); extends specs/0004 (GPU placement), specs/0021 (coverage records), specs/0022 (the estimator) and specs/0064 (the comparison); amends specs/0028 WRK-5 |
| Affects | `engine/crates/anet-gguf` (expert metadata checks, its fuzz target), `engine/crates/anet-explain` (`memory/`, `llm.rs`, `errors.rs`), `engine/crates/anet-serve` (`worker/runtime.rs`, the worker's load reply), `engine/crates/anet-worker-protocol`, `engine/crates/anet-coverage` (expert columns), `specs/0021-model-coverage/results/`, `specs/0064-engine-comparison/results/`, `specs/0028-worker-process/spec.md` (WRK-5 amended), `specs/0080-hardware-coverage/spec.md` and `AGENTS.md` (the "Antinet today" cells, only from recorded runs), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-02 ("keep qwen 3, yes and also split should be automatic, lets not only focus on GPU but CPU speed and efficiency is important too, you can start") |
| Model change | No |

## Problem and outcome

A site wants the answers of a large language model on the machine it already owns. A mixture-of-experts model holds many small feed-forward networks ("experts") per layer and uses a few of them for each token, so it costs memory like a large model and time like a small one. Most open models from 8B to 35B are now built this way, with 1B to 4B parameters active per token. For a site without a GPU this is the way to a larger model, so memory and speed on the CPU decide whether it fits at all.

Today the engine can say nothing certain about them:

- "Does Antinet run them?" The runtime has the code, and no such model has ever been loaded and recorded, so by our own rule the answer is "not shown".
- "How fast and how big on my industrial PC?" Never measured against another engine.
- On Linux, a CPU load holds every repacked weight twice: once in the sealed in-memory copy the signature was checked on, once in the runtime's repacked buffers. For an 8B expert model of about 5 GB that is about 10 GB on a machine whose engine share may be a fraction of that.
- "I have a 4 GB or 8 GB graphics card and 32 GB of RAM." A GPU load is all or nothing: a model larger than the card's free memory is refused, although the experts could stay in host memory and the rest could run on the card.
- The largest current family (`qwen35moe`) and its dense sibling (`qwen35`) are refused by the estimator by name.
- A model file with impossible expert counts stops the process inside the runtime instead of being refused with a reason.

Outcome:

- One recorded load and answer per expert architecture the pinned runtime builds and a site can obtain today (`granitemoe`, `lfm2moe`, `qwen3moe`, `gpt-oss`, `qwen35moe`), each on the CPU, with the estimate checks of specs/0021 and specs/0022 passing.
- On the CPU, anet is level with llama-server or ahead on every recorded expert model, in speed and in peak memory, measured with the engines taking turns.
- On Linux, a CPU load holds each weight once after loading.
- On a discrete GPU too small for a whole expert model, the model loads with its experts split between the card and host memory, chosen by the engine with no setting, and answers.
- A header with impossible expert metadata is refused before the runtime sees it, with a typed error.

## Intent

Show with records that mixture-of-experts models run; make them as lean and fast on the CPU as the best engine on the same machine; and let a discrete GPU of any size take the part of such a model that fits.

## Context

- **Decided by** Ibrahim Rayamah, 2026-12-02: the `qwen35` and `qwen35moe` estimator rules are in this spec; the GPU split is automatic with no site setting; CPU speed and memory are in scope beside the GPU.
- **Read from source (pinned llama.cpp, `llama-cpp-sys-2` 0.1.154, `src/llama-graph.h`, `src/models/`, `src/llama-arch.cpp`):** the runtime has one expert feed-forward builder (`build_moe_ffn`) and about 20 architectures that use it, among them `granitemoe`, `lfm2moe`, `qwen3moe`, `qwen35moe`, `glm4moe`, `gpt-oss` and `gemma4`. Expert weights are three-dimensional tensors named `blk.N.ffn_{up,down,gate,gate_up}_{,ch}exps`, used by the operator `MUL_MAT_ID`.
- **Read from source (pinned llama.cpp, `ggml/src/ggml-cpu/repack.cpp` lines 4774 to 4817):** the CPU repack buffer takes three-dimensional `MUL_MAT_ID` weights as well as two-dimensional `MUL_MAT` weights, so expert weights use the same fast CPU kernels as dense weights.
- **Read from source (`anet-explain/src/memory/estimate.rs`, `MUL_MAT_ID_WEIGHTS`):** the estimator already lists the seven expert tensor names and counts their CPU repack copies (specs/0022, MEM-3).
- **Read from source (`anet-explain/src/memory/shape.rs`, `UNSUPPORTED`):** a model of architecture `qwen35moe` or `qwen35` (and `qwen3next`, `deepseek4`, `kimi-linear`, `nanbeige`, `dflash`) is refused by name because its cache rules were never transcribed.
- **Read from source (pinned llama.cpp, `src/models/qwen35moe.cpp` lines 2 to 23; `src/llama-model.cpp` lines 1847 to 1849 and 2629 to 2630):** `qwen35moe` is a hybrid: some layers are linear-attention layers that keep a recurrent state instead of a key-value cache, sized by the `ssm` keys of the header. The runtime handles `qwen35` and `qwen35moe` in the same branches. The estimator already has this kind of rule for other hybrids (`RECURRENT_WHERE_NO_KV_HEADS`).
- **Cited (Qwen3.5-0.8B model card and GGUF listings, read 2026-12-02):** Qwen3.5-0.8B is a `qwen35` model of 24 layers, one attention layer in four, with GGUF files of 310 to 812 MB, so the `qwen35` rules can be checked on this Mac; every `qwen35moe` model is 35B or larger.
- **Read from source (`specs/0021-model-coverage/results/results.md`):** the 11 recorded models are all dense.
- **Read from source (`anet-trust/src/bundle.rs` `FileGuard::SealedCopy`; `anet-explain/src/llm.rs` `load_files`):** on Linux the verified model is a sealed in-memory copy. A CPU load maps it (`use_mmap` is left at its default), and the copy is released only when every mapping of it is gone.
- **Read from source (pinned llama.cpp, `src/llama-model-loader.cpp` lines 1554 to 1672):** after a mapped load the runtime unmaps only the head and tail of the file outside the range of tensors it uses in place. A repacked tensor is copied into the repack buffer, and its pages in the mapping stay. The norms and other small tensors used in place sit in every layer, so the kept range is nearly the whole file. For a sealed copy the pages are memory, not a cache of a disk file, so they stay resident: a CPU load on Linux holds the file plus the repack copies, which is what the specs/0022 estimate reserves (weights plus repack).
- **Read from source (`anet-serve/src/worker/runtime.rs` `Held`; specs/0028 WRK-5):** in worker mode the service keeps its `VerifiedBundle`, so its sealed copy, until the worker reports the model unloaded. A reload in a new worker verifies the bundle from the store again (`LoadParameters` keeps only the digest).
- **Read from source (`anet-host/src/budget.rs`):** a `MemoryReservation` can shrink (`shrink_to`) but never grow.
- **Read from source (`anet-explain/src/memory/mod.rs`, `plan_gpu_offload`; `llm.rs`, `load_files`):** a GPU load puts every layer on the card or fails with `InsufficientGpuMemory` when the file is larger than the card's free memory. No tensor placement override is ever set. Metal reports Apple GPUs as discrete.
- **Read from source (pinned llama.cpp, `src/llama-model.cpp` line 1331):** the input layer (the token embedding) is always placed in host memory.
- **Read from source (pinned llama.cpp, `src/llama-model-loader.cpp` lines 1151 to 1177; `common/common.h` line 1083):** a load takes a list of name patterns with a buffer type each, up to 4,096 entries; a tensor whose name matches a pattern that names the CPU buffer type is placed in host memory, with the CPU repack buffers still considered, and the runtime warns that such a load is slower with mapping on. The runtime's own pattern for experts is `\.ffn_(up|down|gate|gate_up)_(ch|)exps`.
- **Read from source (`engine/patches/llama-cpp-2/src/model/params.rs`, `add_cpu_moe_override`):** the binding's ready-made helper uses `\.ffn_(up|down|gate)_(ch|)exps`, which misses the `gate_up` tensors. Its general form `add_cpu_buft_override` takes any pattern.
- **Read from source (pinned llama.cpp, `src/llama-model.cpp` lines 1093 to 1128; `src/llama-hparams.h`):** the loader checks the expert counts with `GGML_ASSERT` (at most 512 experts, used ≤ count, groups < count, count divisible by groups, used groups < groups). A failed assert aborts the process.
- **Read from source (pinned llama.cpp, `ggml-cuda.cu`, `ggml-vulkan.cpp`):** both GPU backends handle `MUL_MAT_ID`, so a whole expert model can run on a card that holds it.
- **Cited (file listings and reports read 2026-12-02, not measured by us):** Q4_K_M sizes are about 2.0 GB for a 3.3B model with 0.8B active (`granitemoe`), about 5.2 GB for an 8B model with about 1B active (`lfm2moe`), about 11 GB for a 21B model with 3.6B active (`gpt-oss`), and 18.6 GB for a 30B model with 3B active (`qwen3moe`). Users report 2 to 4 times the tokens per second on 8 GB and 12 GB cards when the experts of some layers stay in host memory and the rest is on the card, against the runtime's default placement.
- **Measured before this spec (specs/0064 and specs/0117, Apple M4, CPU, Qwen3 0.6B and 4B, dense):** anet is level with llama-server on one request and ahead with several at once; no expert model was ever compared.
- **Measured (coverage, Apple M4, 2026-12-02):** the 1.3B model with 0.4B active (`granitemoe`, 0.82 GB at Q4_K_M) fits the floor's 2 GiB engine share with its context, answering at 100.5 tokens/s on 4 threads; it is the floor's expert model.
- **Guess:** with the experts in host memory, the non-expert weights of the 8B model fit a 4 GB card with a 4,096-token context. The planner computes it from the header; the run on the GTX 1650 confirms it.

## Scope

In scope:

- Coverage records for expert models on the CPU, with expert facts in each record.
- The estimator for `qwen35moe` and `qwen35`.
- Expert metadata checked before the runtime loads a file.
- On Linux, CPU loads that hold each weight once, in process and in a worker, with the reservation following the memory actually held.
- CPU speed and peak memory of expert models against llama-server, and fixes for any row where anet is behind.
- On a discrete GPU, an automatic split of an expert model between the card and host memory, and the load record stating it.

Out of scope:

- Partial GPU placement of dense models (layer offload). Today's all-or-refuse rule stays for them; tracked in `TODO.md` under "Gaps between the plan and the code".
- GPUs that share host memory (Jetson, integrated GPUs): one pool, so a split frees nothing. They keep today's rule.
- The other sub-engines (`engine/rack-llm`, `engine/npu-lm`, `engine/lm`), which carry their own expert support; their evidence is owed under specs/0110, 0084 and 0100.
- The micro tier, the card worker and decision models: no expert models exist for them.
- Training or distilling our own expert models.
- Choosing which experts to keep hot by how often they are used. The runtime has no such placement.
- Changes inside the pinned runtime's kernels.

## Requirements

| ID | Requirement |
|---|---|
| MOE-1 | `anet-coverage` SHALL record, for a model whose header declares experts, the expert count, the experts used per token, the bytes of expert weights, the bytes of all other weights, and the bytes of expert weights the CPU repacks. |
| MOE-2 | The coverage records SHALL include at least one model of each architecture `granitemoe`, `lfm2moe`, `qwen3moe`, `gpt-oss` and `qwen35moe` that loaded on the CPU and passed the answer, schema and estimate checks of specs/0021 and specs/0022, or the name of the machine the run is owed on. |
| MOE-3 | The estimator SHALL estimate the context memory of `qwen35moe` and `qwen35` models by the rules of the pinned runtime, and SHALL no longer refuse them by name. |
| MOE-4 | IF a header declares more than 512 experts, more used experts than experts, experts without used experts, used experts without experts, a group count that is not below the expert count or does not divide it, or a used-group count that is not below the group count, THEN the engine SHALL refuse the load with an error naming the field and both values, before any runtime code reads the file. |
| MOE-5 | IF a header declares experts and holds no expert tensor, or holds an expert tensor that is not three-dimensional or whose expert dimension differs from the declared count, THEN the engine SHALL refuse the load with an error naming the tensor. |
| MOE-6 | The fuzz target of `anet-gguf` SHALL cover the checks of MOE-4 and MOE-5: on arbitrary bytes they never panic and never accept a header the runtime's own asserts would reject. |
| MOE-7 | WHEN a model is loaded on a discrete GPU and the whole model and its context fit the card's free memory, the engine SHALL place all of it on the card, as today. |
| MOE-8 | WHEN an expert model is loaded on a discrete GPU and the whole model and its context do not fit the card's free memory, the engine SHALL place on the card every non-expert weight the runtime puts there, the context, and the expert weights of as many of the last layers as still fit, and SHALL place the expert weights of the remaining first layers in host memory. |
| MOE-9 | The placement of MOE-8 SHALL be computed from the header's tensor sizes, the context estimate of specs/0022 for the load's context, and the card's reported free memory less the margin of specs/0022, before any runtime code runs, with no site setting. The same inputs SHALL give the same placement. |
| MOE-10 | IF the non-expert weights and the context do not fit the card's free memory, THEN the engine SHALL refuse the load with an error stating the bytes needed on the card and the bytes free. |
| MOE-11 | IF the host memory a load needs does not fit the engine's memory budget, THEN the engine SHALL refuse the load with the budget error of specs/0004, before any runtime code runs. |
| MOE-12 | WHILE a model is loaded with experts in host memory, the engine SHALL have loaded it without mapping the model file. |
| MOE-13 | The pattern that selects expert tensors for host memory SHALL match every tensor of an expert weight in the estimator's expert list (its weight and any bias and scale tensors of the same name) in the chosen layers, and no other tensor. |
| MOE-14 | The `ModelLoaded` record SHALL state, for a model on a GPU, the number of layers whose experts are in host memory (0 when none) and the bytes placed on the card and in host memory. |
| MOE-15 | WHERE the GPU shares the host's memory, the engine SHALL apply today's rule unchanged: the whole model on the GPU, or the load refused. |
| MOE-16 | A dense model SHALL be placed exactly as before this spec on every device. |
| MOE-17 | WHERE the model's files are sealed in-memory copies and a CPU load repacks weights, the load SHALL read the weights without mapping the copy, and once the model is loaded the process that loaded it SHALL hold no reference to the sealed copy. A CPU load that repacks nothing SHALL map the copy, which then is the only hold of the weights. |
| MOE-18 | Amends specs/0028 WRK-5: WHEN a worker reports that it loaded a model without mapping its files, the service SHALL release its `VerifiedBundle` for that model; in every other case it SHALL keep it until the worker reports the model unloaded or exits, as WRK-5 states. |
| MOE-19 | A CPU load SHALL reserve, while loading, the sealed copy where there is one plus the memory the loaded model holds; WHEN the sealed copy is released, the reservation SHALL shrink to what the loaded model holds: each weight once (at its repacked size where it is repacked), the context and the margin of specs/0022. A failure to shrink SHALL be logged as an error and SHALL NOT unload the model. |
| MOE-20 | WHERE a worker runs under a memory cap, the cap SHALL cover the weights the worker now holds in its own memory. |
| MOE-21 | On the same machine, model, thread count and context, with the engines taking turns (specs/0064, CMP-12), anet on the CPU SHALL be no more than 5% slower than llama-server on each recorded expert model for: output tokens per second of one request, the first token of a 2,000-token prompt, and four requests at once. |
| MOE-22 | Withdrawn 2026-12-03, replaced by specs/0128 PSA-8. Was: on the same runs as MOE-21, anet's peak private memory on the CPU SHALL be no greater than llama-server's with its host prompt cache off. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| MOE-1 | Unit test on a hand-built expert header; the regenerated `results.md` shows the columns. | macOS (Apple M4), 2026-12-02: the records of `specs/0021-model-coverage/results/` carry `experts` and the regenerated `results.md` an Experts column: Granite 1B-A400M 8 of 32 used, experts 697 MiB, rest 84 MiB, all repacked; Granite 3B-A800M 8 of 40, 1,743 MiB and 178 MiB, all repacked; LFM2-8B-A1B 4 of 32, 4,446 MiB and 362 MiB, all repacked |
| MOE-2 | `anet-coverage` runs on this Mac for the models it holds (`granitemoe` 1.3B and 3.3B, `lfm2moe` 8B, `gpt-oss` 21B if it fits); the 30B and 35B models where a machine holds them. | macOS (Apple M4, CPU, 4 threads), 2026-12-02, every check passed: `granitemoe` Granite 3.1 1B-A400M Q4_K_M, 100.5 tokens/s, fits the floor's 2 GiB; Granite 3.1 3B-A800M Q4_K_M, 50.0 tokens/s, above the floor; `lfm2moe` LFM2-8B-A1B Q4_K_M, 30.7 tokens/s, above the floor. `qwen3moe` (30B-A3B), `gpt-oss` (20B) and `qwen35moe` (35B-A3B) do not fit this 16 GB machine and are owed, `TODO.md` "Not yet verified" |
| MOE-3 | The specs/0022 check (estimate parts against the runtime's logged sizes) on Qwen3.5-0.8B, plus unit tests of the shape rules. `qwen35moe` on a machine that holds 35B. | macOS (Apple M4), 2026-12-02: `cargo test -p anet-explain --lib memory::` passes `qwen35_attends_every_fourth_trunk_layer_and_recurs_in_the_others` and `qwen35_values_the_runtime_aborts_on_are_refused`; `anet-coverage` on Qwen3.5-0.8B Q4_K_M (`qwen35`) passes every specs/0022 check: weights 521,555,200 bytes equal `llama_model_size`; repack 519,561,216 estimated against 519,558,922 logged; key-value 25,165,824 plus recurrent 20,201,472 estimated against 45,371,884 logged (the log rounds to 0.01 MiB); compute bound and reservation hold. `qwen35moe` owed on a machine that holds 35B, `TODO.md` "Not yet verified" |
| MOE-4 | Unit tests, one per refused condition, each asserting the field and values in the error. | macOS, 2026-12-02: `cargo test -p anet-gguf` passes `each_runtime_assert_is_a_refusal_naming_the_field_and_values` (nine conditions, each naming field and values), `valid_groups_are_accepted` and `one_expert_in_a_hunyuan_dense_model_is_read_as_dense`; 14 of 14 tests pass |
| MOE-5 | Unit tests on hand-built headers. | macOS, 2026-12-02: `expert_weights_must_carry_the_declared_expert_count` and `declared_experts_without_weights_and_weights_without_experts_are_refused` pass |
| MOE-6 | The `anet-gguf` fuzz target with the new checks, run for the release-check duration. | macOS, 2026-12-02: `cargo +nightly-2026-10-15 fuzz run gguf_header -- -max_total_time=600` with two expert seeds added: 181,365,634 inputs in 601 s, no panic and no accepted layout failing the runtime's asserts |
| MOE-7 | Unit test of the planner with a card larger than the model. | macOS, 2026-12-02: `a_card_that_holds_the_model_and_its_context_takes_all_of_it` passes |
| MOE-8 | Unit tests of the planner with card sizes that keep no, some and all layers' experts. A real split load and answer on a discrete GPU smaller than the model: the GTX 1650 (4 GB) with the 8B model. | macOS, 2026-12-02: `a_smaller_card_keeps_the_experts_of_the_first_layers_on_the_host` passes. Real split load on the Apple M4's GPU (Metal), Granite 3.1 1B-A400M Q4_K_M with the experts of 12 of its 24 layers on the host: `a_split_load_moves_exactly_the_planned_experts_and_answers` passes and the model answers "2 + 2 = 4". The run on a discrete GPU smaller than the model (GTX 1650, 4 GB, LFM2-8B-A1B) is owed, `TODO.md` "Not yet verified" |
| MOE-9 | Unit test: the same inputs twice give the same placement; the planner makes no runtime call. | macOS, 2026-12-02: `the_same_inputs_give_the_same_placement` passes; `plan_gpu_placement` takes only the header's tensors, the context reservation and the card's figures |
| MOE-10, MOE-11 | Unit tests of each refusal and its text. | macOS, 2026-12-02: `a_card_too_small_for_the_rest_is_refused_with_both_figures` passes; the budget refusal is the specs/0004 path, exercised by `model_reservation_is_taken_refused_and_returned` with the load peak |
| MOE-12 | Unit test that a split plan asks for no mapping; the runtime's log on the real load of MOE-8. | macOS, 2026-12-02: the real split load above runs with `use_mmap` false and its record says `files_released` |
| MOE-13 | Unit test that runs the pattern over every tensor name template of the pinned runtime. | macOS (Metal), 2026-12-02: in the real split load the runtime's own pattern engine moved exactly the 36 tensors `expert_tensor_layer` gives layers 0 to 11, compared as sets from its log lines; `the_host_pattern_names_only_the_chosen_layers_expert_tensors` passes |
| MOE-14 | Unit test of the record fields; the record of the real load of MOE-8. | macOS (Metal), 2026-12-02: the real split load's facts carry the planned placement; the record writes `host_expert_layers`, `card_bytes`, `host_bytes` and `model_file_mapped` |
| MOE-15 | Unit test of the planner with a shared-memory device. | macOS, 2026-12-02: `a_gpu_sharing_host_memory_never_splits` passes. Jetson run owed under specs/0102 |
| MOE-16 | The existing GPU and CPU load tests pass unchanged; the planner keeps every dense model whole. | macOS, 2026-12-02: `a_dense_model_keeps_the_rule_of_specs_0004` passes; `cargo test -p anet-explain` 119 of 119 pass (one timing test failed under the parallel run, 3.86 s wait while the suite loaded models, and passed alone with 0.71 s); `cargo check --workspace --all-targets` and `cargo clippy -p anet-gguf -p anet-explain -p anet-coverage -p anet-serve --all-targets --no-deps -- -D warnings` clean |
| MOE-17 | Linux (Docker): after a CPU load in process and in a worker, `/proc/<pid>/maps` shows no `memfd` of the model and the process's shared memory does not hold it. | Linux arm64 (Docker Desktop on the Apple M4, Debian 12, delegated cgroup), 2026-12-02: this build repacks no weight (the runtime's build pins arm64 Linux to `armv8-a`, `TODO.md`), so the rule maps the sealed copy, and `the_worker_holds_the_model_and_nothing_of_the_engine` passes on that rule; `a_sealed_cpu_load_reads_the_copy_and_lets_it_go` passes the rule check and then loads a forced read plan through `load_planned`: no `anet-bundle-file` mapping remains and shared memory grows by 0 bytes, for Granite 1B (821,847,360-byte file) and Qwen3 0.6B (484,220,320). The read decided by the rule itself is owed on x86-64 Linux, where AVX2 repacks Q4_K, `TODO.md` "Not yet verified" |
| MOE-18 | Linux worker test: after the load the service holds no descriptor of the model's sealed copy (`/proc/<pid>/fd`); a reload after a worker crash verifies from the store and answers. | Linux arm64 (Docker), 2026-12-02: `worker_release` builds and runs, and on this build, which repacks nothing, it takes the mapped path (WRK-5 unchanged); the 15 worker tests pass. The release itself is owed on x86-64 Linux, `TODO.md` "Not yet verified" |
| MOE-19 | Unit test of the reservation arithmetic; Linux: the budget's reserved bytes after the load equal the estimate of what is held, and measured resident growth is below it. | macOS, 2026-12-02: `model_reservation_is_taken_refused_and_returned` and the budget tests pass with the load peak and the held figure. Linux arm64 (Docker), 2026-12-02: the same tests pass (`budget::` 8 of 8, `model_reservation` 1 of 1), and after the forced read loads the budget holds exactly the held figure: 844,710,970 bytes for Granite 1B, 492,616,471 for Qwen3 0.6B |
| MOE-20 | Linux worker test with the delegated cgroup: an expert model loads and answers under the cap computed for it. | Owed on x86-64 Linux with a delegated cgroup, `TODO.md` "Not yet verified"; the worker's cap is the engine budget, which the reservation of MOE-19 covers |
| MOE-21 | `anet-coverage compare` with anet and llama-server in turns, 3 rounds, on each expert model this Mac holds, on CPU, 4 threads; table and chart in `specs/0064-engine-comparison/results/`. The x86-64 floor run owed. | macOS arm64 (M4, 10 cores), 4 threads, 4,096 context tokens per request, Q4_K_M, median of 3 rounds with all four engines in turns, 2026-12-02 (`results/granite-3b-a800m.*.json`, `results/lfm2-8b-a1b.*.json`, `comparison.md` and its charts). Granite 3B-A800M, anet against llama-server: one request 102 against 96 tokens/s, first token of a 2,302-token prompt 12 against 14 s, four at once 105 against 91 tokens/s. LFM2-8B-A1B: 62 against 64 tokens/s (3 % behind, inside the 5 %), 14 against 17 s, 71 against 71 tokens/s. Met on this Mac; the x86-64 floor run is owed (`TODO.md`). ik_llama.cpp leads both on long-prompt reading and output (`TODO.md`) |
| MOE-22 | The same runs, peak private memory row. | Not met as worded, 2026-12-02, Granite 3B-A800M on macOS: anet 4,155 MiB against llama-server's 3,017 MiB with its prompt cache off; anet with its prefix store off 3,018 MiB, level. The difference is anet's prefix store (one context's state, 1,024 MiB, reserved by specs/0077), which the wording sets against a llama-server without its cache, and an overrun of that store beyond its reservation (`TODO.md`). LFM2-8B-A1B keeps no store, being recurrent, and holds 5,139 against 5,341 MiB with llama-server's cache on. Withdrawn 2026-12-03 and replaced by specs/0128 PSA-8, met: with both stores off anet holds 3,018 against llama-server's 3,018 MiB on Granite and 5,139 against 5,145 on LFM2; with its store fixed anet holds 3,750 MiB on Granite against llama-server's 4,109 with its cache on |

## Design

**Nothing new is imported.** The expert feed-forward code, the CPU repack kernels for experts, the GPU operators, the placement override and the converter are already in the pinned runtime and its binding. This spec wires them, removes the double hold on Linux, and proves them.

**Checks before the runtime.** `anet-gguf` reads the expert keys with the rest of the header. The checks of MOE-4 mirror the runtime's asserts one for one, so a file that would abort the process is refused with a typed error instead. MOE-5 adds the checks the runtime makes later or not at all.

**One hold on Linux.** A CPU load of a sealed copy passes `use_mmap = false`, so the runtime reads each tensor into exactly one buffer: the repack buffer where a kernel exists, the CPU buffer otherwise. In process, the files are dropped at the end of `load_files` as today, which now frees the copy. In worker mode the worker's load reply says it loaded without mapping, and the service then drops its `VerifiedBundle` for that model (MOE-18). A worker crash already reloads by verifying from the store, so nothing needs the old copy. On macOS and Windows the file is a disk file and its mapped pages are a cache the system can drop, so those loads stay mapped.

**Reservation.** The estimator gains a "held once" figure: the sum over tensors of the repacked size where the build repacks it and the stored size otherwise, plus the tied-output copy. A sealed CPU load reserves the copy plus that figure plus contexts, and shrinks to the figure plus contexts once the copy is released. Unsealed CPU loads keep the specs/0022 figure (weights plus repack), because their mapped pages are counted conservatively.

**Worker cap.** The worker's cap is computed from the same estimate; it now includes the weights held once, because they live in the worker's memory instead of the service's.

**CPU speed.** The repack kernels already cover expert weights. MOE-21 is measured first; any row more than 5% behind is traced to its cause with the cause-hunting method of specs/0064 and fixed in this spec, or stopped with the owner if the fix would change another spec.

**GPU placement.** `plan_gpu_offload` becomes a pure function of the header's tensor list, the context estimate, the device's free bytes and whether it shares host memory, returning either "everything on the card" or "experts of the first N layers in host memory". N is the smallest number for which what remains on the card fits. The first layers go to host memory because that is the order the runtime's own option uses, so our results can be compared with published ones. The load passes one override pattern covering layers 0 to N−1, built from the estimator's expert name list, so the estimator and the override can never disagree about what an expert tensor is (MOE-13). The binding's ready-made helper is not used, because it misses the `gate_up` tensors. A split load is never mapped (MOE-12), and its host reservation is the sealed copy where there is one plus the host-side weights, shrunk as in MOE-19.

Alternatives considered:

- **A site setting for the number of layers.** Not chosen (owner's decision): the engine computes it from the header.
- **All experts in host memory whenever the model does not fit.** Simpler, and the reports show it leaves most of a mid-sized card empty and halves the speed against a tuned split.
- **Layer offload for every model, dense ones included.** A larger change to specs/0004 with a different speed profile. Left out and tracked.
- **Leave the GPU fit to the runtime's automatic fitting.** It works after the model is opened; our rule is that a refused load costs nothing and is decided before runtime code runs (specs/0004, CAP-3).
- **Turn repack off on Linux to keep the mapped copy as the only hold.** Halves memory too, but the repack kernels are the fast path on both the AVX2 floor and arm64; specs/0022 measured the speed they buy.
- **Unmap the copy's repacked ranges after load.** The pages of a sealed copy belong to the file, not the mapping, so unmapping frees nothing while any part stays mapped.

Trade-offs made on purpose:

- A sealed CPU load now reads the weights instead of mapping them, so it briefly holds the copy and the buffers together, as the reservation states; the copy is then freed for the model's whole life.
- The split is planned from the card's free memory at load time. A second program taking memory on the card afterwards can make a later context fail; the context plan of specs/0022 already refuses that case with a reason.
- Records are taken on the machines at hand. The 30B and 35B models, every discrete-GPU figure and the x86-64 floor figures are owed on other machines and do not hold the spec at Approved (specs/README.md, step 5).

Reversible later: the choice of first layers, the automatic N, and the reservation rule, each without a change to stored records. Returning to mapped loads on Linux is one flag.

Open-source search (SPEC-19): the pinned language-model runtime already has expert models, CPU repack kernels for them, both GPU operators and the tensor placement override, and its command-line tool has the layer-count option whose order this spec follows; the binding exposes the override. Taken: all of these, as they are. Rejected: the binding's expert helper (wrong pattern), and a community patch that keeps frequently used experts on the card (not in the runtime, no maintained source).

## Risks and open questions

- Unverified: every figure under "Cited" and both guesses. The floor model may not fit 2 GB once measured; the record will say "too big" and the floor then has no expert model.
- Unverified: how much RAM the GTX 1650 machine has. The 8B model needs about 5 GB of host memory beside the card.
- MOE-21 may show a gap whose cause is inside the runtime's kernels, which this spec does not change. Such a row would be recorded and taken to the owner.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-02 | Draft | Claude | Written after a code read of the pinned runtime, the binding and the estimator; no code changed |
| 2026-12-02 | Approved | Ibrahim Rayamah | "keep qwen 3, yes and also split should be automatic, lets not only focus on GPU but CPU speed and efficiency is important too, you can start". The CPU requirements MOE-17 to MOE-22 were added on that instruction and the Linux double hold found while adding them |
| 2026-12-02 | Approved | Claude | Two wordings corrected during the build, to be confirmed by the owner: MOE-13 now covers an expert weight's bias and scale tensors, because the runtime's own expert pattern moves them with the weight and leaving them on the card would cost a copy between devices per layer; MOE-17 now maps a sealed copy when nothing is repacked, because then the mapping is the only hold and reading would only add a second copy while loading. Found while building: the runtime also aborts on a `qwen35` multi-token-prediction layer count not below the block count and divides by a full-attention interval of 0; both are refused by the estimator (MOE-3 tests) |
| 2026-12-02 | Approved | Claude | Found while recording MOE-2: the header reader refused per-layer counts stored as signed 32-bit arrays, which the runtime's loader takes (`get_arr` accepts u32 and i32), so LFM2-8B-A1B could not load; `anet-gguf` now reads them and refuses a negative entry (`signed_per_layer_arrays_are_read_and_negatives_refused`). Found while taking the Linux evidence: Linux arm64 builds repack nothing (`TODO.md`) |
| 2026-12-02 | Approved | Claude | MOE-21 measured on macOS arm64 against llama-server and met on both expert models; MOE-22 not met on Granite 3B-A800M by 43 MiB, cause not traced. Found by the same runs and recorded in `TODO.md`: prefix reuse is off for models with recurrent layers (LFM2 repeated prompt 15 s against 0.05 s), and ik_llama.cpp leads on long-prompt reading and output |
| 2026-12-02 | Approved | Claude | Traced MOE-22: without their prompt stores anet and llama-server hold the same (3,018 against 3,017 MiB); the gap is anet's prefix store and a store overrun (`TODO.md`). MOE-22 compares anet with its store against llama-server without one; proposed wording, to be approved by the owner: both engines with their host prompt stores off, or both at the same limit |
| 2026-12-02 | Approved | Claude | specs/0128 (Draft) proposes replacing MOE-22 with PSA-8 (anet and llama-server both with their prompt stores off) and bounds what the store adds by PSA-7; MOE-22 is withdrawn only when 0128 is approved |
| 2026-12-03 | Approved | Claude | MOE-22 withdrawn on the owner's approval of specs/0128 ("Approve, build it") and replaced by its PSA-8, which is met on macOS arm64 |

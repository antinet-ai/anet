# Antinet TODO

Open work and decisions found while checking the cloned components against the Antinet architecture (2026-11-01).

## First priorities (decided 2026-11-05)

Do these first, in this order, before anything else in this file. Antinet is model-agnostic infrastructure, so they come before customer features such as alarms and sensor patterns.

- [ ] **1. Model coverage, proven by tests.** The chat runtime is built to run any GGUF that llama.cpp supports with the model's own chat template, but it has been tested on Qwen3 0.6B only. Build a compatibility suite and run it on the main families (Llama, Qwen, Gemma, Mistral, Phi, DeepSeek, Granite and others, at the sizes the hardware floor allows), each imported as a signed bundle. Per model, check that its template renders, the control-token refusal (specs/0018) holds with its own control tokens, it starts with one BOS, grammars and JSON-schema answers work, and memory and speed stay within the budget. Record the results per model and family, so "supported" means "tested". Needs approval to download the model files.
  - Done 2026-11-06 (specs/0021): `anet-coverage` and committed records for nine families (Llama, Qwen2.5, Qwen3, Gemma 3, DeepSeek-R1-Distill, Granite 3.3, SmolLM2, Phi-4-mini, Mistral 7B), every check passing. Two findings for the next spec, from that spec's status log: the memory reservation is a flat factor, over by a fifth to a third once the mapped weights the private-memory measure leaves out are counted, and the CPU repack doubles the weights on the floor (fixed 2026-11-06 by specs/0022: the reservation is estimated from the header and the repack is a site setting); and a template that rejects the system role (Mistral v0.3) needs a product decision on folding the system prompt into the first user message.
- [x] **2. Vendor surfaces over the local service.** Vendors integrate from Python, C#, Node and similar, but the decision loop (running a decision model, deciding, recording the operator's action, reading explanations and records) is reachable only from in-process Rust. Add it to the local service with the same login, roles, bounds and records as chat. Then tool calling and embeddings (see "More of the API" under the serve layer goals).
  - Done 2026-11-06 (specs/0023): the task, decision, explanation, action, records and settings routes over the unchanged pipeline; tool calling on both chat routes as one grammar-constrained JSON format; `POST /v1/embeddings` on bundles of role `embedding` under the new `Embed` action. Follow-ups from that spec: a command that creates the decision records stream for a site and hands the initial key to the auditor (today only a product's own code calls `DecisionRecords::create`, so `anet serve --records` needs a stream that exists); a route for `ShredRecords`; a tool-call check in `anet-coverage` across the model families (needs the downloads again); native tool-call formats if that check shows the generic format loses calls; `ChangeThreshold` stays reserved for the training spec.
- [ ] **3. More model formats.** The decision runtime accepts only OpenVINO IR (`.xml` plus `.bin`), and the signed runtime bundle packages only OpenVINO's IR reader, although Intel's 2026.4.1 package also has ONNX, PyTorch, TensorFlow, TensorFlow Lite, PaddlePaddle and GGUF readers. Accept ONNX directly, adding its reader to the bundle with fuzzing (AGENTS.md section 1), so the accepted formats are GGUF for language models and IR plus ONNX for everything else. Add a conversion tool for the vendor's build machine that turns Hugging Face safetensors into GGUF or IR, signs the result and records its provenance, so nothing converts models on site. Later, language models through OpenVINO for Intel NPUs and GPUs (see "The OpenVINO backend for the NPU" under the serve layer goals).

## Gaps between the plan and the code

- [x] **Relicense Quaynor to Apache-2.0.**
- [x] **Add an OpenVINO backend.** Done as `anet-decide` (specs/0005): signed runtime bundle, IR decision models from buffers, CPU device. GPU and NPU devices are goals below.
- [x] **Give TSPulse a runtime.** Done as specs/0013: `tools/anet-sensor-export` exports the scorer to IR (input `window` f32 [1, 513, 1]; outputs `forecast_error`, `time_error`, `frequency_error` f32 [1]), checked against the vendor's model at export, and `anet-sensors` runs it as the `sensor-pattern` task on the pipeline. Its memory was measured on Linux and macOS (see the decision runtime goals).
- [ ] **Check how Laya's decision head is exported.** The Laya repo ships an `rl_agent_config.json` on top of the mmBERT encoder. Confirm whether a GGUF conversion keeps that head, since Quaynor's `encoder.rs` and `crossencoder.rs` only cover plain encoders.
- [ ] **Plan the Python training job on site.** PEFT, Transformers and MAPIE are Python, so weekly adapter training needs Python and PyTorch on the factory machine next to the Rust runtime.
- [ ] **Split calibration between training and runtime.** Run MAPIE at training time to compute confidence thresholds, store them with each model, and have the Rust runtime only read and apply them.
- [ ] **Pick the Gemma 4 size for explanations.** Gemma 4 (April 2026, Apache-2.0) comes in E2B and E4B sizes that suit factory CPUs. On the 8 GB minimum the explainer must stay near 1B parameters; 16 GB allows 2–4B.
- [ ] **Re-download Laya-multilingual when it is approved.** The weights were removed on hold. Source: `convaiinnovations/laya-multilingual` on Hugging Face.
- [ ] **Fetch OpenVINO submodules if we build it from source.** They are not downloaded; skip this if we use the prebuilt packages.
  ```bash
  git -C vendor/openvino submodule update --init --recursive --depth 1
  ```

## Model store and signing

- [ ] **Windows model store (specs/0002, approved).** The code and its Windows tests are written and compile, lint and link for Windows from this Mac, but none has run. On a real x86 Windows box with the Vulkan SDK and NASM: run `cargo test -p anet-trust -p anet-sign -p anet-explain` with `TEST_MODEL` set, then `--ignored` after setting the `ANET_TEST_*` directories the ignored tests name, then repeat as LocalSystem and as a virtual service account.
- [x] **Upstream `load_from_file_ptr`.** Sent as utilityai/llama-cpp-rs#1188 (2026-11-03, from the fork iBz-04/llama-cpp-rs). Still to do: drop `engine/patches/llama-cpp-2` once a release contains it; the upstream signature takes `*mut c_void`, so the call in `anet-explain` changes with it. The patch also carries the `token_to_piece_bytes` buffer fix of specs/0018 (CTL-8), which needs no upstream change because upstream has rewritten that function; dropping the patch on an upgrade loses nothing.
- [x] **Warnings from the patched llama-cpp-2.** Capped in the copy's own manifest on 2026-11-03 (specs/0002 status log), the same treatment crates.io gives the code.
- [ ] **Size the memory cap for sealed model copies on Linux.** The kernel cannot reclaim a sealed copy without swap. A CPU model keeps its copy while loaded, so the cap must include the full model size. A GPU model frees its copy after loading, but during the load it also holds the CPU-side tensors in page-locked memory, which for Gemma 4 include its large per-layer embeddings.
- [ ] **Consider fs-verity on Linux to drop the in-memory copy.** It gives the same guarantee with reclaimable memory, but Debian's default ext4 leaves the `verity` feature off, XFS lacks it, and it could not be tested here because the Docker Desktop kernel has no `CONFIG_FS_VERITY`. Needs a test machine with verity enabled on ext4, f2fs or btrfs.
- [ ] **Support split GGUF models.** They fail to load from a sealed copy because llama.cpp finds the later parts by the first file's name. `llama_model_load_from_splits` with `VerifiedBundle::file_path` would work, but `llama-cpp-2` 0.1.154 does not expose it.
- [x] **Make the security log tamper-evident (specs/0003).** Done: `anet_trust::security_log` (hash chain plus evolving-key MAC, append-only files, fail-closed recording) and the `anet-audit` tool. Still to run on Windows: the LOG-5 and LOG-7 Windows tests. Later specs: a checkpoint signed by the TPM site key, and writing the log head into the OS event log as an external witness.

## Resource budget goals (specs/0004, not verifiable here)

- [ ] **Operating-system enforcement of the budget.** The engine refuses what exceeds its budget, but nothing outside it enforces the cap. The deployment guide must ask the site for a cgroup v2 `memory.max` and `cpu.max` on the vendor's service on Linux and a job object with a memory limit and CPU rate control on Windows, and the Windows and Linux test boxes must show the engine staying inside them.
- [ ] **Idle class for the compute threads on Windows.** Windows threads start at normal priority whatever their creator's, so only the chat worker is in background mode there. Needs llama.cpp's threadpool priority (`ggml_threadpool_params.prio`, LOW is `THREAD_PRIORITY_BELOW_NORMAL`) through `llama-cpp-2`, which 0.1.154 does not expose: a second upstream change or a patch like `load_from_file_ptr`, then a Windows run that reads the compute threads' priorities.
- [ ] **Idle class for the compute threads on macOS.** Whether ggml's pthreads inherit the worker's `QOS_CLASS_BACKGROUND` is not documented by Apple and was not measured. Development platform only.
- [ ] **GPU memory peak.** A GPU load reserves one file size for the sealed copy and page-locked host tensors during the load and keeps it afterwards. Measure the real peak and what stays on the host once a GPU machine exists, and tighten the factor.
- [ ] **Compute-buffer bound stays a bound (specs/0022).** `anet-coverage` now checks the bound `n_ubatch × 4 × (n_vocab + 32 × n_embd + n_ctx × n_head)` against llama.cpp's own compute buffer on every model it records; on the ten coverage models it holds at 1.2 to 4.5 times the real buffer, which is most of what the reservation still has over llama.cpp's total. Tighten it with llama.cpp's own dry run (`no_alloc` load plus `llama_get_memory_breakdown`) once a C API exposes the breakdown, or with a graph-shaped bound (logits plus the feed-forward activations of one micro-batch) proven on the coverage set. Rerun the Linux measurement test (`memory_growth_and_compute_threads_stay_within_the_budget`) whenever the explanation model changes, and before Gemma 4 is chosen.
- [ ] **Sliding-window cache at full size (specs/0022 finding).** The runtime uses llama.cpp's default `swa_full = true`, so a Gemma 3 window layer holds as many cells as a dense one (44 MiB for 22 window layers at a context of 2048 where 22 MiB would do). `llama-cpp-2` 0.1.154 does not expose `swa_full`; add it to the patch, turn it off, measure Gemma 3 at 2048 and 32768, and switch the estimator's `RUNTIME_SWA_FULL` with it.
- [ ] **Repack off on the floor (specs/0022, MEM-8).** `repack` off halves the weight memory of a Q4_K_M model (no second copy) at a speed cost nobody has measured on an x86 floor machine; the Windows pass times tokens per second with and without it and the deployment guide says which to set.

## Decision runtime goals (specs/0005, not verifiable here)

- [ ] **Run anything on Windows.** `LoadLibrary` of a file the store holds open with read-only sharing rests on the documented sharing rules; the module check in `anet-decide/src/images.rs` (`K32EnumProcessModules`, `GetModuleHandleW` by full path) compiles and lints but has not run. Run `cargo test -p anet-decide` with `ANET_TEST_OPENVINO_DIR` set to the unpacked Windows archive on the Windows box, and read the module list after a model load.
- [ ] **GPU and NPU devices.** Only `CPU` is compiled for. An Intel Core Ultra box with the NPU driver is needed to add the NPU plugin to the runtime bundle, compile for it, and measure what it keeps in host memory.
- [x] **Memory factors on real models.** Measured on the exported TSPulse scorer (specs/0013): the compiled graph takes 80 MB on Linux arm64 and 95 MB on macOS against 12.8 MB from the old rule, so the rule is gone. The caller now declares an allowance of at least the entry plus twice the weights, the whole allowance is reserved, and the worker measures the private memory growth over compile and a warm-up inference and refuses a model above its allowance; the `model_loaded` event records both figures. Still to do: read the figures on the Windows box and on an x86 Linux machine (oneDNN kernels differ from the arm ones), and set each product's allowances from them.
- [ ] **Adapter bundles for decision models.** `BundleKind::Adapter` is refused by `DecisionModel::load`; the weekly training spec decides whether a site adapter is a whole IR or a delta.
- [ ] **Laya ports.** TSPulse's ports are recorded in specs/0013 and the export tool's `provenance.json`, and its task is `anet-sensors`. Still to do: export Laya to IR, record its ports, and write the alarm task on top of `DecisionModel::infer`.
- [ ] **Android.** OpenVINO ships no Android package, so every runtime load fails at the first library there. The crate compiles and lints for `x86_64-linux-android` only.
- [ ] **Thread classes of TBB workers beyond Linux.** On Linux every thread the runtime created ran under `SCHED_IDLE` (DEC-11). macOS inheritance of `QOS_CLASS_BACKGROUND` by TBB workers and Windows priorities are unmeasured, as for specs/0004.
- [ ] **Build OpenVINO from source for releases.** The runtime bundle is made from Intel's compiled 2026.4.1 archive today. For a reproducible release the controlled build machine should build the same tag from `vendor/openvino` (submodules not yet fetched) and sign that, so the SBOM can name source commits and not only downloaded files. The engine does not change; only how the bundle is produced.
- [x] **A signing tool for runtime bundles.** `anet-sign runtime <archive> --platform ... --out ... --key ... --version ...` (specs/0007). Still to do on the Windows box: package the Windows archive and load it, since its DLL names come from the build rules, not from an unpacked archive.

## Release SBOM goals (specs/0006, not verifiable here)

- [ ] **Run `anet-sbom` on the controlled build machine.** The release process does not exist yet; when it does, each release target runs `anet-sbom write` with the commit it built, every bundle it ships, and the vendor key, and keeps the document and its envelope with the release.
- [ ] **Vulnerability matching.** The 24-hour reporting duty needs a vulnerability source (cargo-audit's advisory database for crates, Intel's advisories for OpenVINO) matched against each release's SBOM, and a process for who is told.
- [ ] **Model cards.** CycloneDX's `modelCard` (training approach, datasets, their provenance and consent) is not written yet; it waits for the training spec that records where each vendor's and each factory's data came from.
- [ ] **Intel's components by commit.** The OpenVINO libraries are listed by file hash and the descriptor's version; building OpenVINO from source (goal above) would let the SBOM name the source commit.

## Alarm record goals (specs/0008, not verifiable here)

- [ ] **Check the transition table against the ISA-18.2 text.** The table follows published summaries and OPC UA Part 9; a reviewer with the standard should check it against its Figure 4 and Table 10 before the vocabulary reaches operator screens.
- [ ] **OPC UA transport.** `anet-alarms` fills records from Part 9 snapshots but reads nothing from a server; the data-source decision (OPC UA, historian, SCADA logs) comes first, then a client that subscribes to conditions and applies `ConditionActive`, `ConditionCleared`, `Acknowledge` and the shelving and suppression events as they arrive.
- [ ] **Storage and pseudonymised operator identifiers.** Records and their histories live in memory; the storage spec writes them encrypted at rest with operator identifiers pseudonymised (AGENTS.md section 7) and deletes old records on a schedule.
- [ ] **Latching while suppressed.** A latching alarm that becomes active and clears while suppressed lands as Return to Normal Unacknowledged or Normal, not as Latched; decide with the site whether such alarms should latch on landing.

## Decision record goals (specs/0009, not verifiable here)

- [ ] **Where the site data key lives.** `anet-records` takes the 32-byte site key from the vendor's product at start and never writes it; sealing it in the machine's TPM belongs with the site signing key (signing design). A product that stores it next to the records would void the encryption.
- [ ] **Training export.** Reading back decisions and actions with held-out marks works; the export format the Python training job reads, and the test gate that refuses held-out cases, wait for the training spec and the Python-on-site decision.
- [ ] **Retention schedule.** `shred_day` refuses the current day and days within retention; the job that calls it daily, and the site's chosen retention (at least six months of logs under the AI Act, which the plaintext fields satisfy after shredding), are deployment matters.
- [ ] **KVKK review.** The pseudonymisation meets the GDPR definition; a review against Türkiye's KVKK is for the site's lawyers.

## Task pipeline goals (specs/0011, not verifiable here)

- [x] **Explainer on the explanation runtime.** Done as `anet_pipeline::ModelExplainer` (specs/0012): greedy under a sentence grammar, thinking off, a worker-side token cap, a refusal before generation when the prompt would not fit, and an explanation record naming the writer. The prompt wording and the Gemma 4 size are tuned once the model is chosen (goals below).
- [ ] **Calibrated thresholds.** The site gives the threshold today; MAPIE at training time should store calibrated thresholds with each model bundle and the pipeline read them from the bundle.
- [ ] **Real tasks.** The sensor task is `anet_sensors::PatternTask` (specs/0013). The alarm task (Laya) is written once its model is exported; `AlarmRecord::transition_reference` is ready for its input reference.
- [ ] **Operator screens.** Confidence shown the same way everywhere (ISA-101) is the vendor's screen work; the pipeline's `Decision` carries the confidence and the threshold for it.

## Operator explanation goals (specs/0012, not verifiable here)

- [ ] **Prompt and model tuning.** The system prompt and the user message in `anet-pipeline/src/explainer.rs` were written against the test model only; once the production explanation model is chosen, read its explanations on real cases in the site's language and tune the wording, the context size and the cap. The tests check shape, bounds, repeatability and records, not wording.
- [x] **Special-token text in message content.** Done as specs/0018: a conversation whose text adds, removes or reorders a control token is refused on every path (400 `control_token_in_content` from the service), generated control tokens add no text, and a doubled leading BOS is dropped. Still to do with the production explanation model: run `control_tokens_in_content_are_refused_on_every_path` and `ordinary_text_tokenizes_as_before` on it with its own control-token spellings, read its template for control tokens written depending on content, and confirm a prompt starts with one BOS where its vocabulary adds one (CTL-6). Tokenizing content without special parsing instead of refusing it stays the upgrade if a site needs such text, and needs a template engine that marks input text.
- [ ] **Streaming to the screen.** `PendingExplanation::wait` gives the whole text; a product that wants tokens as they come needs a streaming handle, and the record must still be written once at the end.
- [ ] **Explanations on Windows.** The pipeline tests and the explainer tests have not run there; the explainer test fixture (`anet-pipeline/tests/explainer.rs`) hard-links the model next to it like the explain crate's tests.

## Sensor pattern goals (specs/0013, not verifiable here)

- [ ] **Where sensor windows come from.** `anet-sensors` judges windows the application hands it; the intake decision (OPC UA, a historian, SCADA logs) decides who builds the 513-sample windows and the reference series.
- [ ] **Floor scale and urgency bands on real data.** The site's scale and bands were only exercised on synthetic signals. On a noisy sine the time and forecast modes sit near half the floor at a scale of 1, while the frequency reconstruction's baseline error is ten times the time mode's, so a site that enables the frequency mode needs a scale set from its own data. The training spec may replace both with calibrated values.
- [ ] **Smoothing across windows.** The vendor's pipeline smooths scores over eight consecutive windows; the task scores one window. Decide with the site whether consecutive decisions are smoothed on the product side.
- [ ] **Inference time on the CPU floor.** One inference of the nine-row graph takes about 70 ms at one thread on this Mac; measure it on the Windows box and on an N100-class CPU.
- [ ] **Sensor wording in explanations.** The explainer's prompt was tuned on alarm summaries; read its texts on sensor summaries once the production explanation model is chosen.
- [ ] **Export from the controlled build machine.** The IR was exported here with `uv run --locked`; the release process should export, sign and record the provenance file on the build machine so the SBOM names the checkpoint commit.
- [ ] **Memory growth masked by the allocator's cache (SEN-15).** A large block freed before a model load stays in macOS libmalloc's large cache and in the footprint, so the load's measured growth under-reports by up to the cached size; `MallocLargeCache=0` showed it, and `malloc_zone_pressure_relief` did not release it. Argon2id now bypasses the allocator (specs/0014). If another large, short-lived allocation appears before loads, measure the growth from allocator statistics (`malloc_zone_statistics`, `mallinfo2`) instead of the footprint, which needs a change to SEN-14.

## Access control goals (specs/0014, not verifiable here)

- [x] **The transport spec.** Implemented as specs/0015 (serve layer): `anet-serve` listens on a Unix socket or named pipe, reads the peer's account from the kernel, and logs bound programs in through `login_bound`; people log in over the connection. Mutual TLS between machines stays a goal under the serve layer. In-process callers remain the vendor's product and its own threads.
- [ ] **A site identity provider.** Windows domain accounts and OPC UA user certificates for people, and a second factor (CR 1.1 RE(2)). The password store is the floor that works on every machine offline.
- [ ] **Dual approval (CR 2.1 RE(4), SL-4)** for model promotion, if a site asks for it.
- [ ] **Argon2id on the weakest supported CPU.** One verification at 19 MiB, 2 iterations, 1 lane was not timed on an N100-class CPU; the Windows pass times it. If it exceeds a second the parameters stand, since a login is not on the alarm path.
- [ ] **Password blocklist on the controlled build machine.** The 100,000-entry list is `xato-net-10-million-passwords-100000.txt` from SecLists (MIT), checked in as `anet-trust/src/access/blocklist.txt`; the release process should record its commit in the SBOM.
- [ ] **The training-loop actions.** `ExportTrainingData`, `PromoteModel`, `RollBackModel`, `ChangeThreshold` and `StartTraining` are declared in the schema and the base policies with no operation bound to them; the training spec binds each.

## Serve layer goals (specs/0015, not verifiable here)

- [ ] **Inference time on the floor (SRV-19).** On this Mac the first token of a 32-token answer to a 60-token prompt arrived after the model load plus about 0.3 s; the N100 figure is the Windows pass's.

- [ ] **Mutual TLS between machines.** The listener type of SRV-1 is where a `rustls` listener with a site certificate authority attaches, so a program on another machine can reach the service; peer identity then comes from the client certificate.
- [ ] **More of the API.** The Anthropic Messages API is done (specs/0020: `POST /v1/messages`, streaming, its error shape, `x-api-key`); tool calling and embeddings are done (specs/0023: tools on both routes under a grammar built from the tool set, `POST /v1/embeddings`). Still to do, each its own spec: the OpenAI Responses API; `count_tokens`; vision, which needs a vision projector whose download needs approval; the `allowed_tools` form of `tool_choice` and native tool-call formats (specs/0023, Risks).
- [ ] **A model worker in its own process.** `WorkerProcessEngine` behind the `Engine` trait of SRV-20: our runtime in a child under a job object or cgroup, so the operating-system cap of specs/0004 wraps the model; and `ChildServerEngine`, llama-server behind a private socket with the sanitising proxy, if a site ever needs its API breadth. Both are reversible choices recorded in specs/0015.
- [ ] **Service packaging.** A Windows service wrapper and a systemd unit for `anet serve`, the dedicated operating-system account, and the cgroup and job object of specs/0004, in the deployment guide.
- [ ] **The OpenVINO backend for the NPU.** llama.cpp's in-tree `ggml-openvino` backend (present at the pinned commit) runs GGUF on Intel CPU, GPU and NPU through the OpenVINO 2026.4.1 runtime `anet-decide` already bundles; whether `llama-cpp-sys-2` can be built with it, what it keeps in host memory and how the NPU's Q4_0 and stateless limits affect the explanation model are a separate spec.
- [ ] **ModelPack import.** A reader for CNCF ModelPack and Docker model artifacts, if sites bring models packaged that way; today a site imports a GGUF file and the service signs it.
- [ ] **A web UI.** Not planned; a site that wants one points an existing OpenAI-compatible UI at the socket.

## Not yet verified

- [ ] **Set up the Windows test box.** Use the other PC if it is x86-64 with AVX2, otherwise an N100 or N150 mini PC, with Windows 11 IoT Enterprise LTSC (free 90-day evaluation). Install VS 2022 Build Tools (C++ and Windows SDK), rustup (MSVC), CMake, NASM, LLVM, the Vulkan SDK, Git and the test model, and turn on OpenSSH Server so the suites can run from the Mac. For the gated tests: a FAT32 or exFAT USB stick, a `\\localhost` share and a mapped drive on it, a VHDX mounted into a folder, a second account, Developer Mode and PsExec. The no-AVX2 refusal check (specs/0001) needs Intel SDE (`-nhm`) or an old Celeron box.

- [ ] **CPU floor on real x86 machines (specs/0001).** Run a native x86 build and read its `CMakeCache.txt`, and load a model on a supported CPU. On Windows, check that the MSVC build refuses cleanly on a CPU without AVX2, and confirm which instructions `/arch:AVX2` emits beyond the checked ones (MOVBE is unconfirmed).
- [ ] **GPU loads.** No model has been loaded on a GPU. On Linux, check that a Vulkan load works from the sealed copy with `use_mmap` off, and that the copy and the page-locked buffers are freed once loading ends.
- [ ] **Linux build with Vulkan.** The default Linux build enables Vulkan but has never been built, because Debian 12's Vulkan headers are too old for the pinned llama.cpp. The Linux tests ran on a CPU-only copy.
- [ ] **Windows pass over every spec (decided 2026-11-03).** No crate has run on Windows; every spec is Implemented on macOS and Linux evidence and is gone over again on the Windows PC. Per spec, what the pass must run and write back into the evidence rows:
  - 0001: a native x86 build with its `CMakeCache.txt` read, a model load on a supported CPU, the refusal on a CPU without AVX2 (Intel SDE `-nhm` or an old Celeron).
  - 0002: `cargo test -p anet-trust -p anet-sign -p anet-explain` with `TEST_MODEL`, then `--ignored` with the `ANET_TEST_*` directories, as the user, as LocalSystem and as a virtual service account (WIN-1 to WIN-12).
  - 0003: the LOG-5 and LOG-7 Windows tests.
  - 0004: CAP-6 (`worker_runs_in_the_idle_class`) and a read of the compute threads' priorities.
  - 0022: `anet-coverage` over the coverage models on the x86 build, so the AVX2 repack set (Q4_0, Q4_K, IQ4_NL, MXFP4; never Q6_K or Q8_0) is checked against `CPU_REPACK` there, and the same run with `--no-repack` timed.
  - 0005 and 0007: `anet-sign runtime` on the unpacked Windows archive, then `cargo test -p anet-decide` with `ANET_TEST_OPENVINO_DIR` set to it, and the module list after a model load.
  - 0006: `anet-sbom write` and `verify` on a Windows build.
  - 0008 to 0012: `cargo test -p anet-alarms -p anet-records -p anet-pipeline` with `ANET_TEST_OPENVINO_DIR` and `TEST_MODEL` set, plus clippy with `-D warnings` on all targets natively.
  - 0013: `cargo test -p anet-host -p anet-decide -p anet-sensors` with `ANET_TEST_OPENVINO_DIR` and `ANET_TEST_SENSOR_MODEL_DIR` set to an export made on that box with `uv run --locked`; the inference timing; the precision read-back on an x86 CPU with native bf16 if one is at hand; and the `PrivateUsage` memory reading with the measured figures of the test model and the sensor model written back here.
  - 0015: `cargo test -p anet-serve -p anet-cli -p anet-access` natively with `TEST_MODEL` set, so the named-pipe listener (SRV-1, SRV-2) accepts a client, `GetNamedPipeClientProcessId` and the token SID identify it, the pipe's DACL admits the engine's account and Authenticated Users and nothing else, and `anet run` chats through it; `QueryFullProcessImageNameW` resolves a pinned executable (SRV-5). The crates compile and pass clippy for `x86_64-pc-windows-msvc` from this Mac with cargo-xwin; nothing has run.
  - 0014: `cargo test -p anet-trust -p anet-access -p anet-records` natively, so the access store's directory and file checks (ACC-20, ACC-21) run against DACLs through `tests/windows_store.rs` and the Unix-only `tests/access.rs` cases are repeated by hand; `anet-access init` and a `person add` from a real console, so the echo-off path of `terminal.rs` is exercised; and one Argon2id verification timed on the N100-class CPU.
  - 0020: `cargo test -p anet-serve` natively, so `/v1/messages` and `x-api-key` run over the named pipe.
  - 0023: `cargo test -p anet-serve -p anet-explain -p anet-pipeline -p anet-sensors -p anet-cli` natively with `TEST_MODEL`, `ANET_TEST_EMBEDDING_MODEL`, `ANET_TEST_OPENVINO_DIR` and `ANET_TEST_SENSOR_MODEL_DIR` set, so the task, records, settings, tools and embeddings routes run over the named pipe and the embedding worker's tokenisation and pooling run on the x86 build.
  - 0018: the `anet-explain`, `anet-serve` and `anet-pipeline` tests of the control-token refusal (CTL-1 to CTL-3) natively.
  - 0017: a full `cargo test --workspace` with every test setting, then the temporary directory listed, and once more with one test made to fail, since whether the harness's exit after a failure runs `atexit` handlers on Windows is unverified (REV-2); `anet-access binding set|remove --sid` run by hand, because `tests/commands.rs` is Unix only.
- [ ] **Linux run of the guarded model loads (specs/0014).** `anet-decide`, `anet-pipeline`, `anet-sensors` and `anet-explain` ran with sessions on macOS only; the Linux run needs the Ubuntu 22.04 arm64 OpenVINO 2026.4.1 archive and the Vulkan-free engine copy of the Linux recipe, neither of which is on this machine any more.
- [ ] **Android.** The Android targets are only linted. Nothing has run on a device or emulator.
- [ ] **Load integrity in the code itself.** The TLA+ model checks the copy, seal, hash and load design, and the Linux tests check the code, but no proof covers the Rust code. Kani proofs were deferred.

## Threat model findings (specs/0019, not yet fixed)

- [ ] **The import route reads a path the caller chooses.** `POST /v1/models/import` reads any file the engine's account can read and signs it with the site key; limit it to a directory the site names, or take the file over the connection.
- [ ] **Anchors restrict kinds, not roles.** The site key's limit to explanation models rests on the service; add the roles a key may sign to `TrustAnchor` and check them on verification.
- [ ] **Vendor public key files are not checked.** `anet serve --vendor-keys` reads them without the owner and mode check the site key file gets; a writable file lets another account add a trusted signer.
- [ ] **Fuzz the other external readers.** Envelopes, manifests and GGUF headers (`anet-gguf/fuzz`, specs/0022) are fuzzed; add targets for IR files, `runtime.json`, the access store files, the log parser and the service's request types (AGENTS.md section 1).

## Decisions needed

- [ ] **Security contact and reporting entity.** `SECURITY.md` routes reports through the vendor contract until a dedicated security contact exists; decide the address, the private tracker for report records, and, with legal counsel, which entity submits Cyber Resilience Act reports for Antinet and how Antinet and vendors tell each other within 24 hours.

- [ ] **`AGENTS.md` and `CLAUDE.md` are ignored by git.** The project's rules live only on this machine. Decide whether they belong in the repository (specs/0016 finding 4); `TODO.md` is tracked since that spec.
- [ ] **Role of vLLM Semantic Router.** It is a large Go service built to route requests between LLM servers. Sending unsure cases to a person can come straight from MAPIE's confidence output, so decide whether the router is needed at all.
- [ ] **Python on the factory machine.** Confirm that Python may run on site for weekly training, or choose Rust-based training, which is much less mature.
- [x] **Minimum hardware.** A 4-core x86-64 CPU with AVX2 (Intel N97, N100 or N150, Core 6th gen or later, Ryzen Embedded) and 8 GB of RAM, of which the engine gets about 2 GB beside the vendor's software. An NPU or iGPU is used when present, never required. SSE4.2-only Atoms, Windows 7 and 8, and 32-bit ARM are not supported.
- [ ] **Alarm and sensor sources.** Decide where alarms and sensor data come from (OPC UA, a historian, SCADA alarm logs or something else) so the intake layer can be designed.
- [ ] **Repo layout.** Choose between one monorepo for the Rust runtime, Python training and deployment tooling, or separate repos for Quaynor and Antinet.

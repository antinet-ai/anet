# 0027 Model conversion on the vendor's build machine

| Field | Value |
|---|---|
| Status | Approved |
| Implements | TODO.md "First priorities", item 3, its remaining part: a conversion tool for the vendor's build machine that turns Hugging Face safetensors into GGUF or IR, signs the result and records its provenance, so nothing converts models on site; AGENTS.md section 1 (keep evidence; only a controlled build machine makes releases), section 2 (verify every model before loading it: the signature now covers a parity record), section 3 (record where each model came from; document what it is for and what it cannot do) |
| Affects | New tool `tools/anet-convert-gguf` (Python, uv-locked: drives llama.cpp's own converter at the engine's pinned commit, the parity check and signing); new tool `tools/anet-convert-decide` (Python, uv-locked: Hugging Face classifiers and encoders to IR or ONNX with a parity check and signing); new crate `anet-convert` (Rust, not released: quantizes a GGUF with the engine's own llama.cpp, and tokenizes and evaluates a GGUF for the parity check); `engine/Cargo.toml`; `specs/0027-model-conversion/results/`; `.gitignore`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-08, by the instruction to finish implementing the specs left, with the design as drafted and the record set's downloads approved with it |

## Problem and outcome

A vendor's model starts life as a Hugging Face checkpoint: safetensors, a `config.json` and a tokenizer. The engine runs GGUF for language models and IR or ONNX for decision models (specs/0024), so the vendor converts. Today that means running llama.cpp's converter from whatever llama.cpp checkout is at hand, which need not match the llama.cpp the engine was built with, quantizing with a `llama-quantize` binary of yet another version, or tracing a classifier through OpenVINO by hand with fp16 compression on by default; and nothing records whether the converted model still computes what the checkpoint computed. A model that converts silently wrong (a tokenizer whose ids shifted, a layer the converter misread, weights halved to fp16) fails in front of an operator, and the site cannot tell from the signed bundle where the file came from.

The outcome: on the vendor's build machine, one command per kind turns a checkpoint into the file the engine runs. For a language model it uses llama.cpp's own converter at the exact commit the engine is built from, quantizes with the engine's own llama.cpp, checks that the GGUF tokenizes text to the same ids as the checkpoint's tokenizer and that its next-token distributions match the checkpoint's within recorded bounds, at every step. For a classifier or encoder it converts through OpenVINO at f32 with the task's static shapes, checks the outputs against PyTorch, and writes IR or a single-file ONNX. Either way it writes a `provenance.json` with the source revision and file digests, every tool version, and the parity figures, refuses to sign when parity fails, and signs the directory with `anet-sign`, so the provenance travels inside the signature. Committed records of public checkpoints converted this way, then loaded by `anet-coverage`, show the path works end to end.

## Intent

Give vendors two locked, reproducible conversion tools whose output the engine is certain to read, whose fidelity to the source checkpoint is measured before signing, and whose provenance is part of what is signed.

## Context

Each fact says whether it was measured, read from source, read from our code, cited or decided. All were checked on 2026-11-08.

### llama.cpp at the engine's pin

- Read with `gh api` from utilityai/llama-cpp-rs at commit `bed81ad4ab1a6c904b11d425608e50f976d8ea62` (the commit `llama-cpp-sys-2` 0.1.154 was published from, its `.cargo_vcs_info.json`): the `llama-cpp-sys-2/llama.cpp` submodule is ggml-org/llama.cpp `5f55650a78f92aff4d48d671423e888fac0469ff`, tag `b10200` (2026-07-30, "[no release]"). `include/llama.h`, `src/llama-quant.cpp` and `convert_hf_to_gguf.py` in the packaged crate are byte-identical to that commit.
- Read from llama.cpp at that commit: `convert_hf_to_gguf.py` (12,410 bytes) imports the `conversion/` package (83 files: `__init__.py` with the text and multimodal model maps, `base.py`, one module per family) and puts the in-tree `gguf-py/` first on `sys.path`; none of these is in the packaged crate. `gguf-py/pyproject.toml` declares `gguf` 0.19.0, but 39 commits changed `gguf-py/gguf` after the 0.19.0 release on PyPI without a version bump, so the converter needs the in-tree `gguf-py` of that commit, not the PyPI package. `requirements/requirements-convert_hf_to_gguf.txt` and `requirements-convert_legacy_llama.txt` pin `torch==2.11.0`, `transformers==4.57.6`, `numpy~=1.26.4`, `sentencepiece>=0.1.98,<0.3.0` and `protobuf>=4.21.0,<5.0.0`; `mistral-common` is optional (`--mistral-format` only). `--outtype` takes `f32`, `f16`, `bf16`, `q8_0`, `tq1_0`, `tq2_0` and `auto`; `--mmproj` writes a vision or audio projector; `--print-supported-models` lists the architectures.
- Read from `include/llama.h` and `src/llama-quant.cpp` at that commit: `uint32_t llama_model_quantize(const char *fname_inp, const char *fname_out, const llama_model_quantize_params *params)` returns 0 on success; `llama_model_quantize_params` holds `nthread`, `ftype`, `output_tensor_type`, `token_embedding_type`, `allow_requantize`, `quantize_output_tensor`, `only_copy`, `pure`, `keep_split`, `dry_run`, `imatrix`, `kv_overrides`, `tt_overrides`, `prune_layers`, with `llama_model_quantize_default_params()`; Q4_K_M is ftype 15, Q8_0 is 7, Q4_0 is 2. An importance matrix is required only for the IQ1, IQ2 and IQ3_XXS types and Q2_K_S (`tensor_requires_imatrix`); Q4_K_M, Q4_0, Q5_K_M, Q6_K and Q8_0 from an F16 or BF16 GGUF need none.
- Read from our build output (`target/.../llama-cpp-sys-2-*/out/bindings.rs`): `llama_model_quantize`, `llama_model_quantize_default_params` and `llama_model_quantize_params` are bound; `llama-cpp-2` 0.1.154 has no safe wrapper for them (the research read every source file at the commit).

### Hugging Face to IR and ONNX

- Read from the OpenVINO 2026.4 documentation and `tools/ovc` source: `openvino.convert_model` on an `nn.Module` traces with `torch.jit.trace` by default and names the inputs after the `forward` signature or the keys of a dict `example_input`; every traced input comes out with dynamic dimensions, so fixed shapes come from `Model.reshape` by name after conversion; `save_model` compresses to fp16 by default (`compress_to_fp16=False` keeps f32). `dynamo=True` (torch.export) exists since 2026.1. OpenVINO's release notes claim transformers 5.0 (2026.2) and 5.5 (2026.3); our sensor export ran `openvino` 2026.4.1 with `transformers` 5.22.1 and `torch` 2.11.0 through the tracing path (specs/0013).
- Read from PyPI and the projects' manifests: `optimum-intel` 2.2.0 requires `transformers>=4.51,<5.6` and `optimum-onnx` 0.1.0 requires `transformers<4.58`; neither installs beside 5.22. Neither adds anything the four tasks need over `convert_model` (the research read optimum-intel's export code: a wrapper over the same decoder).
- Read from PyTorch 2.11's `torch.onnx`: `export` uses the dynamo exporter by default, opset 20, static shapes when `dynamic_shapes` is none, and `external_data=True` by default, forced for initializers over 1536 MB; `external_data=False` writes one file below that. It needs `onnx` and `onnxscript`, which torch does not declare; PyTorch's own CI for 2.11 pins `onnx==1.20.0`, `onnxscript==0.6.2` and `onnx-ir==0.1.16`.
- Read from OpenVINO's PyTorch layer tests and optimum-intel's integration tests: f32 CPU parity against PyTorch is checked at 1e-4 absolute for text and image encoders and 1e-3 for audio; the CPU plugin must be told `INFERENCE_PRECISION_HINT` `f32`, since it chooses bf16 or f16 on hardware that has them.
- Read from `huggingface_hub` 2.4.0: a cache snapshot directory is named by the full commit hash (`snapshots/<commit>`); a `local_dir` download writes `<local_dir>/.cache/huggingface/download/<path>.metadata` per file with the commit hash and the etag, which is the SHA-256 for LFS files such as safetensors.

### Our code

- Read from our code: `tools/anet-sensor-export` is a uv-locked Python project (`requires-python >=3.12,<3.13`, `torch==2.11.0`, `transformers==5.22.1`, `openvino==2026.4.1`) that converts one checkpoint, compares the IR with PyTorch at f32, removes the IR on a failed comparison and writes `provenance.json` (SEN-1 to SEN-3); its pytest perturbs one weight and expects the comparison to fail. It is the pattern both new tools follow.
- Read from our code: `anet-sign bundle <directory> --role <role> --kind base --version <n> --entry <file> --key <key>` signs every file of a directory into its manifest; the store refuses files the manifest does not list. A `provenance.json` beside the model is therefore signed with it, and the engine ignores listed files it does not read.
- Read from our code: `anet-coverage` (specs/0021, 0024, 0026) records whether a GGUF or a decision model runs correctly on the runtime; it does not compare a model with its source. A bundle may carry `mmproj.gguf` (specs/0026) and a decision bundle declares its shapes through its task (specs/0024).

### Decided

- Decided by the author, to be confirmed on review: two Python tools, not one, because the converter at the pin requires `transformers==4.57.6` and `numpy~=1.26` while the decision path runs `transformers==5.22.1`; one lock cannot hold both.
- Decided by the author: llama.cpp's converter files are not committed. `tools/anet-convert-gguf/converter.lock` lists every file the converter needs at commit `5f55650a…` with its SHA-256; a fetch step downloads exactly those files from that commit into an ignored directory and refuses any whose digest differs, and conversion runs offline from there.
- Decided by the author: quantization and the GGUF side of the parity check run in Rust, in a new crate `anet-convert` linked against the same pinned llama.cpp as the engine, so the quantizer that writes the file and the code that reads it on site are the same code.

## Scope

In scope: the two Python tools with their locks, tests and fetch step; the `anet-convert` crate (`quantize`, `tokenize`, `logits`); the parity checks and their bounds; provenance; signing through `anet-sign`; the record set below converted, signed and covered; the threat-model update.

Out of scope: converting on site (never); importance-matrix quantization types; LoRA adapters (the training spec); models the pinned converter does not know (recorded as refused); projector parity (the projector is checked by `anet-coverage`'s media checks, specs/0026); GPU or NPU targets of the decision path (specs/0025 decides the device at load, not at conversion).

## Requirements

Written in EARS form. **The checkpoint** is a Hugging Face model directory with `config.json` and safetensors or `pytorch_model.bin`. **Parity** is the comparison of a converted model's outputs with the checkpoint's own outputs on fixed inputs.

| ID | Requirement |
|---|---|
| CNV-1 | `anet-convert-gguf fetch` SHALL download from ggml-org/llama.cpp at commit `5f55650a78f92aff4d48d671423e888fac0469ff` exactly the files `converter.lock` lists, compare each with its SHA-256, and IF any differs or is missing, THEN remove what it wrote and fail naming the file; conversion SHALL refuse to run unless every locked file is present with its digest. |
| CNV-2 | `anet-convert-gguf convert` SHALL run the fetched `convert_hf_to_gguf.py` on the checkpoint with `--outtype f32`, `f16`, `bf16` or `q8_0`, and with `--mmproj` when asked, writing `model.gguf` (and `mmproj.gguf`) into a new output directory; IF the converter fails or does not know the architecture, THEN the tool SHALL remove the output and fail with the converter's message. |
| CNV-3 | `anet-convert quantize <in> <out> --type <type>` SHALL quantize a GGUF with `llama_model_quantize` of the engine's pinned llama.cpp to Q4_0, Q4_K_M, Q5_K_M, Q6_K or Q8_0, refuse every type that needs an importance matrix, and refuse to overwrite `out`. |
| CNV-4 | WHEN a GGUF is written or quantized, the tool SHALL check its tokenizer: a fixed set of texts (several scripts, digits, whitespace runs, code, punctuation) tokenized without special tokens by the checkpoint's tokenizer and by `anet-convert tokenize` on the GGUF SHALL give identical id sequences, and IF any differs, THEN the tool SHALL fail naming the text index and the first differing position. |
| CNV-5 | WHEN a GGUF is written, the tool SHALL feed the same token ids of a fixed set of prompts to the checkpoint in PyTorch at f32 and to `anet-convert logits` on the GGUF, and SHALL compute at every position the agreement of the most likely token and the KL divergence from the checkpoint's distribution; IF the agreement is below or the mean KL above the bound of the output type (Design), THEN it SHALL remove the GGUF and fail naming the figures. The same check SHALL run on every quantized file, against the checkpoint. |
| CNV-6 | `anet-convert-decide` SHALL load a checkpoint for one task (`text-classification`, `feature-extraction`, `image-classification`, `audio-classification`), convert it with `openvino.convert_model` from the given example inputs, reshape every input by name to the declared static shapes, and write IR with `compress_to_fp16=False` or a single-file ONNX with `torch.onnx.export(..., external_data=False)`; IF the ONNX export writes a second file, THEN it SHALL remove the output and fail. It SHALL write `shapes.json` with the declared shapes for the task that will load the model (specs/0024 FMT-7). |
| CNV-7 | WHEN a decision model is written, the tool SHALL run it on OpenVINO at `INFERENCE_PRECISION_HINT` `f32` on fixed inputs (the tokenizer on fixed sentences, seeded pixel values, seeded waveforms through the checkpoint's feature extractor) and compare every output with PyTorch's within 1e-4 absolute plus 1e-4 relative for text and images and 1e-3 for audio, and for classifiers require the same predicted class on every input; IF any comparison fails, THEN it SHALL remove the output and fail naming the output and the difference. For ONNX the comparison SHALL run through OpenVINO's ONNX reader, the one the engine uses. |
| CNV-8 | Both tools SHALL write `provenance.json` into the output: the checkpoint's source (Hugging Face repository and commit when the directory records one, read from the snapshot path or the per-file download metadata, which must agree), the SHA-256 of every checkpoint file, the converter commit and the SHA-256 of every converter file used, the versions of every Python package that ran and of `anet-convert`, the output type and quantization type, the declared shapes, and every parity figure with its bound. |
| CNV-9 | WHEN asked to sign, the tool SHALL run `anet-sign bundle` on the output directory with the given key, role, version and entry only after every parity check passed, so the bundle lists the model, any projector, `shapes.json` and `provenance.json`; IF parity failed, THEN nothing SHALL be signed. |
| CNV-10 | Both Python tools SHALL run only with the versions their lock files pin (`uv run --locked`), and each SHALL have a pytest that perturbs one weight of a small checkpoint and expects parity to fail and the output to be removed. |
| CNV-11 | The records of the record set (Design) SHALL be committed: for each checkpoint the tool's provenance and the `anet-coverage` record of the signed result. |
| CNV-12 | `security/threat-model.md` SHALL list the conversion tools as part of the vendor's build machine, the converter fetch as a supply-chain input controlled by commit and per-file digest, and the parity record as signed evidence. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| CNV-1 | A fetch into an empty directory, then a test that alters one fetched byte and expects conversion to refuse; a lock entry with a wrong digest makes fetch fail and leave nothing. | |
| CNV-2 | The record set's GGUF conversions; a checkpoint of an architecture the converter does not know fails with the converter's message and no output. | |
| CNV-3 | Unit tests: a Q4_K_M quantization of the f16 test GGUF loads in `anet-explain`; IQ2_XS is refused naming the importance matrix; an existing output is refused. | |
| CNV-4 | The record set; a test that hands the check a tokenizer with one merged pair removed and expects the failure with its position. | |
| CNV-5 | The record set's figures per output type; the perturbed-weight pytest. | |
| CNV-6 | The record set's IR and ONNX outputs loaded by `anet-coverage decide` with the written `shapes.json`. | |
| CNV-7 | The record set's figures; the perturbed-weight pytest. | |
| CNV-8 | Every record's `provenance.json` read back; its checkpoint digests compared with `shasum -a 256`. | |
| CNV-9 | A signed output imports into a throwaway store (`anet-coverage` does this); a run with a perturbed checkpoint signs nothing. | |
| CNV-10 | `uv lock --check` and `uv run --locked pytest` in each tool. | |
| CNV-11 | The files in `results/`. | |
| CNV-12 | The threat model's diff. | |
| All | `cargo fmt --all`; clippy with `-D warnings` natively and for Windows with cargo-xwin on `anet-convert`; `cargo test --workspace` with every test setting, since a crate is added. | |

## Design

**`anet-convert` (Rust).** A binary crate with `release = false` (it runs on the build machine, as `anet-coverage` does), depending on `llama-cpp-2` and `llama-cpp-sys-2` at the engine's pin through the workspace patch, so it links the engine's llama.cpp. `quantize <in> <out> --type <name> [--threads n]` fills `llama_model_quantize_default_params()` with the ftype and threads and calls `llama_model_quantize`, refusing the imatrix types by name. `tokenize <gguf> <texts.json>` loads the model's vocabulary only and writes the id sequences of each text with `AddBos::Never` and special parsing off. `logits <gguf> <tokens.json> <out.f32>` loads the model on the CPU, evaluates each sequence with logits at every position in one context per sequence, and writes the f32 logits in sequence order with a small JSON header (vocabulary size, positions per sequence). The files it reads are the vendor's own outputs on the vendor's machine, so it opens them by path, unlike the engine.

**`tools/anet-convert-gguf` (Python 3.12, uv).** Pins `torch==2.11.0`, `transformers==4.57.6`, `numpy==1.26.4`, `sentencepiece`, `protobuf<5` and the converter's other needs at the versions the pinned commit's requirements allow, with `pytest` for tests. `fetch` downloads the locked files; `convert <checkpoint> <out> --outtype ... [--quantize Q4_K_M ...] [--mmproj] [--sign ...]` runs the converter as a subprocess with `NO_LOCAL_GGUF` unset so the fetched `gguf-py` is used, then the tokenizer check (CNV-4) and the logits check (CNV-5) against the checkpoint loaded with `torch_dtype=float32`, then each quantization and its checks, then provenance and signing. Bounds, chosen so a correct conversion passes with margin and a wrong one cannot (the records tighten them in the status log): f32 agreement ≥ 0.99 and mean KL ≤ 1e-3; f16 and bf16 ≥ 0.98 and ≤ 5e-3; q8_0 ≥ 0.95 and ≤ 2e-2; Q6_K ≥ 0.93 and ≤ 3e-2; Q5_K_M ≥ 0.90 and ≤ 5e-2; Q4_K_M and Q4_0 ≥ 0.80 and ≤ 0.15. The prompts are fixed texts of 32 to 96 tokens in several languages; the figures are per position over all of them.

**`tools/anet-convert-decide` (Python 3.12, uv).** Pins the sensor export's set (`torch==2.11.0`, `transformers==5.22.1`, `openvino==2026.4.1`) plus `onnx==1.20.0`, `onnxscript==0.6.2`, `onnx-ir==0.1.16`, `pillow` for the image processor and `pytest`. `convert <checkpoint> <out> --task <task> --format ir|onnx --shape name=1,128 ... [--sign ...]` loads `AutoModelFor<Task>` with `torch_dtype=float32` in eval mode, wraps it so the forward returns plain tensors named after the task's outputs (`logits` or `last_hidden_state`), converts with a dict `example_input`, reshapes by name, checks every port's name, element type and shape, saves, and compares (CNV-7). For ONNX it exports with the dynamo exporter at static shapes and `external_data=False`, then compares through OpenVINO's ONNX reader.

**Record set.** Converted on this Mac, downloaded with `huggingface_hub` into `models/convert/` (ignored by git), each with its revision:

| Kind | Checkpoint | Licence | Outputs |
|---|---|---|---|
| Language | `HuggingFaceTB/SmolLM2-135M-Instruct` | Apache-2.0 | f16, q8_0, Q4_K_M; signed as `explanation`; `anet-coverage` |
| Language | `Qwen/Qwen3-0.6B` | Apache-2.0 | bf16, Q4_K_M; `anet-coverage` |
| Vision language | `HuggingFaceTB/SmolVLM-256M-Instruct` | Apache-2.0 | f16 with `--mmproj`, Q8_0; `anet-coverage` with its media checks |
| Text classifier | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Apache-2.0 | IR and ONNX at [1, 128]; `anet-coverage decide` |
| Image classifier | `WinKawaks/vit-tiny-patch16-224` | Apache-2.0 | IR at [1, 3, 224, 224]; `anet-coverage decide` |
| Audio classifier | `superb/wav2vec2-base-superb-ks` | Apache-2.0 | IR at [1, 16000]; `anet-coverage decide` |

Alternatives considered: one Python environment with a newer converter (rejected: the converter must be the engine's commit, and its transformers pin is older); calling `llama-quantize` from a llama.cpp build (rejected: a second build of llama.cpp to keep at the same commit, when the engine's own link already has the function); optimum-intel and optimum-onnx (rejected: their transformers pins exclude 5.22, and they add nothing the four tasks need); parity on generated text instead of distributions (rejected: greedy text hides small shifts until they flip a token, and says nothing about how close the rest of the distribution is).

## Risks and open questions

1. **Parity bounds are reasoned, not yet measured.** The status log records the measured figures and tightens the bounds once the record set has run.
2. **Tracing with transformers 5.22** is past the version OpenVINO's notes name; the record set shows whether the four tasks trace, and a task that does not is recorded and tried with `dynamo=True`.
3. **Downloads:** about 3.5 GB of checkpoints against 42 GB free; deleted after the run except what the tests need.
4. **The converter fetch needs the network** on the build machine, once per converter commit; the lock makes the result the same everywhere.

## Status log

- 2026-11-08: Draft written from llama.cpp at the engine's pin read through the GitHub API (the converter, gguf-py, requirements, `llama.h` and `llama-quant.cpp`), the OpenVINO 2026.4, PyTorch 2.11 and `huggingface_hub` 2.4 sources and documentation, PyPI manifests of optimum-intel and optimum-onnx, our build output's bindings and our tools. Decided by the author, to be confirmed on review: two Python tools for the two dependency sets; the converter fetched by commit and digest, not committed; quantization and GGUF parity in Rust on the engine's llama.cpp.
- 2026-11-08: Approved by Ibrahim Rayamah as the header states, by the instruction to finish implementing the specs left. The decisions marked to be confirmed on review stand as drafted. Implementation may start.

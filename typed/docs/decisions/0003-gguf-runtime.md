# 0003: How anet-typed runs GGUF models on the GGUF runtime

- Status: accepted
- Applies to: `winnow-v1` and `llm-logits-v1` (`docs/families/winnow.md`, `docs/families/llm-logits.md`)

## Context

The open decision models closest to Jev are LLM fine-tunes whose authors publish only GGUF files
(Winnow-12B, Winnow-E4B). anet-typed needs to run them the way it runs its ONNX families: the author's
file, unmodified and pinned by sha256; a runner subprocess per model; the same numbers on every
request; CPU and GPU on Linux, macOS and Windows; and install packages that keep unchanged files on
upgrade (`FILES.sha256`, `docs/distribution.md`).

What a decision needs from the GGUF runtime is small: tokenize with the GGUF's vocabulary, evaluate a
state prefix once, evaluate each question's suffix after it, and read the logits of a handful of
label tokens at the last position, with a fixed evaluation plan (the runtime's numbers depend on how
a prompt is split into batches; `docs/families/llm-logits.md`, "Determinism").

## Options

| | A: `llama-server` subprocess | B: the runtime's libraries inside anet-typed's runner | C: our own patched build of the runtime |
|---|---|---|---|
| Label logits | No raw logits: top-n or a `logit_bias` + sampler trick, fp32 resolution about 1e-5 | Exact, `llama_get_logits_ith` | Exact |
| Fixed plan | Needs a request protocol (prefix, barrier, question) and `timings.cache_n` checks | By construction: `llama_memory_seq_rm` back to the prefix, one batch per suffix | Same as B |
| Contract | CLI flags, REST JSON, log lines; no stated compatibility rule | `llama.h`, under semver since v0.2.0 (2026-08-21), with an API/ABI check per release | Our own |
| Crash isolation | Process | Process (anet-typed runners are already subprocesses) | Process |
| Host libraries (Linux) | OpenSSL 3 for `llama-server`, plus libgomp | libgomp only | Our choice |
| Builds in anet-typed CI | None (prebuilt) | None (prebuilt libraries) | Every backend, CUDA included |

A server subprocess gives no raw logits, and a patched build means compiling every backend, CUDA
included, in anet-typed's own CI. anet-typed calls about 30 of the runtime's functions, so it owns a
thin FFI over them (`crates/anet-typed-runner/src/llama/ffi.rs`) rather than a general binding that
compiles the runtime in the consumer's build.

## Decision

**B, distributed from the runtime's own release binaries.**

1. **Pin.** The GGUF runtime **v0.5.0**, whose binaries are release build **b11146** (commit `7fe450e`).
   The release archives are downloaded and each is verified against its published sha256, pinned in
   anet-typed: published releases can change, so the pin lives here. Only the runtime's core
   libraries and its backends are staged: no `llama-server`, no tools, no symbolic links.
2. **Linux x86-64.** Everything comes from the `ubuntu-cuda-13.4-x64` archive, so the CPU and CUDA
   backends are one build (glibc 2.38, anet-typed's existing floor).
   - `lib/anet-typed/llama/`: the core libraries and the 14 CPU variants, of which the runtime loads
     the best one for the CPU (`GGML_BACKEND_DL`, `GGML_CPU_ALL_VARIANTS`).
   - `lib/anet-typed/cuda_v13/libggml-cuda.so` in the CUDA pack, next to the `libcudart`, `libcublas`
     and `libcublasLt` that pack already ships for ONNX Runtime. The release's separate 440 MB cudart
     archive is not needed, and a runtime bump changes one 159 MB file of the pack.
3. **macOS arm64.** The `macos-arm64` dylibs: Metal is built into the core library with its shaders
   embedded, minimum macOS 13.3. The desktop app signs them with anet-typed's Developer ID for
   notarization.
4. **Linux arm64 and Windows x64.** The CPU archives (`ubuntu-arm64`, `win-cpu-x64` with LLVM's
   `libomp.dll`). CUDA on native Windows (`ggml-cuda.dll`) is left for the Windows CUDA pack.
5. **In the runner.** `anet-typed runner --gguf` loads the libraries with `libloading`, checks
   `llama_version()` and the default parameter structs against the layout `ffi.rs` was written for,
   and refuses any other build. It evaluates each question as `ids[..P]` (the state prefix, one cold
   pass, kept while the next question shares it) then `ids[P..]` as one batch, and reads the label
   logits with `llama_get_logits_ith`. Devices come from the runtime's backend registry
   (`anet-typed llama-devices` prints them); `auto` falls back to the CPU when the GPU cannot hold
   the model.
6. **Parity reference.** The goldens come from the family's Python reference prompt, evaluated on
   the **same pinned build's** `llama-server` with the same plan
   (`convert/anet_typed_convert/families/llm_common/plan.py`), one goldens file per device. For winnow,
   the author's own server is a second, independent check of the prompt token ids and decisions.
7. **The gate is per device.** A device passes when the runtime on it matches the stock `llama-server`
   on the same device: identical prompt ids, the same decision on every question, option logits within
   1e-3. Backends round differently (CPU kernels, CUDA, Metal and Vulkan each order their sums their
   own way), so one device is never gated against another's goldens. The differences between devices
   are measured and published instead: against the RTX 4090's CUDA goldens, winnow:e4b on the x86-64 CPU differs by up to
   0.28 in option log-probability (501 of 505 decisions the same) and on Vulkan by 0.32 (501 of 505);
   cygnet:12b by 2.76 on the CPU (496 of 502) and 1.40 on Vulkan (497 of 502). Vulkan is no further
   from CUDA than the CPU backend anet-typed already ships, and on its own goldens it passes like the
   others (winnow:e4b 505 of 505, logits within 1.1e-5).

## Consequences

- anet-typed compiles no C++ and no CUDA. The binaries are the runtime's release binaries, byte for
  byte, with build attestations that `gh attestation verify` checks.
- **Every bump** of the GGUF runtime: change the pinned archives and their sha256, re-check `ffi.rs`
  against the new `llama.h` (the load-time check refuses a mismatched build), regenerate the
  runtime's licence notices in the package, and regenerate every GGUF model's goldens and rerun
  parity on every device. Numbers move between builds.
- The Linux libraries need GCC's OpenMP runtime (`libgomp.so.1`) from the host; `install.sh`
  warns when it is missing and the Docker image installs it. The Windows libraries need the Visual
  C++ runtime (`MSVCP140.dll`, part of the Visual C++ Redistributable), which the release archives
  do not bundle.
- One question at a time, sequentially. Forking the prefix into several sequences and decoding all
  suffixes in one batch (`llama_memory_seq_cp`) would be faster, but it is a different split, so it
  needs its own reference and goldens first.
- If the prebuilt ABI ever becomes a problem, the fallback stays within B: build the same tag in CI
  with the release's own build flags.

## Evidence

- Measured here: archive contents, `NEEDED` libraries and glibc floors
  (`objdump -p`, `objdump -T`), the Metal build's `minos 13.3` (`otool -l`), every pinned sha256
  against the published asset digest, and `gh attestation verify` of the pinned
  `llama-b11146-bin-macos-arm64.tar.gz` (source commit `7fe450e`).

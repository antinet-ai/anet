# 0111 Decision models on NVIDIA GPUs: the signed CUDA runtime for typed decisions

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2 for the NVIDIA workstation GPU and NVIDIA data-center GPU rows (wave 1), the families Tr through Enc as ONNX graphs; TODO.md "Hardware coverage (specs/0080)", item "NVIDIA GPUs and data-center GPUs" (owed: "ONNX Runtime with the TensorRT and CUDA providers for the other families") |
| Affects | `engine/crates/anet-trust` (the CUDA files of a typed-decision runtime bundle), `engine/crates/anet-sign` (`typed-runtime --cuda-libraries`), `typed/crates/anet-typed-protocol` (the device of a load), `typed/crates/anet-typed-runner` (the CUDA load from the handed files), `engine/crates/anet-serve` (the device chosen from the site's setting), new `engine/scripts/arrange-onnx-gpu-runtime`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-25 ("continue, finish everything left for wave one") |

## Problem and outcome

A site with an NVIDIA GPU runs its language models there (specs/0085), but its decision models (encoders, CNNs, recurrent nets and the typed-decision graphs of specs/0047) still run on the CPU: the signed ONNX Runtime bundle the service hands its typed runner is the CPU build. The typed runner itself already runs ONNX graphs on CUDA in the development daemon, but never from a signed bundle on a site.

Outcome:
- `anet-sign typed-runtime` packages ONNX Runtime's GPU build with its CUDA provider and the NVIDIA libraries it needs into one signed runtime bundle.
- With the site's device set to `gpu` and that bundle imported, the service's typed runner loads its model on CUDA device 0; with the CPU bundle it refuses the GPU naming the reason, rather than running on the CPU unasked.
- The runner loads every library from the sealed copies of the verified bundle.

## Intent

Run typed decision models on NVIDIA GPUs from a signed CUDA runtime bundle, chosen by the site's device setting.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-25:** every wave-1 item is finished; checks that need hardware not at hand go to TODO.md.
- **Read from source, 2026-11-25:**
  - `anet-typed-runner` registers ONNX Runtime's CUDA provider (TF32 off) when its `cuda` feature is on and the device is `Cuda(n)` (`onnx.rs`); with `runtime-from-bundle` it loads ONNX Runtime with `ort::init_from` from the handed library (specs/0048 TRF-3), which the runner places, with every handed file, in one directory.
  - `TypedRuntimeEntry` (`anet-trust/src/typed.rs`) names one library, and the bundle must hold exactly the entry and that library.
  - The runner protocol's `Load` (`anet-typed-protocol`, version 2) carries no device: the runner always loads on the CPU.
- **Measured, 2026-11-25:** Microsoft's GitHub release downloads of ONNX Runtime return 404 (as its source does, TODO.md); NuGet still publishes. `Microsoft.ML.OnnxRuntime.Gpu.Linux` 1.28.0 (`.nupkg` SHA-256 6d82b065…, 241 MB) holds `runtimes/linux-x64/native/` with `libonnxruntime.so` (RUNPATH `$ORIGIN`), `libonnxruntime_providers_shared.so` and `libonnxruntime_providers_cuda.so`, whose NEEDED entries are `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`, `libcurand.so.10` and the driver's `libcuda.so.1`, with no RUNPATH.
- **Cited (ONNX Runtime's CUDA provider requirements):** the CUDA 13 build needs cuDNN 9 at run time, which the provider opens itself.
- **Read from source (glibc):** a library already loaded satisfies a later NEEDED entry with the same SONAME, so loading the NVIDIA libraries by full path first lets the provider, which has no RUNPATH, find them without `LD_LIBRARY_PATH`.

## Scope

In scope:
- The CUDA files in the runtime entry and their check.
- Packaging the GPU build with its NVIDIA libraries, from a NuGet package arranged and checked by digest on the build machine.
- The device in the runner protocol, the runner's CUDA load from handed files, and the service's choice.

Out of scope:
- TensorRT's provider (needs TensorRT's libraries; a later spec measured against the CUDA provider).
- Jetson and arm64 data-center GPUs: Microsoft publishes no arm64 GPU build; owed to a build of ONNX Runtime once its source is reachable again.
- Runs on an NVIDIA GPU (none here).

## Requirements

| ID | Requirement |
|---|---|
| GDR-1 | `TypedRuntimeEntry` SHALL take an optional `cuda` object naming the provider libraries and the NVIDIA libraries the bundle carries, each a plain file name, none repeated. WHEN it is present, the bundle SHALL list exactly the entry, the library and those files; without it, the check of specs/0048 TRF-1 SHALL be unchanged. |
| GDR-2 | `anet-sign typed-runtime --cuda-libraries <dir>` SHALL package, from an archive whose `lib/` holds ONNX Runtime's GPU build, the library, `libonnxruntime_providers_shared.so` and `libonnxruntime_providers_cuda.so`, and from `<dir>` `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`, `libcurand.so.10`, `libcudnn.so.9` and every `libcudnn_*.so.9`; it SHALL refuse a missing one by name and any that is a link rather than a file, and SHALL run only for `linux-x86_64`. |
| GDR-3 | `engine/scripts/arrange-onnx-gpu-runtime <nupkg> <sha256> <out>` SHALL refuse a package whose SHA-256 differs and lay the package's Linux x86-64 libraries out as `lib/` with `VERSION_NUMBER`, for GDR-2. |
| GDR-4 | The runner protocol SHALL be version 3, and `Load` SHALL carry `device`: `cpu` or `cuda` with a device index. |
| GDR-5 | WHEN told to load on `cuda`, the runner SHALL first load the handed NVIDIA libraries by their full paths in the handed directory, in dependency order, then ONNX Runtime from the handed library, then the model with the CUDA provider on that device. IF the runner was built without CUDA, or a library cannot be loaded, THEN it SHALL fail the load naming it. |
| GDR-6 | WHEN the site's device is `gpu`, the service SHALL hand the runner every file of the runtime bundle and ask for `cuda` device 0 if the bundle carries CUDA files, and SHALL refuse the load naming the CPU-only runtime bundle otherwise. WHEN the site's device is `cpu`, it SHALL ask for `cpu`. |
| GDR-7 | `security/threat-model.md` SHALL list the NVIDIA libraries as signed bundle contents loaded only from sealed copies. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| GDR-1 | `anet-trust` unit tests: a CUDA entry and its files; a missing, extra, repeated or pathed file refused; the CPU entry unchanged. | Run 2026-11-25: `cargo test -p anet-trust --lib typed::` passes 7 of 7; `a_cuda_runtime_lists_exactly_its_files` checks the six runtime files, a bundle missing two refused, and a repeated, a pathed, an empty and a library-repeating CUDA list each refused; the six tests of specs/0048 pass unchanged. |
| GDR-2 | `anet-sign` tests; packaging the real GPU build. | Run 2026-11-25: `cargo test -p anet-sign` passes 14 tests, among them the load order (cudart, cublasLt, cublas, curand, cuDNN graph, the other cuDNN libraries sorted, cuDNN last), a missing library and a link refused ("never a link"), and the option taken once. `anet-sign typed-runtime` on the arranged NuGet build with placeholder NVIDIA files wrote and signed a bundle of 11 files whose entry names the providers and the eight libraries in that order (digest 4a54dfa7…); `--platform linux-aarch64` was refused. |
| GDR-3 | The script on the NuGet package; a wrong digest refused. | Run 2026-11-25: on `Microsoft.ML.OnnxRuntime.Gpu.Linux` 1.28.0 (6d82b065…) the script wrote `VERSION_NUMBER` 1.28.0 and `lib/` with `libonnxruntime.so.1.28.0` (27,648,080 bytes), `libonnxruntime_providers_cuda.so` and `libonnxruntime_providers_shared.so`; with an all-zero digest it stopped naming both digests. |
| GDR-4 | Protocol round-trip tests. | Run 2026-11-25: `cargo test -p anet-typed-protocol` passes; CPU and CUDA loads round-trip, and a load with an unknown device field is refused. |
| GDR-5 | The runner built with `runtime-from-bundle` and with `runtime-from-bundle,cuda`. | Run 2026-11-25: both `cargo check -p anet-typed-runner` builds pass and `cargo clippy ... --features runtime-from-bundle,cuda -- -D warnings` reports nothing. The load order is the entry's (GDR-2); a CPU load naming CUDA libraries and a CUDA load naming none are refused in `device_for`. The CUDA load itself is owed (no GPU). |
| GDR-6 | `anet-serve` unit tests of the device choice and refusal. | Run 2026-11-25: `the_device_follows_the_site_and_the_runtime` passes: GPU site with a CUDA runtime gets CUDA device 0, with a CPU-only runtime it is refused ("carries no CUDA provider"), a CPU site gets the CPU either way. The service hands every runtime file and the libraries' order to the runner. |
| GDR-7 | Review. | 2026-11-25: `security/threat-model.md`, typed decisions, the CUDA runtime row. |
| Owed | A typed decision model answering on an NVIDIA GPU from the signed CUDA runtime, its answers against the CPU's, and its memory. | TODO.md "Not yet verified" |

## Design

**One bundle, all its libraries.** The CUDA provider needs NVIDIA's libraries; taking them from the site would put unsigned code in the process. Carrying them in the signed runtime bundle keeps every library the runner loads under the release's signature and in the SBOM, at the cost of a large bundle (the cuDNN libraries are the bulk).

**Preloading instead of a library path.** The service clears the runner's environment, and the provider has no RUNPATH. Loading each NVIDIA library from the handed directory first satisfies the provider's NEEDED entries by SONAME, so no search path is ever consulted.

**Refuse, never fall back.** A site that set its device to `gpu` with a CPU runtime learns so at the load.

**Alternatives considered:**
- *pyke's statically linked CUDA build.* Rejected: its kernels stop at sm_90 (typed decision 0004) and it would make the runner a CUDA build always.
- *NVIDIA libraries from the site's CUDA install.* Rejected: unsigned code in the runner.

**Reversible:** the `cuda` field is optional; CPU bundles are unchanged.

## Risks and open questions

- **Bundle size:** about 2 GB with cuDNN.
- **No GPU here:** the CUDA run is owed.

## Status log

- 2026-11-25: Drafted and approved by Ibrahim Rayamah's instruction of that day.
- 2026-11-25: Implemented. The runner protocol is version 3; the runner and the service move together, as every release ships both. Owed (TODO.md): the real NVIDIA libraries packaged (from NVIDIA's CUDA 13 and cuDNN 9 redistributables), a typed model answering on an NVIDIA GPU from the bundle, its answers against the CPU's and its memory; arm64 GPU builds.

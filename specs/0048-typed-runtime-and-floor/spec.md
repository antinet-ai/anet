# 0048 Typed decisions: the signed runtime and the floor

| Field | Value |
|---|---|
| Status | Approved |
| Implements | MVP item 4 in TODO.md: ONNX Runtime for typed-decision models from a signed runtime bundle instead of a build-time download, so the runner can ship; the runner held to its memory reservation on every platform; the models measured on CPU and the floor's default chosen. AGENTS.md section 1 (controlled builds), section 2 (verify every model and update before loading, refuse anything unsigned; cap memory so the vendor's software is never slowed) |
| Affects | `anet-trust` (`typed.rs`: the typed runtime bundle and its descriptor); `anet-sign` (`typed-runtime`: packages and signs an official ONNX Runtime archive); `anet-serve` (`typed/`: the runtime handed to every runner, its digest recorded, the memory check); `typed/crates/anet-typed-protocol` (version 2: the runtime file, the peak memory); `typed/crates/anet-typed-runner` (`runtime-from-bundle` build: ONNX Runtime loaded from the handed file; the peak memory reported); `typed/crates/anet-typed` (the build features); `specs/0048-typed-runtime-and-floor/results/`; `security/threat-model.md`; `TODO.md`; `typed/README.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16, by delegation ("start MVP item 4 and finish it") |

## Problem and outcome

Specs/0047 serves typed decisions, but its runner is built with ONNX Runtime downloaded by the build from a third party's content network and linked in, so what runs on a site is not a signed, versioned component the site can verify or roll back, and the release must leave typed decisions out (TYP-9). The service reserves memory for each runner from a formula nobody has measured, and only Linux with a delegated cgroup and Windows cap the process, so on other platforms a model could exceed its reservation unseen. And no one has said which typed model a site on the 8 GB floor should run.

The outcome: ONNX Runtime arrives as a bundle signed on the vendor's build machine from Microsoft's own release archive, checked by digest; the service hands it to each runner with the model; the runner built for the service contains no ONNX Runtime of its own and loads only the handed file; every decision records the runtime bundle that computed it. The runner reports its peak memory and the service stops a runner that goes over its reservation. The Laya-family models are measured on this machine's CPU and the floor's default is named with its measured memory and speed. Measured by: the real-model test of specs/0047 passing on the runtime bundle with the new build, the symbol check of the binary, and the committed measurements.

## Intent

Make the runner's code path signed end to end and its memory bounded everywhere, and pick the model the floor runs.

## Context

Each fact says where it comes from. All were checked on 2026-11-16.

- Read from source: the runner depends on `ort` 2.0.0-rc.13 with `download-binaries`, which fetches an ONNX Runtime 1.28.0 build from `cdn.pyke.io` at build time and links it statically. With the `load-dynamic` feature, `ort` links nothing, downloads nothing (`ort-sys/disable-linking`), and `ort::init_from(path)` loads the library from a path and refuses one older than the API the crate was built for (`api-24`, ONNX Runtime 1.24).
- Cited (Microsoft's release page, v1.28.0, 2026-07-25): CPU archives with published SHA-256 digests: `onnxruntime-linux-x64-1.28.0.tgz` (a3e1b79d…), `onnxruntime-linux-aarch64-1.28.0.tgz` (e15ff8b5…), `onnxruntime-osx-arm64-1.28.0.tgz` (1268b359…), `onnxruntime-win-x64-1.28.0.zip` (abef733d…). Each holds `VERSION_NUMBER` and the library under `lib/`.
- Read from our code: the OpenVINO runtime arrives the same way, packaged by `anet-sign runtime` from an unpacked official archive into a signed `inference-runtime` bundle (specs/0007); the store seals every bundle file except those of `inference-runtime` (sealed copies on Linux), so a new runtime role is sealed like a model.
- Read from our code: specs/0047 hands the runner each model file in its own packet, links them into a private directory on Linux, and reserves 1.5 times the graph and weight bytes plus 256 MiB, or the site's `typed_model_allowance_bytes` when larger; `cap::apply` caps the runner only under a delegated cgroup (Linux) or a job object (Windows).
- Read from source: every typed family that runs on llama.cpp is 2B to 27B parameters (Snap 2B, d1 3B, Winnow E4B, JevK5 4B, Jebadiah 9B to 27B, Cygnet 12B), above the floor's 2 GB engine budget even at Q8_0, and the service serves only `onnx` typed bundles (TSV-1). The Laya-family ONNX models are Largha (mmBERT-small, 144M), Laya multilingual (mmBERT-base, 322M) and Laya English (ModernBERT-large, 421M).
- Decided: llama.cpp typed families are not part of this spec; a site above the floor that needs one gets a spec that brings llama.cpp's libraries as a signed bundle the same way, recorded in TODO.md.

## Scope

In: the typed runtime bundle and its packaging; the runner's build without ONNX Runtime and its loading from the handed file; the service's handover and records; the peak memory report and the check; the measurements of Largha and Laya multilingual on CPU; the floor's default; the threat model.

Out, each in TODO.md: llama.cpp and MLX typed families; GPU execution providers; measurements on an x86-64 floor machine (owed under "Not yet verified"; this machine is Apple silicon); Laya English, which at 421M parameters in fp32 is above the floor by its file size alone.

## Requirements

| ID | Requirement |
|---|---|
| TRF-1 | A typed runtime bundle SHALL have role `typed-decision-runtime`, kind base, entry `typed-runtime.json` and exactly one other file, the library the entry names. The entry SHALL hold, with unknown fields refused: `format_version` 1; `platform` (`linux-x86_64`, `linux-aarch64`, `macos-aarch64` or `windows-x86_64`); `version` (`1.<minor>.<patch>`); `library`. `anet-trust` SHALL check it on every verification the service makes. |
| TRF-2 | `anet-sign typed-runtime <unpacked archive> --platform <p> --out <dir> --key <key> --version <n>` SHALL read the archive's `VERSION_NUMBER`, copy the one library the platform loads (`lib/libonnxruntime.so.<v>`, `lib/libonnxruntime.<v>.dylib` or `lib/onnxruntime.dll`) as a regular file, refuse a link, a missing library or a malformed version, write the entry and sign the bundle; IF signing fails, THEN it SHALL remove the directory it made. |
| TRF-3 | The runner's `runtime-from-bundle` build SHALL contain no ONNX Runtime and make no download at build time; in channel mode it SHALL load ONNX Runtime only through `ort::init_from` on the file the service names, before the model; IF it was built with ONNX Runtime linked in, THEN it SHALL refuse a load that names a runtime. The `downloaded-runtime` build (the default) SHALL stay for the development daemon. |
| TRF-4 | WHEN a typed model is loaded or its runner restarted, the service SHALL verify the highest-version `typed-decision-runtime` bundle whose platform is this machine's, check it (TRF-1), hand its library to the runner like the model's files and name it in the load; IF there is none, THEN the load SHALL be refused 503 `typed_runtime_missing`. |
| TRF-5 | The runtime digest of every typed decision record SHALL be the runtime bundle's digest; the `model_loaded` event SHALL also carry the runtime bundle and the runner executable's digest. |
| TRF-6 | The runner SHALL report its peak resident memory with every load and decision reply (protocol version 2); IF a reported peak exceeds the model's reservation, THEN the service SHALL stop the runner, record a `typed_runner_over_budget` security event with the peak and the reservation, and answer 503 `typed_runner_over_budget`, and the next request SHALL start the runner again. |
| TRF-7 | Largha (v1) and Laya multilingual (fp32) SHALL be measured through the service on this machine's CPU with three threads: the runner's peak memory after load and after a five-question decision on a short and a long state, and the median of ten five-question decisions; the results SHALL be committed under `results/` with the bundle digests, the runtime version and the machine. IF a measured peak exceeds the reservation formula of TSV-5, THEN the formula SHALL be raised to cover it with a margin. |
| TRF-8 | The floor's default typed model SHALL be named in `typed/README.md` and TODO.md from TRF-7's figures: the model whose peak, plus the explanation model's reservation, fits the floor's engine budget of about 2 GB. |
| TRF-9 | `security/threat-model.md` SHALL list the typed runtime bundle as a way in and the signed runtime as the control on the runner's code. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| TRF-1 | `anet-trust` unit tests: a valid entry; each missing, unknown and malformed field; a second file; a wrong role. | Not yet run. |
| TRF-2 | `anet-sign` tests on a synthetic archive per platform layout, and a link and a missing library refused; the real macOS and Linux x64 archives packaged. | Not yet run. |
| TRF-3 | The `runtime-from-bundle` build made with the network blocked; `nm` shows `OrtGetApiBase` not defined in the binary; the runner's unit test of the refusal in a linked build. | Not yet run. |
| TRF-4, TRF-5 | The specs/0047 real-model test on the new build with a signed runtime bundle: loads, decides, records the runtime bundle's digest; a site without a runtime bundle is refused 503. | Not yet run. |
| TRF-6 | Unit test of the service's check: a peak over the reservation stops the runner, records the event and answers 503, a peak at or under it passes; the real-model test reads every reported peak under its reservation. | Not yet run. |
| TRF-7 | The committed results. | Not yet run. |
| TRF-8 | The README and TODO diffs. | Not yet run. |
| TRF-9 | The threat model's diff. | Not yet run. |

## Design

**A runtime bundle like OpenVINO's.** The library comes from Microsoft's archive at a pinned version with a published digest, is packaged by the vendor tool and signed on the build machine, and is verified and sealed by the store like a model. The runner gets it the way it gets the model's files, so on Linux it loads the sealed copy through its private link directory, and the version of the code that computed a decision is in the record.

**Two builds of the runner.** `downloaded-runtime` keeps the imported development daemon working; `runtime-from-bundle` is the one the service runs and the release ships. The features are exclusive in effect: the runtime-from-bundle runner never touches ONNX Runtime before `init_from`.

**The memory check.** A cap the operating system enforces exists only on Linux with a delegated cgroup and on Windows. The runner's own peak, read from the kernel after each reply (`getrusage` on Unix, the peak working set on Windows), lets the service hold every platform to the reservation, after the fact but before the next request.

**Alternatives considered.** *Keep the static build and sign the runner executable.* Rejected: the runtime could not be updated or rolled back apart from the runner, and the record would not name it. *Build ONNX Runtime from source on the build machine.* Not now: Microsoft's release archive at a pinned digest is the same code the static build used, and a source build is a larger change that the release machine spec can take on. *llama.cpp families in this spec.* Rejected for the reason in Context.

**Trade-offs.** The memory check acts after a reply, so one request may run over; the operating-system caps remain the first line where they exist.

## Risks and open questions

1. The measurements are on Apple silicon; the floor is x86-64 with AVX2, where ONNX Runtime's kernels and the speed differ. The x86-64 run is owed in TODO.md.

## Status log

- 2026-11-16: Drafted and approved by Ibrahim Rayamah by delegation ("start MVP item 4 and finish it"). llama.cpp typed families are left out as Context says, and recorded in TODO.md.

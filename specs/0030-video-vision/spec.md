# 0030 Video and vision tier: import

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The decision of 2026-11-12 to give Antinet a video and vision tier, `anet-vision`, by taking in a complete C++ edge video analytics codebase that Antinet holds the right to use, change and publish as its own (the agreement is kept in company records), with Sophgo hardware as a target; the first of the vision specs, which brings the whole codebase in under Antinet's names and builds every target it builds today. AGENTS.md section 1 (controlled builds, evidence), section 2 (SBOM; nothing unhardened reaches a site) |
| Affects | New top-level `vision/` (the C++ engine, its browser console, its tests, tools, scripts, configuration, documents and build images); new `vision/third-party.lock` and fetch script; `.gitignore`; new `.github/workflows/` for the vision build and tests; `security/threat-model.md`; `TODO.md`; `README.md` |
| Approved by | Ibrahim Rayamah, 2026-11-13, as drafted, with the answers to the open questions recorded in the status log |

## Problem and outcome

Factories have cameras on lines, gates, docks and work areas, and the questions they want answered from them are routine: is a part defective, is a worker wearing the required protection, how many items passed, is a person or vehicle where it should not be. Today a site gets those answers from a cloud video service, which sends its video off the premises, or from a closed box it cannot inspect, update on its own terms or connect to its other models. A vendor that wants vision in its product has to build the whole path itself: camera connections, decoding, accelerator runtimes, models, tracking, zones, a console and event delivery.

A mature codebase that already does all of this, on Sophgo and Rockchip accelerators and on x86, is available to Antinet. The outcome of this spec: that codebase lives in the Antinet repository as `anet-vision`, carries only Antinet's names, builds every target it built before from Antinet's own build images and pinned dependencies, and passes its own test suite exactly as it did before the import. Nothing is removed. Measured by: for each target, the package's file list and the test results before and after the import, compared in the same build image.

This spec does not make `anet-vision` fit for a site. The imported code has a default administrator password, MD5 password hashes, listeners on every interface, no model signatures and unsigned upgrades (Context). Those are fixed by the specs that follow (Scope), and until they are Implemented, `anet-vision` is a development build that refuses to start without an explicit development switch (VIS-10).

## Intent

Take the whole codebase in, rename it to Antinet's, build it reproducibly from our own images and pinned sources, and prove that nothing was lost, so that every later change is a small, reviewable diff on code we own.

## Context

Each fact says whether it was read from source, read from our code, cited or decided. All were checked on 2026-11-12 against the revision recorded with the agreement.

### The imported codebase

- Read from source: one executable holds the backend. About 176,600 lines of C++17 under `src/` in thirteen layers: `util`, `db`, `platform`, `mem`, `nn`, `media`, `infer`, `network`, `linkage`, `service`, `flow`, `api`, `app`. Services are assembled through a service registry at start-up.
- Read from source: a Vue 3 console (Vite 6, Element Plus 2.13, vue-router 4, axios) of about 47,000 lines of `.vue` and 10,600 of JavaScript and TypeScript, with its own `package-lock.json`.
- Read from source: a Catch2 and trompeloeil test suite of 235 files and about 1,600 test cases built as one test executable, plus Python and shell suites under `test/` and 76 tools and scripts.
- Read from source: documents in English and Chinese (`docs/`, about 27 MB with images), and a standalone Windows Qt device search tool that is the codebase's own code although it sits under its third-party directory.
- Read from source: CI workflows for build and test, build contracts, Rockchip cross builds, a nightly Sophon build and on-device test on a self-hosted runner, pull request checks, a mirror to a second code host and a notice to the codebase's website.
- Read from source: camera intake covers RTSP, ONVIF discovery with authenticated access, GB28181 device management and signalling, USB cameras and files, through FFmpeg 4.4.6 with CPU, Rockchip and Sophon decode and encode.
- Read from source: the task graph covers detection (YOLOv5 to YOLO26, oriented boxes), classification, tracking, OCR, face, landmarks, SAM2 segmentation, open-vocabulary detection, vision-language models (Qwen3-VL, Qwen3.5 and Laya-V on the Sophon TPU, RKLLM on RK3576), zones, counters, overlays and events.
- Read from source: the inference backend and the media backend are each chosen at build time: Sophon (BM1688, CV186X), RKNN (RK3576, RV1126B) or the CPU through ONNX Runtime 1.26.0 on x86-64. Sophon builds use the SoC mode only, with device 0.
- Read from source: Sophon and Rockchip packages are cross-compiled for aarch64 with `aarch64-linux-gnu` GCC; the build images are pulled from the codebase's own container registry and their Dockerfiles are not in the repository. The x86 build has a Dockerfile that takes its build image as an argument.
- Read from source: about 22 third-party projects are copied under `3rd/` and `prebuild/` (414 MB and 35 MB): OpenSSL 3.5.3, curl 8.17.0, Crypto++ 8.9.0 with its CMake files, Eigen 3.2.92, fmt 7.1.2, glog, libevent 2.1.12, libuuid 1.0.3, mp4v2 2.0.0, ONNX Runtime 1.26.0 (prebuilt), Paho MQTT C 1.3.15, libpcap headers, SQLiteCpp 3.3.3 with SQLite, SRS 6.0 (patched at build time by CMake scripts), tokenizers-cpp, uSockets, uWebSockets, zlib 1.3.1, nlohmann/json 3.12.0, stb, libsophon 0.4.11 (binary libraries, kernel module and firmware), FFmpeg 4.4.6 shared libraries for aarch64 and x86-64, and the Rockchip RKNN 2.3.2, RKLLM 1.3.0, MPP and RGA runtimes. glog, tokenizers-cpp, uSockets, uWebSockets and the pcap headers carry no version.
- Read from source: a closed model-protection SDK (a runtime library for Sophon, one for RKNN and a provisioning tool) is shipped as prebuilt binaries; its source is in a private repository of the codebase's owners. Models in its format load only through it; the plain container format and raw accelerator models load without it.
- Read from source: preset models (`.nn`, `.onnx`, `.rknn`, 2 to 13 MB each, YOLOv8 detectors and a helmet detector) and a 8.4 MB Source Han Sans font sit under `data/`; the Rockchip example manifest marks two models AGPL-3.0.
- Read from source, the gaps the later specs fix: a default `admin` account stored as unsalted upper-case MD5 and sent by the browser as MD5; no roles; requests over MQTT treated as authenticated; HTTP on TCP 8000 and WebSocket on TCP 9000 bound to every interface beside an nginx front end running as root; snapshots served without login; no TLS; NTP to a public server switched on by default; upgrades checked by an MD5 in the file name; the engine running as root with no CPU or memory cap, able to rewrite the network configuration, reboot the host and drive GPIO outputs; plain log files; events that record confidence but not the model version or the operator's action; a review path that lets a vision-language model drop a detection.
- Read from source: the product's names appear in 3,432 files under `src/` and `test/` alone, in namespaces, macros, CMake options, paths (`/appfs/...`, `/data/...`), API routes, configuration keys, MQTT credential derivation, systemd units, console text and documents.

### The hardware

- Cited (Sophgo product pages and SDK documents, 2026-11-12): BM1688 (8 Cortex-A53 cores at 1.6 GHz, 16 TOPS INT8, 16 1080p decode channels) and CV186AH (6 A53 cores, 7.2 TOPS) run only as standalone systems; BM1684X (8 A53 cores at 2.3 GHz, 32 TOPS INT8) also runs as a PCIe accelerator inside an x86 host, with the same libraries and the same compiled model in both modes. The system images are Ubuntu 20.04 with Linux 5.4 (BM1684X) or 5.10 (BM1688).
- Cited: Sophgo has been on the US Entity List since 2025-01-16; this restricts exports to Sophgo, not purchases in the EU or Türkiye.

### Our code

- Read from our code: `/vendor/` and `/models/` are ignored by Git, and third-party sources and model files are never committed.
- Read from our code: the repository has no CI workflows yet; checks run by hand and are recorded as evidence in each spec.
- Read from our code: the engine's later boundaries that `anet-vision` will be put behind already exist: `anet-serve` (the one authenticated entry point), `anet-access` (users, roles, Argon2 sessions), `anet-trust` (signed bundles handed to a worker as sealed descriptors, specs/0028), `anet-records` and the security log.

### Decided

- Decided by Ibrahim Rayamah, 2026-11-12: the codebase is taken in whole and renamed as Antinet's, then changed surgically; it is not rewritten. The agreement is kept in company records and the repository does not name the codebase or its owners.
- Decided by Ibrahim Rayamah, 2026-11-12: nothing is left out. Every backend (Sophon, Rockchip, x86), every protocol, the model protection, the console, the documents in both languages, the tools and the tests come in. Phases set the order of work, never a removal.
- Decided by Ibrahim Rayamah, 2026-11-12: Sophgo hardware is a target of the tier.

## Scope

In: everything in the codebase's revision, placed under `vision/` and renamed; third-party code and binaries, preset models and the font replaced by pinned, hash-checked fetches; Antinet's own build images for every target the codebase builds (BM1688, CV186X, RK3576, RV1126B, x86-64 Linux); the CI workflows adapted to the new paths; the development-only start switch; the threat model and TODO.md entries.

Not in this spec, each in the next specs in this order, with nothing dropped:

1. 0031, security floor: `anet-vision` started and capped by `anet-serve` as a worker with no listener of its own; models loaded only from bundles `anet-trust` verified (the model protection kept as a second layer after the signature); the imported login replaced by `anet-access`; camera credentials held by `anet-serve` under the site data key and handed over only when a stream starts; NTP and every outbound connection off by default; ONVIF discovery only when a camera manager asks, only on the interface the site named, and recorded; non-root operation with host changes moved to a narrow privileged helper.
2. 0032, results as recorded decisions in `anet-records` with model version and operator action; snapshots and clips stored encrypted through `anet-records` on the site's retention schedule, with a privacy mosaic per camera; reviews by another model stored as advice; GPIO outputs only on an operator's confirmation; camera reconnect with a growing delay and a state per camera.
3. 0033, the console, the API (paths kept, with an OpenAPI document and an event stream) and the live view through `anet-serve`, which first needs a network listener with TLS: today `anet-serve` listens only on a local socket or named pipe, so a browser cannot reach the console before it. The streaming server and nginx are replaced by that path.
4. 0034, signed updates in place of the MD5-checked packages.
5. 0035, BM1684X in PCIe mode under an x86 host, and OpenVINO beside ONNX Runtime on x86, with the inference device named per task and no switch to another device when it is absent.
6. Later: face recognition, the person library and re-identification switched on under a spec with a data protection impact assessment (the code comes in by this spec and stays); a default detector whose code and weights carry no AGPL or non-commercial licence; the reference devices (a BM1688 box and an x86-64 box) and their measured stream counts; the Windows build; the training loop for vision models.

## Requirements

| ID | Requirement |
|---|---|
| VIS-1 | The codebase SHALL live under `vision/`: `vision/src` (engine), `vision/web` (console), `vision/test`, `vision/tools`, `vision/scripts`, `vision/cmake`, `vision/toolchains`, `vision/config`, `vision/nginx`, `vision/data` (without models and fonts), `vision/docs` and `vision/searchtool`. Its CI workflows SHALL live under `.github/workflows/` with names starting `vision-`. It SHALL arrive as files in one commit, without the codebase's Git history. |
| VIS-2 | No file name, path, symbol, macro, CMake option, string, API route, configuration key, credential derivation, log name, package name, systemd unit, console text or document under `vision/` or `.github/` SHALL contain the codebase's product, company, website, code host, container registry or device brand names. The executable SHALL be `anet-vision`, the C++ namespace `anet::vision`, macros and options SHALL start `ANET_VISION_`, and installed paths SHALL be `/opt/anet/vision` for the program and `/var/lib/anet/vision` for data (`/data/anet/vision` WHERE the device's root file system is read-only). |
| VIS-3 | Every source file, test, tool, script, configuration file, console page, document and backend of the imported revision SHALL be present after the import, changed only by VIS-2, VIS-4 to VIS-7 and VIS-10. The workflows that publish to the codebase's own hosting (the mirror and the website notice) SHALL be the only files not carried over, and the status log SHALL list them. |
| VIS-4 | Third-party source, third-party binaries, the model-protection SDK, preset models and fonts SHALL NOT be committed. `vision/third-party.lock` SHALL list each with its name, version, SPDX licence, kind (source, binary, model, font), origin and SHA-256, and `vision/scripts/fetch-third-party` SHALL place each under `vendor/vision/` and refuse any item whose SHA-256 differs. |
| VIS-5 | An item with a public upstream release SHALL be fetched from that upstream. An item without one (the model-protection SDK, preset models, any vendored copy that matches no upstream release) SHALL be fetched from the company artifact store named by `ANET_VISION_ARTIFACTS`, and its lock entry SHALL say so. |
| VIS-6 | WHERE a vendored copy differs from the upstream release it is pinned to, the difference SHALL be kept as a patch under `vision/patches/` and applied after the hash check, and IF a patch does not apply cleanly, THEN the fetch SHALL fail. |
| VIS-7 | Each target (BM1688, CV186X, RK3576, RV1126B, x86-64 Linux) SHALL build from a Dockerfile under `vision/docker/` whose base image is pinned by digest, and no build SHALL pull an image from the codebase's registry or download anything not in `vision/third-party.lock` or the console's `package-lock.json`. The console's packages SHALL install with `npm ci --ignore-scripts`. |
| VIS-8 | WHEN a target is built from the imported revision and from `vision/` in the same image, the two packages SHALL hold the same files, with names mapped by VIS-2, and the same file count. |
| VIS-9 | WHEN the test suite is built and run from the imported revision and from `vision/` in the same image, the two runs SHALL report the same test cases with the same results. |
| VIS-10 | IF `anet-vision` starts without `ANET_VISION_DEVELOPMENT=1` in its environment, THEN it SHALL exit at once with an error naming spec 0031, and every package this spec builds SHALL carry `development` in its file name. This requirement is withdrawn by the spec that completes the security floor. |
| VIS-11 | The release build of the anet engine SHALL NOT include `anet-vision` or any file under `vendor/vision/` while VIS-10 is in force. |
| VIS-12 | `security/threat-model.md` SHALL list `anet-vision` as a development component that does not reach sites, with the gaps in Context, and TODO.md SHALL list specs 0031 to 0035. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| VIS-1 | Directory listing of the import commit; `git log --follow` on a file under `vision/` shows only the import commit. | Not yet run. |
| VIS-2 | `vision/scripts/check-names` tokenises every file name and text file under `vision/` and `.github/`, lowercases each token and compares its SHA-256 against a list of hashed names, so the check names nothing it forbids; it must report zero hits. A planted name must make it fail. | Not yet run. |
| VIS-3 | A script maps every file of the imported revision through the rename and reports any that is missing under `vision/`; the only reported files must be the two workflows. | Not yet run. |
| VIS-4 | `git ls-files` holds no file listed in the lock; the fetch run twice, the second time with one corrupted download, which must be refused. | Not yet run. |
| VIS-5 | Every lock entry's origin read back; a fetch with `ANET_VISION_ARTIFACTS` unset must fail for the store items and name them. | Not yet run. |
| VIS-6 | A fetch with one patch altered must fail. | Not yet run. |
| VIS-7 | Each Dockerfile read back for a digest pin; each build run with outbound connections limited to the lock's origins and the npm registry. | Not yet run. |
| VIS-8 | Package file lists compared for each target. BM1688, CV186X, RK3576 and RV1126B build in an arm64 Linux container on the Mac with the native `aarch64-linux-gnu` compiler; x86-64 builds in the x86 Linux codespace. | Not yet run. |
| VIS-9 | Test runs compared in the x86-64 build (the CPU backend runs without an accelerator); on-device suites for Sophon and Rockchip are owed to a BM1688 box and an RK3576 board (TODO.md). | Not yet run. |
| VIS-10 | Start without and with the switch in the x86-64 container; package names read back. | Not yet run. |
| VIS-11 | The anet release package list read back. | Not yet run. |
| VIS-12 | The threat model's and TODO.md's diff. | Not yet run. |

## Design

**Where it lives.** `vision/` sits next to `engine/`. It stays C++ (AGENTS.md: language is chosen by fitness, and this is a mature C++ codebase with its own tests). `anet-vision` stays its own executable; later specs bind it to the engine through the worker channel of specs/0028, so a fault in its video parsing never shares an address space with the site's keys.

**How the import is done.** A script, kept in the company records with the agreement and not in the repository, copies the revision into `vision/` by the layout of VIS-1 and applies the renaming by a reviewed table of replacements (namespaces, macros, options, paths, routes, keys, unit names, console strings, document text). Renaming is mechanical, so the reviewer reads the table and the check results, not 3,432 diffs. The MQTT credential derivation includes product names, so renaming it changes the derived passwords; compatibility with the codebase's own cloud platform is dropped on purpose, since Antinet does not use it.

**Third-party code.** Fetching by lock keeps the repository Antinet's own, keeps every licence with its library, makes each upgrade a one-line change, and gives the SBOM tool its input. The unversioned copies are matched to an upstream commit by content during the import; where none matches, the copy goes to the artifact store as it is, so the build stays exactly what it was.

**Build images.** The codebase's Sophon and Rockchip images exist only in its registry. Ours are written from what its build scripts call (CMake, the `aarch64-linux-gnu` toolchain, Node for the console, Python for the checks) on Ubuntu 20.04, whose C library matches the Sophon system images, so a package links against no newer symbols than the device has. On the Mac the aarch64 targets build natively in an arm64 container, which also makes the cross compiler the native one; the x86 Linux codespace builds the x86-64 target.

**Why a development switch.** The code as imported would put an `admin`/`admin` service on every interface of any machine it runs on. The switch makes an accidental installation fail loudly, and VIS-11 keeps it out of releases, until 0031 is in place.

**Alternatives considered.** Importing with the codebase's Git history: rejected, because the history names the codebase and its owners. Committing `3rd/` and `prebuild/` as they are: rejected, because third-party code and models are never committed here and 450 MB of copies would hide every upgrade. Doing the security floor in the same spec: rejected, because a mechanical import and a security change in one diff cannot be reviewed for either; the import first gives the security work a clean baseline. Dropping the Rockchip backend, GB28181 or the model protection: rejected by the decision that nothing is left out.

**Reversible.** The layout, the names and the build images can change later. The choice to keep the codebase in C++ as a separate process is the one that is costly to undo.

## Risks and open questions

1. **Model-protection source.** The SDK is closed; Antinet can ship it only as a binary it cannot audit or rebuild. The reviewer decides whether to obtain its source under the agreement, so that 0031 can build it here and keep it as the second layer after the signature.
2. **Sophon device for evidence.** On-device checks need a BM1688 box (an SE9-16 box or an SM9 development kit). Until one is at hand, those checks go to TODO.md under "Not yet verified".
3. **Old system images.** The Sophon system images are Ubuntu 20.04 with Linux 5.4 and 5.10, which weighs against the five-year security support rule. Recorded for 0031 and the hardware list.
4. **Supply.** Sophgo's Entity List status is a supply risk for the hardware, not a bar to buying it in the EU or Türkiye.
5. **CI.** This adds the repository's first CI workflows. The nightly Sophon workflow needs a self-hosted runner with a device; it is carried over and stays disabled until one exists.
6. **Biometric features.** Face recognition, the person library and re-identification come in with the rest and are kept. Under the GDPR, KVKK and the EU AI Act they need a data protection impact assessment before a site switches them on, which is the later spec named in Scope.

## Status log

- 2026-11-12: An earlier version of this spec was approved by delegation and committed in 7970a97, with decisions D1 to D14 and requirements VID-1 to VID-23. It left the Sophon and Rockchip builds, GB28181, vision-language models inside the tier and the face and person features out, and chose an x86-64 reference box.
- 2026-11-12: Ibrahim Rayamah decided that nothing is left out and that Sophgo hardware is a target. This revision supersedes the 7970a97 version and returns the spec to Draft. VID-1 to VID-23 and D1 to D14 are withdrawn. The parts of them that still hold (no listener of its own, camera credentials, encrypted snapshots with retention and a privacy mosaic, discovery on request, reconnect and camera state, no device fallback, the documented API and event stream, a default detector free of AGPL) move to the later specs named in Scope. Outside contributors' copyright (D1) is not carried, by the same decision.
- 2026-11-13: Approved by Ibrahim Rayamah as drafted. Answers to Risks and open questions, as drafted: (1) the model-protection SDK comes in as a binary item from the company artifact store, marked binary in the lock, and its source is requested under the agreement for 0031; (2) on-device Sophon and Rockchip checks go to TODO.md under "Not yet verified" until a BM1688 box and an RK3576 board are at hand; (3) and (4) stay recorded risks for 0031 and the hardware list; (5) the nightly Sophon workflow is carried over disabled until a runner with a device exists; (6) the biometric features stay in the code and are switched on only under the later spec with an impact assessment.

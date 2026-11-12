# 0030 Video and vision tier

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The decision of 2026-11-12 to give Antinet a video and vision tier by bringing in an existing C++ video analytics codebase that Antinet holds the right to use as its own (the agreement is kept in company records); AGENTS.md section 2 (authenticate every caller, verify every model, encrypt stored records, no outbound connections by default, log security events and model changes, cap CPU and memory, secure defaults, SBOM), section 3 (log every decision with input reference, model version, confidence, answer and operator action; the operator decides), section 6 (never trigger machine actions) and section 7 (personal data) |
| Affects | New top-level `vision/` (the C++ engine `anet-vision` and its browser console); `anet-serve` (starting, supervising and fronting `anet-vision`; the `/vision` routes; camera credentials; the live view); `anet-trust` (handing verified vision models to `anet-vision`); `anet-access` (vision permissions in the role table); `anet-records` (vision results and their snapshots); `anet-sbom` (the C++ and JavaScript dependencies); `security/threat-model.md`; `TODO.md`; `README.md`. Depends on specs/0031 (the network listener) for the console and for callers on other machines. |
| Approved by | Ibrahim Rayamah, 2026-11-12, by delegation ("review and perform the best options in terms of product, ease of customer use and reliability"), with decisions D1 to D14 as recorded below |

## Problem and outcome

Factories have cameras on lines, gates and work areas, and the questions they want answered from them are routine: is a part defective, is the required protective equipment worn, how many items passed, is something in a zone where it should not be. Today a site gets those answers from a cloud video service, which sends its video off the premises, or from a closed box that the site cannot inspect, update on its own terms or tie to its other models. A vendor that wants to add vision to its product has to build the whole video path itself: camera connections, decoding, the models, tracking, zones and event delivery.

The outcome: on a box the site owns, a vendor's product reads the site's cameras, runs signed vision models on them, and hands back results that the operator reviews, with every result recorded the way Antinet records decisions and nothing leaving the site unless the site switched it on. Measured by: on the reference box (D2), a published number of 1080p camera streams processed at a published analysis rate with the default detector (D12), inside the vision memory budget, for 72 hours without a restart, with the console reachable only after an `anet-access` login and every model refused unless `anet-trust` verified it.

## Intent

Bring the imported codebase into the repository as Antinet's `anet-vision`, renamed throughout, and put it behind the engine's existing boundaries: logins and roles from `anet-access`, model verification from `anet-trust`, records from `anet-records`, the process supervision and caps of specs/0028, and OpenVINO as the inference backend on Intel hardware.

## Context

Each fact says whether it was read from source, read from our code, cited or decided. All were checked on 2026-11-12. The imported codebase's revision is recorded in company records with the agreement.

### The imported codebase

- Read from source: about 1,208 C++17 source and header files under `src/` (`api`, `app`, `db`, `flow`, `infer`, `linkage`, `media`, `mem`, `network`, `nn`, `platform`, `service`, `util`) and a Vue 3 console under `src/web` (Vite, Element Plus, Vue Flow, ECharts, flv.js for live video). One executable holds the whole backend; services are assembled through a service registry at start-up. Its configuration and events live in SQLite.
- Read from source: camera intake covers RTSP, ONVIF discovery with authenticated access, GB28181 device management and signalling, USB cameras and files, through FFmpeg 4.4.6 with CPU, Rockchip and Sophon decode and encode paths (`src/media`). It has a privacy mosaic for image regions.
- Read from source: the task graph covers detection, classification, tracking, OCR, landmarks, segmentation, open-vocabulary localisation, vision-language models, zones, counters and on-screen overlays (`src/flow`, `src/infer`, `src/nn`). It also holds a face library with person records, face comparison and person re-identification (`src/flow/face`, `src/service/face`).
- Read from source: the inference backend is chosen at build time: ONNX Runtime 1.26.0 on the CPU for x86, Sophgo's runtime for BM1688 and CV186X, Rockchip's RKNN runtime (and RKLLM on RK3576) for Rockchip. There is no OpenVINO backend. The x86 decode nodes expect YOLO-family outputs.
- Read from source: the package runs the engine with an HTTP service on TCP 8000 and a WebSocket service on TCP 9000 behind an nginx proxy on 8080, a streaming server (SRS) on 1936, 1985 and 18088 that feeds the console's live view, and device discovery on UDP 8000.
- Read from source: authentication is one table of users with passwords stored as upper-case unsalted MD5 in `auth.json`; the client sends the MD5 of the password; the factory default is MD5 of `admin`; tokens are UUIDs with a fixed lifetime. There are no roles.
- Read from source: models are protected by closed prebuilt encryption libraries tied to a device certificate; a format router picks a loader from the file's first four bytes; the default package profile loads plaintext models without authorisation. Nothing checks a signature.
- Read from source: results leave the box through an MQTT client, HTTP webhooks, a REST API and a WebSocket; GB28181 signalling talks to a remote platform. Its REST API is documented for integrators.
- Read from source: one review path lets a vision-language model drop a detection result outright when its answer qualifies as a rejection.
- Read from source: about 20 third-party projects are vendored under `3rd/` and `prebuild/` (OpenSSL 3.5.3, curl 8.17.0, Crypto++ 8.9.0, fmt 7.1.2, glog, libevent 2.1.12, Eigen 3.2.92 under MPL-2.0, mp4v2 2.0.0 under MPL-1.1, Paho MQTT C 1.3.15, SRS 6.0, SQLiteCpp 3.3.3 with SQLite, uWebSockets, uSockets, zlib 1.3.1, tokenizers-cpp, ONNX Runtime, libsophon, FFmpeg 4.4.6 under LGPL-2.1-or-later, Rockchip MPP, librga, RKNN and RKLLM runtimes), each under its own licence. The x86 example models are YOLO-family exports, and the RKNN example manifest includes two models under AGPL-3.0.
- Read from source: the codebase's own notice gives copyright to its contributors as a group, and its contribution rules take outside contributions under Apache-2.0 with a sign-off and no contributor agreement. Its history shows about 17 commit authors.

### Our code

- Read from our code: `anet-decide` already loads OpenVINO models from memory (`read_model_from_memory`), so a verified model never needs a path the loader opens again.
- Read from our code: specs/0028 runs language models in a child process that holds no keys, receives verified files as sealed descriptors over `SCM_RIGHTS`, runs under the site's cgroup or a job object, and is recorded when it starts and exits.
- Read from our code: `anet-serve` listens only on a Unix socket or a named pipe (specs/0015). A browser cannot reach either, and neither can a program on another machine; "Mutual TLS between machines" is an open goal in TODO.md.
- Read from our code: `anet-access` holds users, roles and sessions with Argon2 password hashes; `anet-records` holds encrypted decision records sealed per day; the security log has one writer per directory.

### Regulation and licences

- Cited (EU AI Act, Article 5(1)(f), in force since 2 February 2025, and commentary from the Future of Privacy Forum): emotion recognition in the workplace is prohibited, except for medical or safety reasons. Detecting physical states such as drowsiness is not emotion recognition.
- Cited (EU AI Act, Annex III point 1; GDPR Article 9; KVKK Article 6): biometric identification is a high-risk use, and biometric data is a special category of personal data under both the GDPR and Türkiye's KVKK.
- Cited (model pages, to be confirmed against each official repository and checkpoint before use): RT-DETR, YOLOX and D-FINE are published under Apache-2.0, which allows commercial use. A code licence and a weights licence can differ.
- Cited (Intel product specifications, vendor pages): Intel sells embedded Core Ultra parts with an NPU (for example the Core Ultra 5 125HL, launched Q2 2024), and industrial box makers build fanless machines on them with long-life availability programmes; prices for finished fanless boxes were not published in the sources found.

### Decided

- Decided by Ibrahim Rayamah, 2026-11-12: the codebase is brought in and renamed as Antinet's, not rewritten. The agreement allowing this is kept in company records and is not named in the repository.
- Decided by Ibrahim Rayamah, 2026-11-12: the 4-core minimum machine is the floor for the base engine; this tier names its own supported hardware.
- Decisions D1 to D14 below, made under the delegation recorded in the header.

| ID | Decision | Why |
|---|---|---|
| D1 | Before the import, every file holding a line written by an author the agreement does not cover in writing is listed from the codebase's history. Each such file is rewritten before the first release, unless the agreement is extended to name that author first. | It is the only option that can be shown to hold from the history itself, whatever counsel later says. |
| D2 | The reference box is a fanless industrial x86-64 machine on an embedded Intel Core Ultra part with an NPU and integrated GPU, 16 GB of memory, two Ethernet ports (one for the camera network, one for the plant network), a 24 V DC input, and a written availability commitment from its maker of at least seven years. The first unit is bought on quotes against these criteria. Any x86-64 machine with AVX2 is also supported, on the devices OpenVINO finds there. | One measured box gives customers a cameras-per-box figure they can order against; industrial build and long availability matter more than unit price for a site that installs once; OpenVINO is already in the engine. |
| D3 | The import arrives as one commit that already carries Antinet's names, after automated checks for names, licences, committed binaries and secrets, whose output goes in this spec's status log. Each security change afterwards (D5 to D10) is its own commit, reviewed as usual. | A reviewer can check the import for what it contains, and every behaviour change after it stays small enough to review line by line. |
| D4 | Each site's configuration names the inference device per task (CPU, integrated GPU or NPU). IF the named device is absent, THEN the task does not start and says which device is missing. The installer proposes the device and the vision memory budget measured on the reference box. | No silent switch to a slower device (AGENTS.md, no fallbacks), while a site still gets a working proposal without tuning anything. |
| D5 | `anet-vision` opens no listening socket. Its console, its API and its live view are reached only through `anet-serve` under `/vision`, over the network listener of specs/0031 (HTTPS with the site's certificate authority for people, mutual TLS for programs) or the local listener of specs/0015. | One login system, one set of ports, one place to audit. |
| D6 | The streaming server and nginx are removed. `anet-vision` sends the live view with its overlays to `anet-serve` over the private channel, and `anet-serve` serves it as an HTTP-FLV stream to sessions holding the view permission, so the console's player is unchanged. | The live view keeps working for operators without a second server and its ports. |
| D7 | The imported REST API keeps its paths and fields under `/vision`, and an OpenAPI document of it ships with each release. Results also stream to callers as server-sent events at `/vision/events`. | Vendors integrate from Python, C# and Node; a documented, stable API and an event stream are the least work for them. |
| D8 | Camera credentials are held by `anet-serve`, encrypted under the site data key, handed to `anet-vision` only when a stream starts, and never written to a log or to `anet-vision`'s own files. `anet-vision`'s SQLite database holds configuration without secrets or results. | Camera passwords open the site's cameras; they get the same protection as the engine's other secrets. |
| D9 | Snapshots and clips attached to results are stored through `anet-records`, encrypted per day like other records, and deleted on the site's retention schedule. A privacy mosaic can be switched on per camera. | Frames of a work area are personal data under the GDPR and KVKK. |
| D10 | Face recognition, the face and person library, person re-identification and any inference of emotion are not built in this tier. Bringing any of them back needs its own spec with a data protection impact assessment. | Emotion recognition at work is prohibited in the EU, and biometric identification is high-risk with special-category data. |
| D11 | ONVIF discovery runs only when a user with the manage-cameras permission asks for it, sends its probe only on the camera interface the site named, and is recorded. Stream connections go only to addresses the site configured. | Discovery has to work for an easy first setup, without turning `anet-vision` into something that scans the plant on its own. |
| D12 | No model under AGPL or a non-commercial licence ships. The default detector is chosen from Apache-2.0 detectors whose weights are also Apache-2.0 (RT-DETR, YOLOX and D-FINE are the first candidates), by measurement on the reference box, signed, and shipped with the tier. Sites may load their own signed models of any licence they hold. | A new site needs a detector that works on day one, and a vendor needs one it can ship without licence risk. |
| D13 | A camera that drops is reconnected with a growing delay up to a ceiling, a bad stream never stops the others, every camera reports its state (connected, reconnecting, failing with the reason), and configured tasks start again after `anet-vision` or the machine restarts. | A box that watches cameras runs unattended for months. |
| D14 | The Rockchip and Sophgo backends are kept in the tree, renamed, and not built until a later spec with the hardware. GB28181 and vision-language models inside `anet-vision` are out of this tier; vision-language requests go to `anet-explain`. | It keeps the hardware choice open (memory "edge accelerator hardware") without shipping code nobody has tested. |

## Scope

In: the codebase imported under `vision/` and renamed; the D1 list; a Linux x86-64 build; the OpenVINO backend; `anet-vision` supervised by `anet-serve`; D4 to D13; third-party code moved to a pinned fetch; the SBOM; the threat model.

Out, each for a later spec: the network listener itself (specs/0031); the Windows build; the Rockchip and Sophgo builds; GB28181; face, person and emotion features; vision-language models inside `anet-vision`; the training loop.

## Requirements

| ID | Requirement |
|---|---|
| VID-1 | The imported code SHALL live under `vision/` and SHALL carry Antinet's names only: the executable `anet-vision`, the C++ namespace `anet::vision`, configuration keys, file paths, log names and console text. No file under `vision/` SHALL name the codebase it came from. |
| VID-2 | Before the import is committed, a list SHALL be produced from the codebase's history of every file holding a line by an author the agreement does not cover in writing (D1). The first release SHALL NOT contain any listed file unchanged. |
| VID-3 | Third-party source and binaries SHALL NOT be committed. A fetch script SHALL download each at a pinned version into the ignored `vendor/` directory and SHALL refuse any download whose SHA-256 differs from the pinned value. |
| VID-4 | The closed model-encryption libraries, their provisioning tool and the code that calls them, the streaming server, nginx, the face and person library, person re-identification and any emotion inference SHALL be removed from the build. IF the build would link or package any of them, THEN it SHALL fail. |
| VID-5 | `anet-vision` SHALL open no listening socket. It SHALL talk to `anet-serve` only over the private channel of specs/0028, and its console, API and live view SHALL be reached only through `anet-serve` under `/vision`. |
| VID-6 | Every request under `/vision` SHALL carry an `anet-access` session, and `anet-serve` SHALL check the session's role against the vision permissions (view results and live video, act on results, manage cameras, manage tasks, manage models) before passing the request on. The imported user table, its MD5 hashes, its default password and its tokens SHALL be removed. |
| VID-7 | `anet-vision` SHALL load a model only from files `anet-serve` handed it after `anet-trust` verified the bundle, as WRK-5 of specs/0028 does, and SHALL never open a model by path. IF a task names a model that is not in a verified bundle, THEN the task SHALL not start and `anet-serve` SHALL record the refusal. |
| VID-8 | WHERE the build targets x86-64, `anet-vision` SHALL run models through OpenVINO on the device each task names, reading each model from memory. IF the named device is absent, THEN the task SHALL not start and SHALL report the missing device; it SHALL NOT run on another device. |
| VID-9 | WHEN a task produces a result, `anet-vision` SHALL send it to `anet-serve`, which SHALL record it in `anet-records` with a reference to the frame, the camera, the task, the model and its version, the confidence and the answer, and SHALL record the operator's later action on it. |
| VID-10 | No model SHALL remove, hide or suppress a result. A review by another model SHALL be stored as advice next to the result, and only an operator's action SHALL change the result's state. |
| VID-11 | Snapshots and clips SHALL be stored only through `anet-records`, encrypted, and deleted on the site's retention schedule. WHERE the site switched on the privacy mosaic for a camera, stored and streamed frames from it SHALL carry the mosaic. |
| VID-12 | Camera credentials SHALL be stored by `anet-serve` encrypted under the site data key, handed to `anet-vision` only for a stream it is starting, and never written to a log, a record or `anet-vision`'s files. |
| VID-13 | MQTT, webhooks and any other connection that leaves the machine, other than to configured cameras, SHALL be off by default. WHERE the site switched one on, each use SHALL be recorded in the security log with the destination. |
| VID-14 | `anet-vision` SHALL connect only to camera addresses the site configured, and SHALL send ONVIF discovery probes only when a user with the manage-cameras permission asks, only on the interface the site named, recording each run. It SHALL never write to a controller or any device beyond a camera's own discovery and stream setup. |
| VID-15 | `anet-serve` SHALL serve the live view of a camera, with overlays, as an HTTP-FLV stream to sessions holding the view permission, from frames `anet-vision` sends over the private channel. |
| VID-16 | The imported REST API SHALL be available under `/vision` with its paths and fields, described by an OpenAPI document shipped with each release, and results SHALL stream as server-sent events at `/vision/events`. |
| VID-17 | WHEN a camera stream drops, `anet-vision` SHALL reconnect with a delay that grows to a configured ceiling and SHALL keep the other streams running. Each camera's state and its last failure reason SHALL be readable under `/vision`. WHEN `anet-vision` or the machine starts, the configured tasks SHALL start again. |
| VID-18 | IF a camera stream, a frame or a model output is malformed or exceeds the bounds the site configured (resolution, frame rate, bitrate, result count), THEN `anet-vision` SHALL drop that input, report it to `anet-serve` and keep the other streams running. |
| VID-19 | `anet-serve` SHALL start `anet-vision` under the cap of specs/0028 WRK-12 with the vision memory budget the site configured, and SHALL record its start, with the executable's SHA-256, and its exit, as WRK-10 and WRK-11 do. WHEN `anet-vision` exits, `anet-serve` SHALL keep serving, SHALL answer `/vision` requests with 503 until it runs again, and SHALL start it again. |
| VID-20 | The SBOM SHALL list every C++ library, the console's JavaScript packages and every shipped vision model, each with its version and licence. No library under GPL or AGPL SHALL be linked, and no model under AGPL or a non-commercial licence SHALL ship. |
| VID-21 | Every third-party library SHALL be at a release with no known vulnerability in the advisory databases the release checks use, or this spec's status log SHALL name the advisory and why it does not apply. |
| VID-22 | The release SHALL ship a signed default detector whose code and weights are under Apache-2.0, chosen by measurement on the reference box (D12). |
| VID-23 | On the reference box the release notes SHALL publish the number of 1080p streams, the analysis rate per stream and the vision memory budget measured with the default detector over 72 hours without a restart. |
| VID-24 | `security/threat-model.md` SHALL describe `anet-vision` as a process boundary that parses untrusted video, what it holds, what it can reach and what a compromised `anet-vision` can still do, and SHALL add camera credentials and stored frames as assets. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| VID-1 | A build check fails if any file under `vision/` matches the imported codebase's names. | Not yet run. |
| VID-2 | The list produced from the history, kept in company records; a release check compares the listed files' hashes against the import. | Not yet run. |
| VID-3 | The fetch script run twice, once with a corrupted download. | Not yet run. |
| VID-4 | A build check that lists the linked libraries and packaged files of `anet-vision`. | Not yet run. |
| VID-5 | On Linux, `/proc/<pid>/net` and `/proc/<pid>/fd` of a running `anet-vision` show no listening socket. | Not yet run. |
| VID-6 | Requests under `/vision` without a session, with a session lacking the permission, and with one holding it. | Not yet run. |
| VID-7 | A task naming an unsigned model and one naming a tampered bundle are refused and recorded; on Linux the model is mapped from a `memfd`. | Not yet run. |
| VID-8 | A detector runs on the CPU in the x86-64 Linux container and gives the same boxes as the imported ONNX Runtime path within a stated tolerance; a task naming an absent NPU does not start. Integrated GPU and NPU runs are owed to the reference box. | Not yet run. |
| VID-9 | A recorded result read back with every field; an operator action read back. | Not yet run. |
| VID-10 | Read from the code: no path removes a result; a test of the review path stores advice and leaves the result unchanged. | Not yet run. |
| VID-11 | A stored snapshot read back from disk is not plain JPEG; a snapshot past the retention date is gone; a masked camera's stored frame carries the mosaic. | Not yet run. |
| VID-12 | The credential store read from disk is not plain text; logs and `anet-vision`'s files searched for a test password find nothing. | Not yet run. |
| VID-13 | A test with the default configuration sees no outbound connection beyond the configured camera; a test with MQTT switched on sees the security log record. | Not yet run. |
| VID-14 | Discovery without the permission is refused; with it, the probe leaves only the named interface and is recorded; read from the code, the list of calls that send to a camera or device. | Not yet run. |
| VID-15 | A session with the view permission receives FLV from a test stream; one without it is refused. | Not yet run. |
| VID-16 | The OpenAPI document validated against the routes; a client reads events from `/vision/events`. | Not yet run. |
| VID-17 | A test RTSP source is stopped and started again: the stream reconnects, a second stream never stops, the state is readable; after a restart of `anet-vision` the tasks run again. | Not yet run. |
| VID-18 | Fuzz targets on the stream demuxing and the result parsing; a test with one malformed stream among good ones. | Not yet run. |
| VID-19 | A test kills `anet-vision` and sees `/vision` answer 503, the rest of the service answer, the exit recorded and `anet-vision` running again; on Linux the cgroup's `memory.max` is read back. | Not yet run. |
| VID-20 | The SBOM of a build read back against the fetch script's list and the shipped models. | Not yet run. |
| VID-21 | The release vulnerability check over the pinned versions. | Not yet run. |
| VID-22 | The default detector's bundle verified, and its code and weights licences read from their official sources. | Not yet run. |
| VID-23 | The 72-hour run on the reference box. | Owed to the reference box (TODO.md). |
| VID-24 | The threat model's diff. | Not yet run. |

## Design

**Where it lives.** `vision/` sits next to `engine/`. It stays C++, because it is a mature C++ codebase and the decision of 2026-11-12 is to use it rather than rewrite it. `anet-vision` is a separate executable bound to the engine through the private channel of specs/0028 rather than a C interface in the service's process, because it parses untrusted video with large C libraries and must not share an address space with the site's keys.

**What changes in the imported code.** Its authentication, its HTTP and WebSocket listeners, nginx, the streaming server, its model encryption, its outbound clients and its face and person features are cut at their interfaces: requests, results and live frames move over the channel, and `anet-serve` does authentication, records, credentials and egress. Its media, flow, inference and console code stay as they are apart from the renaming, so the review after the import stays small. The OpenVINO backend is added as one more implementation of its existing inference backend interface, next to the ONNX Runtime one.

**Order of work.** The D1 list and the import first; then the cuts D5, D6 and D8 with their requirements, so nothing insecure ever runs on a site; then OpenVINO, records, reliability and the API; the default detector and the reference-box measurement last. specs/0031 is written and approved alongside, because the console is unreachable from a browser until it lands.

**Third-party code.** Moving `3rd/` and `prebuild/` out of the tree into a pinned fetch keeps the repository Antinet's own, keeps each library's licence with the library, and makes upgrades one line each. Several pins are old (fmt 7.1.2, Eigen 3.2.92, FFmpeg 4.4.6) and are upgraded where VID-21 requires.

**Alternatives considered.** Rewriting the tier in Rust: rejected by the decision of 2026-11-12. Keeping the codebase's own web stack, login and streaming server beside `anet-serve`: rejected, because it leaves two authentication systems and open ports, against AGENTS.md section 2. Keeping the streaming server bound to loopback: rejected, because any local program could then pull camera video. Loading `anet-vision` into the service's process: rejected for the reason above. Shipping the imported YOLO-family example models as the default: rejected, because their weights' licences are not ones a vendor can ship freely. Falling back to the CPU when a named device is absent: rejected under the no-fallback rule; the installer's proposal gives the same ease without the silent change.

**Trade-offs made on purpose.** Industrial build and long availability over the lowest unit price for the reference box. One HTTP-FLV live path through `anet-serve` over lower latency options such as WebRTC, so the console's player and the security model stay simple. Dropping face features costs some customers a capability in exchange for staying clear of prohibited and high-risk uses.

**Reversible.** The reference box, the supported devices, the default detector, the Rockchip and Sophgo builds, GB28181 and face features are each a later spec or a configuration change. The process boundary, the removal of the encryption libraries and the single login system are the choices that are hard to undo.

## Risks and open questions

1. **Authors outside the agreement.** D1 makes this checkable, but the number of files to rewrite is unknown until the list exists.
2. **Network listener.** The console needs specs/0031. Until it is implemented, the tier can be tested only through the local listener.
3. **Default detector quality.** The Apache-2.0 candidates may need their own output decoding, since the imported x86 decode nodes expect YOLO-family outputs.
4. **Stream count.** Unknown until measured on the reference box.
5. **Hardware not at hand.** The integrated GPU, the NPU, the reference box and the Rockchip and Sophgo targets cannot be tested from this Mac or the x86 Linux codespace. Those checks go to TODO.md under "Not yet verified" and do not hold the spec at Approved.

## Status log

- 2026-11-12: Drafted after the decision to bring the codebase in under the agreement.
- 2026-11-12: Reviewed for product, ease of customer use and reliability. Added the network listener dependency, the live view path, camera credentials, stored frames, face and emotion exclusions, discovery limits, the integrator API, reconnection and restart, the device rule and the default detector. Decisions D1 to D14 made under the delegation "review and perform the best options in terms of product, ease of customer use and reliability" and approved on that basis by Ibrahim Rayamah.

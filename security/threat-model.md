# Antinet threat model

This is the threat model AGENTS.md section 1 asks for (specs/0019). It names what an attacker would want from Antinet, every way in, who could try, and for each threat the control that stops it with the requirement IDs that show it holds. Where nothing stops a threat yet, it says so and names the TODO.md entry or spec that tracks it. A spec that adds or changes an asset, an entry point, a trust boundary or a security control updates this file before it is marked Implemented (specs/README.md, step 5), and each release records the commit of this file.

Last reviewed: 2026-11-06, against specs/0001 to specs/0023.

## How to read the platform column

Every control has been shown only where its tests ran. Specs 0001 to 0013 ran on macOS arm64 and on Linux arm64 in Docker. Specs 0014 to 0020 ran on macOS arm64 only; their Linux run is owed (TODO.md, "Linux run of the guarded model loads"). Nothing has run on Windows: the Windows code paths compile, pass clippy and link from macOS, and every spec is gone over again on the Windows PC (TODO.md, "Windows pass over every spec"). A row that says "macOS, Linux" therefore means "not yet shown on Windows".

## What is protected

| Asset | Where it lives | Why it matters |
|---|---|---|
| Model and runtime bundles | The signed model store: `bundles`, `staging`, `state.json` (specs/0002, specs/0007) | A changed model gives wrong advice; a changed runtime bundle is native code the engine loads into its own process. |
| The vendor signing key | `signing-key.json` on the vendor's build machine, owner-only (WIN-11) | Whoever holds it can sign models and runtimes every site trusts. |
| The site signing key | `site-signing-key.json` in the access store, encrypted under a key derived from the site data key (SRV-23) | Whoever holds it can sign explanation models that site trusts. |
| The site data key | 32 bytes the vendor's product supplies, or that `anet setup` generates and writes once to `site.key` in the site home (specs/0049); the tools read it from a private hex file (REC-8) | Every other site secret derives from it: record keys, pseudonyms, the password pepper, the access store's tags and the site signing key's wrap. |
| The security log | `security-*.jsonl`, the evolving key state and `security.lock` (specs/0003) | It is the record of who did what, which certifiers and incident responders rely on. Its initial key is kept off the machine (LOG-14). |
| The site home | One folder, `--home`, `ANET_HOME` or `.anet` in the engine account's home folder, holding `log`, `site.key`, `access`, `models` and `records` (specs/0049) | It holds every store of a site, so whoever can change it can change the site. |
| Decision, action and explanation records | `decision-log`, sealed per day (specs/0009, specs/0012) | They hold what operators did and why, under GDPR and KVKK. |
| The access store | `principals.json`, `policies.cedar`, `settings.json`, `bindings.json`, each with an HMAC tag (specs/0014, specs/0015) | It decides who may do what. |
| Passwords and session tokens | Argon2id hashes with a pepper; tokens bound to one connection (ACC-6, SRV-6) | They are how people prove who they are. |
| Prompts, answers, tool definitions and results, embedding inputs and vectors, cases and explanation texts | In memory only; never logged (SRV-24, LOGH-1, LOGH-2, CTL-5, VEN-5, VEN-27) | Operators' questions, a site's process knowledge and its plant data are confidential. |
| Alarm and sensor data | In memory today (specs/0008, specs/0013) | They describe the plant. |
| The release SBOM and its envelope | Produced per release (specs/0006) | Customers rely on it to know what they run. |

## Ways in

1. **Bundle files**: envelopes, manifests, GGUF entries, OpenVINO IR files, ONNX files, `runtime.json`, `plugins.xml` and runtime libraries, read on import and on every load.
2. **Engine state files**: the access store, the security log and its key state, the day key file, the site key file and the vendor public key files.
3. **The local service** (`anet serve`): a Unix socket or a named pipe with the routes of VEN-26: `GET /health`, `GET /v1/models`, `GET /v1/status`, `POST /v1/login`, `POST /v1/logout`, `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/embeddings`, `POST /v1/models/load`, `POST /v1/models/unload`, `POST /v1/models/import`, `GET /v1/tasks`, `POST /v1/tasks/{task}/load`, `POST /v1/tasks/{task}/unload`, `POST /v1/tasks/{task}/decisions`, `GET /v1/tasks/{task}/decisions/{id}/explanation`, `POST /v1/tasks/{task}/decisions/{id}/actions`, `GET /v1/records`, `GET /v1/settings`, `PUT /v1/settings`, and with the vision tier (specs/0031) `POST /v1/vision/api/{route}` (or `PUT` for the management chunk upload), `GET /v1/vision/media/{path}` and `GET /v1/vision/events`, and since specs/0032 `POST /v1/vision/bundles`, `GET /v1/vision/models` and `PUT /v1/vision/models`.
4. **The command-line tools**: `anet`, `anet-access`, `anet-sign`, `anet-sbom` and `anet-audit`. Since specs/0049, `anet setup` creates a site's stores in its home and prints the two logs' initial keys once, and `anet serve` with no folder options serves the home.
5. **The in-process Rust API** the vendor's product calls, where every guarded operation takes a session (ACC-23).
6. **Text that reaches a prompt or a model**: chat messages, tool definitions, tool calls and results, alarm descriptions and task summaries that become explanation prompts, cases posted to a task, and embedding inputs.
8. **Images and audio in chat requests** (specs/0026): PNG and JPEG images and WAV clips, inline as base64 only, decoded by `anet-media` in Rust (fuzzed) before their pixels and samples reach llama.cpp's projector; the projector itself is a second GGUF (`mmproj.gguf`) in the signed bundle, read by `anet-gguf` and llama.cpp. `stb_image` and `miniaudio` are compiled into the multimodal library and never called.
9. **The worker's channel** (specs/0028): frames the worker process writes to the service over an inherited socket pair (Unix) or its standard pipes (Windows), read by a bounded decoder that is fuzzed.
11. **The network listener** (specs/0035), only when a site starts the service with an address, a certificate and its key: the same routes over TLS 1.3 to persons who log in on that connection; no program session exists there.
10. **The vision worker's channel** (specs/0031): the same frames from `anet-vision`, carrying answers, files as credited pieces of a declared size and digest (specs/0038) and events; the service parses every event before it reaches a stream. In the other direction the worker parses request bodies, multipart included, that the service passes through unparsed.
12. **The typed-decision routes and import** (specs/0047): `POST /v1/systemone`, `POST /v1/decisions` and `POST /v1/typed/decide` with a state and typed questions checked by the imported validator; `GET /v1/typed/models`, `POST /v1/typed/models/{name}/load` and `/unload`; `POST /v1/typed/decisions/{id}/actions`; and `POST /v1/typed/import`, whose body is a JSON header and the model's files, written to a private staging directory, bounded by `typed_max_import_bytes` and signed with the site key. No path a caller names is read.
14. **The typed-decision runtime bundle** (specs/0048): ONNX Runtime's library, packaged by `anet-sign typed-runtime` from Microsoft's release archive at a pinned version and digest, signed as role `typed-decision-runtime`, checked (one library, a known platform, a release version) on every load, sealed by the store and loaded by the runner through `ort::init_from` on the handed file only.
13. **The typed-decision runner's channel** (specs/0047): packets an `anet-typed` runner writes to the service over an inherited socket pair (Unix) or its standard pipes (Windows), framed by `anet-worker-channel` and parsed into a closed set of replies that refuse unknown fields; the scores are checked against the questions before they are calibrated.
7. **The process environment**: `ANET_SOCKET` for the client, and the tracing configuration of an embedding product (specs/0016).

## Trust boundaries

- **The vendor's build machine and the site.** Bundles and the SBOM are signed on the build machine and verified on site against anchors that restrict which bundle kinds each key may sign (WIN-7 to WIN-10, SRV-23).
- **The vendor's product and the engine.** They share one process. The engine's guards check every call, but they cannot stop a hostile host (specs/0014, Risks); the only process boundary is the local service.
- **The service and its worker.** Where a site runs the worker engine (specs/0028), the language-model runtime is a child process of the service that holds no key and opens no file of the engine's state. The service trusts the worker only for its answers: every frame is bounded and checked, and what the worker reports about a load is recorded and decides nothing. The worker runs under the engine's account, so this is a boundary between address spaces, not between accounts.
- **The service and the vision worker.** `anet-vision` (specs/0031) is a child that holds no key and no session and knows callers only by pseudonym. The service decides who may ask for what from its own route table and trusts the worker only for its answers and events, each bounded and checked. The worker runs under the engine's account with `no_new_privs` inside a memory and CPU cap, so this too is a boundary between address spaces, not between accounts.
- **The service and a typed-decision runner.** Each loaded typed model runs in an `anet-typed` runner (specs/0047) started with no arguments but `runner --channel`, an empty environment and the channel as its standard input; it opens no listener and no connection and reads only the verified files the service hands it (sealed copies on Linux, pinned handles on Windows, verified paths elsewhere). The service checks every request, the session and its roles before the runner is asked, calibrates and records the answers itself, and trusts the runner only for its scores; a runner that fails or exits costs one answer and is started again from a fresh verification.
- **Operating-system accounts.** The store, the log and the access store must belong to the engine's account; administrators and the kernel are trusted (specs/0002, decision 3).
- **Peers of the local service.** A peer is a program known by its account (and optionally its executable's hash), or a person who logged in on that connection (SRV-2, SRV-4 to SRV-6).
- **Roles.** Observer, Operator, Engineer, Supervisor, ConfigureAdmin and SecurityAdmin, with security actions reserved to SecurityAdmin and no program able to act on a decision (ACC-1, ACC-17, SRV-22); over the socket an operator's action therefore rests on the operator's own login on that connection, never on the product program's session (VEN-6).
- **The model.** Its output is untrusted text: it advises, an explanation follows a grammar, a tool answer follows a grammar built from the tools' schemas so it is parsed and never free text, no component lets it act on equipment, and only the chat template may write a control token (EXP-6, EXP-12, PIP-5, SEN-12, CTL-1, VEN-15, VEN-16).

## Who could attack

| ID | Adversary | What they can reach |
|---|---|---|
| A1 | Someone on the plant network with no account | Nothing of the engine: it opens no network port and makes no outbound connection. |
| A2 | An authenticated person with a low role | The local service's routes their role allows. |
| A3 | A program under another account on the same machine | The local service's socket or pipe, and any file the operating system lets that account read. |
| A4 | Whoever can change a file between the vendor's build machine and the site | Bundles and update packages in transit or on removable media. |
| A5 | Whoever writes text that reaches a prompt | Chat messages, alarm descriptions in a PLC, task summaries. |
| A6 | A SecurityAdmin acting against the site | The access store and the engine's settings. |
| A7 | Someone with the disk | Every file at rest. |
| A8 | The model itself | Its own output. |

Outside what the engine can stop, as specs/0002 and specs/0014 state: a hostile host process, code running under the engine's own account, an administrator of the machine, the kernel and raw disk access while the machine runs.

## Threats and controls

### Bundles and the supply chain (A4, A3)

| Threat | Control | IDs | Shown on |
|---|---|---|---|
| Tampering: a model or runtime bundle is changed or replaced | Two signatures (Ed25519 and ML-DSA-65) checked on import and again on every load; kinds checked against the anchor; stray files refused | WIN-7 to WIN-10, DEC-1 to DEC-7, GEN-1, GEN-2, PKG-1 to PKG-5 | macOS, Linux |
| Tampering between verification and load | Linux loads from a sealed in-memory copy; Windows loads through the pinned handle it verified; macOS reopens by path inside a private store | WIN-10, `anet-trust/spec/LoadIntegrity.tla` | macOS, Linux (Windows path written, not run) |
| Tampering with runtime libraries after loading | The loaded images are checked against the bundle's files | DEC-4 (Linux), DEC-5 (macOS) | macOS, Linux (Windows module check written, not run) |
| A GPU or NPU model runs the operating system's driver stack (the OpenCL loader and compute runtime, the Level Zero loader and NPU driver) beside the bundle | The drivers are outside the bundle and outside the image check of DEC-4 and DEC-5; they are trusted as the kernel is (specs/0002, decision 3), the device is a per-task site setting that is refused when absent and never substituted, and every load records device and precision | DEV-2, DEV-4, DEV-9 | macOS (refusal only; no GPU or NPU here) |
| A model converted wrongly, or from a source other than the vendor believes, is signed and shipped | Conversion runs only on the vendor's build machine (`tools/anet-convert-gguf`, `tools/anet-convert-decide`, `anet-convert`); llama.cpp's converter is fetched at the engine's pinned commit and refused on any per-file digest mismatch; the tokenizer, the next-token distributions or the outputs are compared with the source checkpoint before anything is signed; `provenance.json`, with the source revision, every file digest, every tool version and the parity figures, is a listed file of the signed bundle | CNV-1, CNV-4, CNV-5, CNV-7 to CNV-9 | macOS |
| Parsing attacks through crafted envelopes and manifests | Strict names and sizes; the envelope and manifest parser is fuzzed | `anet-trust/fuzz/fuzz_targets/envelope_and_manifest.rs` | macOS |
| Parsing attacks through crafted IR and ONNX files | OpenVINO's IR and ONNX readers are the only parsers of a decision entry and are fuzzed through the engine's own read call; the ONNX guard (`anet-onnx`, no dependency, fuzzed on its own) walks the file first and refuses it before the reader sees it when it is malformed or names external data | FMT-3, FMT-4, FMT-11; `anet-decide/fuzz`, `anet-onnx/fuzz` | macOS |
| Parsing attacks through crafted images or audio | Decoded in Rust by `anet-media` (`png`, `zune-jpeg`, `hound`), bounded in bytes before decoding and in pixels and seconds after, with the header checked before any pixel buffer is allocated; both decoders fuzzed (the JPEG decoder is pinned to the release candidate that fixes the panics the fuzz run found) | VIS-2, VIS-6; `anet-media/fuzz` | macOS |
| An ONNX file whose weights name an external location makes the reader open a file outside the bundle (measured 2026-11-08: from a memory buffer OpenVINO resolves the location against the working directory and reads the file there) | The guard refuses any tensor with external data before any OpenVINO code runs on the bytes, without opening a file | FMT-3 | macOS |
| A bundle signed by the site key passes for a vendor model of another role | Every anchor names the roles it may sign, checked on import and on every verification; the site anchor carries exactly `explanation` and `embedding`, and a vendor key file is trusted only for the roles given with it | SRV-23, VMT-1 | macOS (unit and store tests), Linux arm64 (a site-signed vision bundle refused at import) |

### The local service (A2, A3, A5)

| Threat | Control | IDs | Shown on |
|---|---|---|---|
| Spoofing a program | The peer's account comes from the kernel, optionally with its executable's hash; no password exists for a bound program | SRV-2, SRV-4, SRV-5 | macOS |
| Spoofing a person or stealing a token | Argon2id passwords with a pepper, uniform refusal, lockout; tokens bound to the connection that logged in | ACC-6 to ACC-9, SRV-6 | macOS |
| Elevation of privilege | Cedar policies checked before any engine work; security actions only for SecurityAdmin; programs never act on decisions | ACC-15 to ACC-19, ACC-17, SRV-8, SRV-22, MSG-1 | macOS |
| Smuggling options the runtime should not take | A field whitelist, bounds on every number, no caller-supplied grammar; tools are bounded in count, name, description and schema, and `response_format` is refused beside them | SRV-10, SRV-11, MSG-2, VEN-13, VEN-23 | macOS |
| A tool answer that is not a call: free text taken as a call, or arguments outside the tool's schema | The generation runs under a grammar built from the tool set, the answer is parsed as JSON and checked against the schema it came from, and tools are never passed to the template | VEN-14 to VEN-16 | macOS |
| Control tokens through tool text or embedding inputs | Tool definitions, calls and results render as message content under the control-token refusal; embedding inputs are tokenised with special parsing off, so no text produces a control token | VEN-19, VEN-24, CTL-1 | macOS |
| A program acting as an operator over the socket | `ActOnDecision` is forbidden to programs by a base policy no site can remove, so an action needs a person's own login on the connection | ACC-17, VEN-6, SRV-6 | macOS |
| Reaching the decision loop without a session or role | Every task route authenticates the connection, the pipeline checks `Decide`, `ReadExplanation` and `ActOnDecision` on the task, the records route checks `ReadDecisionRecords`, loads check `LoadModel`, settings `ChangeSettings` | VEN-3 to VEN-6, VEN-9, VEN-11, ACC-23 | macOS |
| An explanation or a case leaking through the service | Explanations are held in memory only, bounded in count and age; cases, explanations, tool text and vectors are never written to a log or a file | VEN-5, VEN-27 | macOS |
| Prompt injection that forges turns | A conversation whose text adds, removes or reorders a control token is refused on every path, with 400 from the service, tool text included | CTL-1 to CTL-3, MSG-5, VEN-19 | macOS (production model owed) |
| Denial of service | One engine budget for memory and threads, per-model and per-task queues, per-session limits, idle unloading with pinned explanation models, the idle scheduling class, a bound on embedding inputs and records per read | SRV-11, SRV-16 to SRV-18, CAP-1 to CAP-7, VEN-4, VEN-9, VEN-23, VEN-29 | macOS, Linux (service: macOS) |
| Someone on the plant network reaches the service, reads traffic or acts as a vendor's program | The network listener exists only when the site gives an address, a certificate chain and a key file that only the engine's account can read; it speaks TLS 1.3 only with the aws-lc-rs provider; a network peer has no operating-system identity, so no binding can name it and only a person who logs in over that connection acts, with the token bound to it; at most `max_network_connections` connections are held and a handshake must finish in 10 seconds; its opening is recorded with the certificate's digest and each refused handshake with the peer's address. rustls enters the build only under `anet-serve` | NET-1 to NET-6 | macOS |
| Information disclosure through logs | No prompt, answer, password or token in any log or error at any level | SRV-24, LOGH-1, LOGH-2, CTL-4, CTL-5 | macOS |
| Repudiation | Every login, refusal, session end, load, import and model change is recorded in the tamper-evident log | LOG-1 to LOG-14, SRV-7, REV-8 | macOS, Linux (service events: macOS) |
| Reaching the service from the network | No TCP listener and no HTTP client in the dependency tree | SRV-1, SRV-3 | macOS (named pipe and its DACL on Windows not run) |

### Engine state at rest (A3, A6, A7)

| Threat | Control | IDs | Shown on |
|---|---|---|---|
| Tampering with the security log | A hash chain with an evolving MAC key, append-only handles, one writer, fail-closed recording, verification against an initial key kept off the machine | LOG-1 to LOG-14 | macOS, Linux (LOG-5 and LOG-7 on Windows not run) |
| Tampering with the access store | Each file carries an HMAC tag under a key derived from the site key; owner and mode checks | ACC-20, ACC-21 | macOS (Windows DACL checks not run) |
| Reading records from a stolen disk | Records sealed with AES-256-GCM under day keys; operators only as pseudonyms; old days crypto-shredded | REC-1 to REC-9, ACC-22 | macOS, Linux |
| Reading or changing the store as another account | The store root must belong to the engine's account with no access for others | WIN-1 to WIN-6 (Windows), store checks on Unix | macOS, Linux |
| A SecurityAdmin hides their own changes | Every change to principals, roles, policies, keys and bindings is recorded in the log, whose verification needs the initial key kept off the machine | ACC-15 to ACC-21, REV-4 | macOS |

### The model and the plant (A5, A8)

| Threat | Control | IDs | Shown on |
|---|---|---|---|
| The model triggers an action on equipment | No component has a call that acts on equipment; the engine never connects to safety systems | PIP-5, SEN-12, AGENTS.md section 6 | By design and code review |
| A wrong answer is taken as an order | The operator decides; unsure cases go to a person with an explanation; every decision is recorded with its confidence | PIP-1 to PIP-5, EXP-1 to EXP-12, REC-1 | macOS, Linux |
| Explanations carry markup or instructions | Explanations are generated under a sentence grammar with a token cap | EXP-6, EXP-12 | macOS, Linux |
| An alarm flood hides the real alarm | Antinet ranks and explains and never hides or deletes an alarm | ALM-1 to ALM-8, AGENTS.md section 4 | macOS, Linux |

### The worker process (A5, A8)

These rows hold where the site chose the worker engine (`anet serve --worker`); the in-process engine is unchanged.

| Threat | Control | IDs | Shown on |
|---|---|---|---|
| A memory fault in llama.cpp, driven by a model file or a prompt, reaches the site's keys | The runtime is in a process that is given no key, session token or password, opens no file of the store, the access store, the log or the records, and receives a model only as sealed descriptors (Linux), pinned handles (Windows) or the verified path (macOS) | WRK-2, WRK-3, WRK-5 | macOS, Linux; WRK-2 and WRK-5 also on Windows |
| The runtime crashes or is killed and takes logins, the log and the decision loop with it | The service outlives its worker: the requests in flight are answered 503, the memory goes back to the budget, the exit is recorded with its status, and the next request starts a new worker that loads the model again | WRK-10 | macOS, Linux, Windows |
| A compromised worker feeds the service malformed data | A frame's length is checked before its payload is read, packets are bounded, messages refuse unknown fields, an answer no request waits for ends the worker, and the decoder is fuzzed | WRK-7 | macOS, Linux, Windows |
| A worker misreports what it loaded | The load record carries the digests the service verified; the device and projector the worker reports are recorded as reported and decide nothing; a worker that reserved more than the service planned is refused | WRK-4 | macOS, Linux, Windows |
| A wrong memory estimate takes memory from the vendor's software | Where the site delegated a cgroup the worker runs under the engine's budget with swap off, and on Windows in a job object; a worker over its cap is ended while the service stays up | WRK-12 | Linux in a container, Windows |
| A worker keeps running after its service is gone | The worker watches the service's process ID and creation stamp and exits within two seconds of its exit, and exits at once when its channel closes or nobody greets it | WRK-8, WRK-9, WRK-14 | macOS, Linux, Windows |
| Another program connects to the worker | The channel is inherited and has no name, and the worker listens on nothing | WRK-2 | macOS, Linux, Windows |
| The worker's compute threads take the CPU from the vendor's software on Windows | The worker is created in `IDLE_PRIORITY_CLASS`, so every thread it has, whoever creates it, has base priority 4 at most, under the vendor's normal (8) and below-normal (7) threads; the service reads the class back before the worker is told anything and records it in `worker_started` | specs/0029 PRI-1 to PRI-4 | Windows (not run) |
| A compromised worker raises its own priority class, which needs no privilege below realtime | The service reads the worker's class before every message it sends and on every packet it receives and ends a worker outside the idle class, recording the class; a worker that raises its class while it has nothing to answer runs raised until the next message or packet. The engine's account is given no `SeIncreaseBasePriorityPrivilege`, whose holder could raise any process it can write to realtime | specs/0029 PRI-6 to PRI-8 | Windows (not run) |
| A compromised worker reads the engine's files | Not stopped: the worker runs under the engine's account, so it can open what that account can. A sandbox is tracked in TODO.md | specs/0028, Risks | Not controlled |

### The vision tier behind the service (specs/0030, specs/0031)

`vision/` holds `anet-vision`, a C++ video and vision engine imported whole by specs/0030. It parses untrusted video, images and model files with large C and C++ libraries. Since specs/0031 it runs only as a worker of `anet serve --vision`: a child process started with one end of an unnamed socket pair as its standard input, no arguments, an environment of its data, install and library directories, `no_new_privs`, and a cgroup with `memory.max`, `memory.swap.max` 0 and `cpu.max`. It holds no key and no session; it sees each caller as a pseudonym and a kind. Since specs/0033 it runs without a development switch (VIS-10 withdrawn), but no anet release includes it until signed updates exist (VIS-11, specs/0036).

What a compromised worker can still do under the engine's account: read and write every file that account can, including the data of `anet-serve` beside its own, open outbound connections its own gate would refuse, since the gate runs in its address space (specs/0039 adds controls that hold against a compromised worker), read the stored credentials, since it holds the key that seals them, answer requests falsely, push false events, and spend its CPU and memory cap. What it cannot do: open a port another process can reach without its own listener showing in `/proc`, choose which caller may ask for what (the route table is the service's), learn a caller's name, password or token, gain privileges through a set-user-ID program, or slow the service, whose waits are bounded and whose event streams drop a reader that falls behind. Since specs/0032 it also cannot make a later start load a model it chose: it can change a stored bundle's files, since they belong to the same account, but the service verifies every active bundle before each start and keeps the worker down, recorded, when one fails, so such a change stops vision tasks rather than altering what they detect.

| Threat | Control | IDs | Shown on |
|---|---|---|---|
| An accidental install runs the imported service at a site | Its packages carry `development` in their names and no release includes them until signed updates, and the binary refuses to start unless its standard input is a socket, so it runs only as a worker of `anet serve --vision`; the development switch was withdrawn by specs/0033 once outbound connections and credentials were closed | VIS-11, VW-16, VEG-9 | Linux arm64 (RV1126B build) |
| Anyone on the plant network reaches the cameras' control panel | `anet-vision` starts no HTTP, WebSocket, discovery, GB28181 or media listener whatever its stored configuration says; the service starts neither SRS nor nginx; the only way in is `anet-serve`'s local socket | VW-6 | Linux arm64 |
| A caller without the right role changes cameras, tasks or the system, or reads the face and person libraries | Every route is in the service's own table with one of five actions, authorised before the worker hears of it; refusals and every permit but `ViewVision` are recorded; the libraries need `ManageVisionLibraries` even to read; camera reads that return stream URLs need `ManageCameras` | VW-7, VW-8, VW-14 | Linux arm64 |
| The imported `admin`/`admin` login or a message through the MQTT broker | The login is removed; the router admits only the service channel with a pseudonym and refuses HTTP and MQTT | VW-9, VW-10 | Linux arm64 |
| A path in a media request reaches another file | The service refuses absolute paths, `.` and `..`, empty components and other directories before asking; the worker opens each component without following links and serves regular files only | VW-14 | Linux arm64 |
| A worker's text breaks other callers' event streams | The service parses each event and writes it again as one line | VW-13 | macOS, Linux arm64 |
| The vision tier talks to the outside without the site knowing | Every outbound path of the worker passes one gate fed by the site's set, which is empty by default: MQTT, webhooks, the remote vision-language model, file-server uploads, picture downloads, network audio devices, ping and ONVIF discovery are each switched on by name by a ConfigureAdmin through `PUT /v1/vision/egress`, recorded with the sets before and after, and the worker restarts with the new set; cameras need no switch because a camera manager adds them, which is recorded. Each use is reported and recorded as `vision_egress` with the kind, the host and the count, at the first use and then at most once a minute; a report of a kind the site did not switch on ends the worker. Discovery probes only on the interface the site named | VEG-1 to VEG-5 | Linux arm64 |
| A copy of the vision data directory reveals camera, broker or model credentials | Camera stream URLs, managed resources, the MQTT password, remote model API keys and ONVIF passwords are stored only as AES-256-GCM under a key the service derives from the site key and hands to the worker at start, kept in memory only; a plain stored value is refused; reads answer passwords as `***` or empty, and a write that sends them back keeps the stored value | VEG-6 to VEG-8 | Linux arm64 |
| A copy of the vision data directory, a backup or another reader of it shows the people the cameras flagged, for as long as space allows | Alarm pictures, face pictures and clips are written sealed: 64 KiB chunks of AES-256-GCM under a media key the service derives from the site key and hands to the worker at start, each chunk bound to its position and the last one marked, so a changed, moved or truncated file fails to open; a clip is sealed when its recording ends and its plain temporary file removed. Alarms older than the site's records retention are deleted with their media every ten minutes. A compromised worker holds the key, as it holds the frames; library pictures and track metadata stay plain | VEV-1 to VEV-4 | Linux arm64 |
| A hung or flooded worker holds callers | Requests wait at most the site's bound and answer 504; the worker's fixed pool answers busy at once; the worker is restarted with a doubling delay | VW-5, VW-20 | Linux arm64 |
| Large files exhaust memory, or a slow caller or worker holds others | A file answer streams in pieces of at most `vision_piece_bytes` (1 MiB) under credit of `vision_stream_window` pieces (4), so a stream holds at most the window plus two pieces in the service (one waiting for the caller, one being written) and one piece in the worker; at most `vision_max_streams` (16) run at once and the next is 503, so the service's file buffers stay under about 96 MiB by default; a declared size above `vision_max_file_bytes` (4 GiB) is refused; a caller that stops reading slows only its own stream and is cancelled after `vision_stream_idle_seconds` (30), as is a worker that stops sending; a caller that leaves cancels its stream and the worker deletes a temporary export | VSA-1 to VSA-8 | Linux arm64 |
| A worker sends a file other than the one it read | The service counts every piece against the declared size and the credit granted and checks the SHA-256 at the end, holding the last piece back until it matches, so a caller never receives a whole body the worker changed; a piece without credit, beyond the size, a short end or another digest ends the worker as a protocol violation. A worker that streams falsely can still send a wrong file whose digest it computed itself, as it could any answer, and can hold its streams open up to the idle bound | VSA-2 | Linux arm64 |
| The engine changes the host: network, time, reboot, reset, restart schedule, watchdog, GPIO outputs | Refused at the routes with the reason and at the platform functions for every caller; the worker runs under the engine's account with no way to gain privileges | VW-15 | Linux arm64 |
| A changed or unsigned model file is loaded | Models reach the worker only as vision bundles signed by a vendor anchor for that role, imported with the signature checked before any file byte is accepted, made active by a ConfigureAdmin and recorded; every active bundle is verified again at each worker start and handed over as sealed in-memory copies, every file of a model of several files included (specs/0041), each found by name only among the files handed with its model, so a file changed on disk keeps the worker down instead of loading; the worker opens neither model directory, and every route that wrote a model or its configuration is refused with its code removed | VMT-1 to VMT-11, VMF-1 to VMF-5 | Linux arm64 (RV1126B build; the guard's descriptor path and the devices are owed, TODO.md) |
| A model built for another chip, or a model of one code silently replaced by another | The role names the code and the chip; import, activation and the start each refuse another chip, the worker checks the code and chip in `config.json` again, and the active set holds one bundle per role | VMT-2, VMT-4, VMT-7, VMT-9 | Linux arm64 |
| A vision model change nobody can account for | Each import names the importer; each activation records the caller and the digests, roles and versions before and after; each worker start records the bundles handed over; earlier versions stay in the store and a rollback is one request; each bundle carries the vendor's change report | VMT-5 to VMT-8, VMT-14 | Linux arm64 |
| Outbound connections (NTP, MQTT, webhooks, cameras, ping) and camera passwords stored as imported | Not controlled | specs/0033 | Not controlled |
| The worker reads the engine's files | Not controlled: it runs under the engine's account; its own account is recorded for specs/0033 | specs/0031, Design | Not controlled |
| Upgrades checked only by an MD5 in the file name | Refused until signed updates | VW-12, specs/0036 | Linux arm64 |
| A second model hides an alarm, or an alarm leaves no account of which model raised it and what the operator did | Reviews by a vision-language model, the visual reviewer and the Laya reviewer only advise: their verdicts stay on the alarm and no review removes an alarm or a target. Every alarm the worker pushes is recorded in `anet-records` with the SHA-256 of the event as received (reviews included), the bundles of its workflow checked against the set handed to the worker, its confidence and the worker's executable digest; operators confirm, dismiss or reassign it by its decision id under their pseudonym; a vision service does not open without records. A compromised worker can still report false alarms, but only against models it was handed | VDE-1 to VDE-7 | Linux arm64 |
| A changed third-party library or model enters the build | Every item is pinned by SHA-256 in `vision/third-party.lock`, fetched and checked before it is unpacked, and patched only by patches in the repository; Rust crates are checked against `Cargo.lock` | VIS-4 to VIS-6, VIS-15 | macOS (fetch); builds not yet run |

### The typed-decision runtime (specs/0046)

`typed/` holds `anet-typed`, a Rust runtime for decision models that answer typed questions, imported whole by specs/0046. Since specs/0047 the service serves its models from signed bundles through the runner, under the service's sessions, roles, queues and records (ways in 12 and 13). Its own daemon, its automatic start, the MCP server over HTTP and the self-update remain a development component: they refuse to run without `ANET_TYPED_DEVELOPMENT=1` (TYP-8), and nothing under `typed/` is in a release while the runner's build downloads ONNX Runtime (TYP-9, MVP item 4).

As imported, it pulls models by name from a registry and from Hugging Face, listens on `127.0.0.1:11435` without authentication unless a key is set, has no roles and no decision records, updates itself by downloading and running an install script, downloads ONNX Runtime at build time, and loads llama.cpp libraries staged from release archives. The follow-up specs in TODO.md put it behind `anet serve` with the service's login, roles, limits and records, replace pulls with signed bundles, and take its runtimes from the signed runtime packages.

| Threat | Control | IDs | Shown on |
|---|---|---|---|
| The imported runtime is started on a site and pulls models or serves without authentication | Every entry point that listens or reaches the network refuses without the development switch; nothing under `typed/` is built into a release | TYP-8, TYP-9 | macOS |
| A changed crate enters the build | `typed/Cargo.lock` pins every crate by checksum and the build runs with `--locked` | TYP-6 | macOS |
| A program or person decides, loads or imports beyond its roles | `Decide` and `ActOnDecision` on the task `typed:<name>`, `LoadModel` and `UnloadModel` on the engine, `ImportBundle` for imports; no program acts on a decision | TSV-5, TSV-7, TSV-10 | macOS |
| An unsigned or changed typed model is run | Only bundles of role `typed-decision` that verify under the anchors load; the entry is checked on import and on every load; the runner reads the verified files only | TSV-1, TSV-5, TSV-6 | macOS |
| A typed answer leaves no account | Every answer is recorded with its label, confidence, model digest and runner digest before the response, and a service without records refuses decisions | TSV-8, TSV-9 | macOS |
| Another local process reaches a typed model | The runner opens no listener; its channel has no name | TSV-6 | macOS |
| The runner runs an unsigned or substituted ONNX Runtime | The service's runner is built without ONNX Runtime and without a build-time download, loads only the library of a verified `typed-decision-runtime` bundle for this platform, and every decision records that bundle's digest | TRF-1, TRF-3 to TRF-5 | macOS; the sealed-copy load on Linux arm64 |
| A typed model takes more memory than the engine reserved for it | The runner reports its peak after every load and reply; a peak over the reservation stops the runner, is recorded as `typed_runner_over_budget` and refused; the operating-system caps hold where they exist | TRF-6 | macOS |

### The command-line tools (A3, A6)

| Threat | Control | IDs | Shown on |
|---|---|---|---|
| A password on the command line or in shell history | Passwords are read from the terminal with echo off, or from standard input, never from arguments | `anet-access` (specs/0014), REV-4 | macOS (echo-off console on Windows not run) |
| A site key file readable by others | The tools refuse a site key file that is not private | `anet-access/src/site_key.rs` (specs/0014) | macOS |
| Reading the log of a running engine around its access rules | A running engine exports its log only through `export_security_log` with a permit; `anet-audit` reads a stopped engine's files | ACC-23, specs/0003 | macOS, Linux |
| Setup writes into a folder another account controls, or over an existing site | `anet setup` refuses a home that holds anything or that fails the private-folder check, and checks every folder above a new home before creating it; each folder it creates is owner-only and the site key file is created new and owner-only | SET-3 | macOS (Windows ACLs on the Windows pass) |
| An initial key left on the machine, or a log no one can verify | `anet setup` prints both initial keys once, after every store is closed, and writes neither to a file; a failed setup removes everything it created, so no key is shown for a log that does not exist | SET-5, SET-6 | macOS |
| A records stream made without a trace | Creating the stream is recorded in the security log as `records_created` with its log id, retention and the SecurityAdmin's pseudonym | SET-7 | macOS |

## Gaps

Each gap is tracked where the right column says; none is hidden by this document.

| Gap | Effect | Tracked in |
|---|---|---|
| Nothing has run on Windows | Every Windows control above is unshown | TODO.md, "Windows pass over every spec" |
| The guarded loads and the service have not run on Linux | Specs 0014 to 0020 are shown on macOS only | TODO.md, "Linux run of the guarded model loads" |
| The site data key is not sealed in a TPM | A product that stores it beside the records voids their encryption | TODO.md, "Where the site data key lives" |
| No signed checkpoint or external witness of the log head | Truncating the log's tail is detected only against a head the customer kept | TODO.md, security log entry |
| No CI, no controlled build machine, no release process | Reviews, dependency audits, secret scanning and release signing are not automated or enforced | AGENTS.md section 1; TODO.md, release SBOM goals |
| No vulnerability matching against the SBOM | The 24-hour duty depends on someone noticing an advisory | TODO.md, "Vulnerability matching"; SECURITY.md |
| Fuzzing covers envelopes, manifests, GGUF headers, the ONNX guard and the IR and ONNX readers | `runtime.json`, access store files, the log parser and the service's request types are not fuzzed; the reader fuzz runs see crashes, hangs and leaks only, since no sanitizer sees inside the prebuilt runtime | TODO.md, threat model findings |
| `POST /v1/models/import` reads a path the caller chooses | A person allowed `ImportBundle` makes the engine read any file its account can read and sign it as a site model | TODO.md, threat model findings |
| Vendor public key files are read without a protection check | A writable key file lets another account add a trusted signer | TODO.md, threat model findings |
| No mutual TLS | The service is local only; a program on another machine cannot use it safely yet | TODO.md, "Mutual TLS between machines" |
| No site identity provider, second factor or dual approval | Passwords are the only factor for people | TODO.md, access control goals |
| No operating-system cap on the engine by default | The worker engine caps the language models under a delegated cgroup on Linux and a job object on Windows (WRK-12); the in-process engine and the decision models are bounded only by the engine's own refusals | TODO.md, "Operating-system enforcement of the budget" |
| The worker is opt-in and not sandboxed | A site that does not ask for it keeps the keys and the model runtime in one process; a worker that is compromised can still read the files of the engine's account | TODO.md, "A model worker in its own process" |
| The in-process engine's compute threads run at normal priority on Windows | They are OpenMP threads the vendor's own code may share, so the engine does not lower them; a site that needs inference kept below its software runs the worker engine (specs/0029) | specs/0029, Design; TODO.md, "Make the worker engine the default" |
| The vision tier is not yet fit for a site | `anet-vision` sits behind `anet-serve` (specs/0031), loads only signed, site-chosen models (specs/0032) and opens only the outbound connections a site switched on with its credentials sealed (specs/0033), but it runs under the engine's account with its gate in its own address space, host changes are refused, and it is kept out of releases until signed updates | specs/0035, specs/0036, specs/0039; TODO.md, "Vision tier" |
| The development daemon still pulls over the network | The service's typed path is signed end to end (specs/0047, specs/0048); the imported daemon, its pulls and its self-update stay behind the development switch and out of the service's runner build | TODO.md, "MVP" |
| The model-protection guard's descriptor path | Whether the closed guard opens a `/proc/self/fd` path is unverified, and its Sophon certificate path differs from the engine's | TODO.md, "Vision tier" |
| A hostile host process | In-process guards cannot stop the product they run in | specs/0014, Risks |
| The production explanation model is not chosen | The control-token refusal and the single BOS are shown on the test model only | TODO.md, "Special-token text in message content" |
| `AGENTS.md` is not tracked | The project's rules are not in the repository | TODO.md, "Decisions needed" |

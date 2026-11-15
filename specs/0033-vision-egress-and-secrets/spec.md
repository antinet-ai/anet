# 0033 Vision egress and secrets

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The third part of the vision security floor named in specs/0031, Scope item 2: every outbound connection of `anet-vision` off by default, switched on by the site and recorded on use; camera, broker and model credentials encrypted at rest under a key derived from the site key and never returned by a read; ONVIF discovery only on the interface the site named; the development switch of specs/0030 VIS-10 withdrawn. AGENTS.md section 2 (no outbound connection by default, every use logged; encrypt stored records), section 7 (data stays on owned infrastructure), EU CRA Annex I (limit external interfaces, protect stored data by encryption) |
| Affects | `anet-trust` (`access/sessions.rs` the egress set and discovery interface; `security_log.rs` two event kinds); `anet-serve` (`vision/protocol.rs` hello fields and an `egress` message; `vision/supervisor.rs` the derived key, the egress record, restart on change; `api/vision.rs` and `api/mod.rs` `GET`/`PUT /v1/vision/egress`; `anet` CLI `vision egress`); `vision/src` (`util/Egress` and `util/SecretBox`; each outbound client's choke point; the camera, management, MQTT and task stores; three read answers; `app/main.cc`); tests in both; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-15 |

## Problem and outcome

A camera engine on a factory network is the device most likely to talk to the outside without anyone asking. The imported engine does so by default: a fresh install connects to an MQTT broker in IoT mode with no switch, pushes alarm pictures to a webhook, uploads clips to a file server, fetches pictures from any URL a caller names, sends frames to a remote vision-language model with an API key, pings hosts, probes cameras every five seconds and sends ONVIF multicast probes; and it stores camera passwords inside stream URLs, the broker password and the model API key in plain JSON, and returns them to API readers. Specs/0031 kept the tier behind a development switch for exactly this reason.

The outcome: a fresh `anet serve --vision` makes no connection off the machine except to the cameras the site added, each use of any outbound path is counted in the security log, a ConfigureAdmin switches each other kind on by name and the switch is recorded, and no stored file of the engine holds a credential in the clear or hands one back through the API. With model trust (specs/0032) this completes the floor, and the worker runs without the development switch.

## Intent

Put one gate in front of every outbound path of the worker, fed by a site-chosen set the service hands over at start and reporting each use to the service's log; encrypt the stored credentials with a key the service derives from the site key and hands over at start; redact them from read answers.

## Context

Each fact says whether it was read from source, read from our code, cited or decided. All were checked on 2026-11-15.

- Read from source (a full map of `vision/src`): the outbound paths and their narrowest choke points are MQTT `MqttLifecycleServiceImpl::Connect`, which in IoT mode connects with no enable check; the alarm webhook `AlarmPushServiceImpl::Submit`; the remote model `OpenAiVlmClient::Generate`; the file-server upload `FileServiceImpl::UploadFile`; the picture download `FileServiceImpl::DownloadFile`, which takes any absolute http(s) URL from a caller; network audio devices `AudioServiceImpl::HttpSubmit` and `CheckAudioDeviceAlive`; ping `INetworkConfig::ProbeNetworkQuality` and `IsIpAccessible`; ONVIF WS-Discovery `onvif::Discover`; and the camera paths (stream pulls in `media::VideoDemuxer::OpenStream`, ONVIF SOAP `onvif::Client::Call`, reachability probes `CameraServiceImpl::ProbeCameraOnlineStatusNow`, every five seconds per stopped channel). NTP is already off (`StartNtpTimer` gated by `kHostChangesAllowed`), and GB28181, the engine's own discovery responder and RTMP live view are dormant or refused since specs/0031.
- Read from source: camera credentials sit in stream URLs (`rtsp://user:pass@...`) in `<cfg>/camera/cameraList.json` in the clear and are returned by `Camera/Page`; managed resources keep whole camera requests, passwords included, in `<cfg>/management/state.sqlite` in the clear; the MQTT `passwd` is in `<cfg>/devSystemParam.json` in the clear and returned by `System/QueryMqttAdapterParam`; a remote model `api_key` is in each task's `param.json` in the clear and returned by `Task/QueryParam`. ONVIF passwords are AES-GCM encrypted with a key kept in a file beside them (`<cfg>/onvif/key`), which protects nothing against a reader of that directory.
- Read from source: `util/CipherUtil` already has AES-GCM, and the hello reaches the worker before `SwDeviceInit` starts any service, so values handed in it are in place before every outbound path.
- Read from our code: `SiteKey::derive_bytes(info)` gives 32 bytes by HKDF-SHA256 from the site key; the service already derives other keys this way.
- Read from our code: the empty `<install>/resource/models` found in specs/0038 is left by `the_real_worker_loads_only_the_bundles_it_is_handed`, which plants a model directory there and removes only the model directory, not by the worker.
- Cited: the EU Cyber Resilience Act, Annex I, asks products to limit attack surfaces including external interfaces and to protect the confidentiality of stored data, for example by encryption at rest ([Regulation (EU) 2024/2847 guide](https://www.cyberresilienceact.eu/the-cyber-resilience-act-annex-eu/)); IEC 62443-4-2 CR 1.5 asks that authenticators be protected while stored ([CIP assessment of FR 1](https://2025-cip.readthedocs.io/en/latest/iec-62443-assessment/iec-62443-4-2/iec-62443-4-2-fr-1.html)).
- Decided: host changes (network, time and NTP, reboot, reset, scheduled restart, run mode, watchdog, GPIO outputs) stay refused, which is the safe state, and the privileged helper that brings them back moves to specs/0039 with the separate account for the worker, because it adds a root process and is a feature, not part of keeping data in.

## Scope

In: the egress gate and its kinds; the site's set, its route and CLI, and its records; recording each use; the discovery interface; the key handed to the worker; encryption of camera URLs, managed resources, the MQTT password, model API keys and ONVIF secrets; redaction in three read answers; withdrawing VIS-10; the install-directory finding (a test fix); tests; threat model.

Out: host changes and the helper (specs/0039); TLS to cameras and to remote services (each kind is off by default, and a site that switches one on chooses its endpoint); FFmpeg's protocol list (camera URLs are written only by `ManageCameras`, which is recorded); VIS-11, which keeps the tier out of releases until signed updates (specs/0036).

## Requirements

| ID | Requirement |
|---|---|
| VEG-1 | `ServeSettings` SHALL hold `vision_egress`, a set of kinds from `mqtt`, `webhook`, `remote_model`, `file_server`, `image_download`, `audio_devices`, `ping` and `onvif_discovery`, empty by default, and `vision_discovery_interface`, none by default. `PUT /v1/settings` SHALL refuse a change to either. |
| VEG-2 | `GET /v1/vision/egress` SHALL answer the set and the interface to a session with `ManageVisionSystem`; `PUT /v1/vision/egress` SHALL change them for a ConfigureAdmin only, record `vision_egress_changed` with the caller and the sets before and after, and restart the worker. The CLI SHALL offer `anet vision egress`, `anet vision egress set <kind>...` and `anet vision egress interface <name>|none`. |
| VEG-3 | The service SHALL hand the set and the interface to the worker in the hello. Each outbound path of the worker SHALL pass one gate before it resolves a name or opens a socket, and the gate SHALL refuse a kind not in the set, logged once per kind and minute in the worker's log and answered to an API caller with an error naming the kind. Camera paths (stream pulls, ONVIF calls, reachability probes) SHALL pass the gate as kind `camera`, always allowed, since a camera is switched on by adding it. |
| VEG-4 | The gate SHALL report each use to the service as an `egress` message with the kind, the destination host and the uses since its last report, at the first use of a kind and host and then at most once a minute while uses continue; the service SHALL record each as `vision_egress` with those fields. |
| VEG-5 | ONVIF discovery SHALL run only when `onvif_discovery` is in the set and an interface is named, and SHALL send its probe only on that interface. |
| VEG-6 | The service SHALL derive a 32-byte key from the site key with the label `anet-vision secrets v1` and hand it to the worker in the hello. The worker SHALL keep it in memory only. |
| VEG-7 | The worker SHALL store each camera stream URL, each managed resource and operation body, the MQTT password, each remote model API key and the ONVIF secrets only as AES-256-GCM ciphertext under that key, with a fresh nonce per write, and SHALL refuse to load a stored value of these kinds that is not in that form. The ONVIF key file SHALL no longer be read or written. |
| VEG-8 | `Camera/Page` and every answer carrying a stream URL SHALL replace the password in its user information with `***`; `System/QueryMqttAdapterParam` SHALL answer the password as empty; `Task/QueryParam` SHALL answer each API key as empty. A write that carries the redacted or empty value SHALL keep the stored one. |
| VEG-9 | `anet-vision` SHALL start without `ANET_VISION_DEVELOPMENT`, and the service SHALL no longer pass it; specs/0030 VIS-10 is withdrawn and VIS-11 stays in force until specs/0036. The host-change refusal SHALL name specs/0039. |
| VEG-10 | The real-worker test that plants a model directory in the install tree SHALL remove all it made, so the real-worker tests pass in either order. |
| VEG-11 | `security/threat-model.md` SHALL state the egress controls, what is stored encrypted and under which key, and what a compromised worker can still do. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| VEG-1 | Settings tests: defaults, an unknown kind refused, `PUT /v1/settings` refusing a change. | Run 2026-11-15: `vision_bound_tests` checks the empty defaults, refuses a kind given twice, a malformed or 16-byte interface name and an unknown kind; in Linux `PUT /v1/settings` changing `vision_egress` is 400 `vision_egress_refused`. |
| VEG-2 | Linux service test: read and change the set as ConfigureAdmin, refused to an Engineer, the event recorded, the worker restarted with the new set. | Run 2026-11-15 in Linux, `outbound_connections_are_chosen_by_the_site_and_recorded`: `GET /v1/vision/egress` answers the empty set; an Engineer's `PUT` is 403, an unknown kind 400; a ConfigureAdmin's change is recorded as `vision_egress_changed` with `[mqtt,onvif_discovery] interface eth0` after, and the restarted worker's hello carries the new set. The CLI command type-checks and passes clippy; it was not run against a service. |
| VEG-3 | Catch2: each choke point refuses with an empty set and passes with its kind; a camera pull passes with an empty set. | Run 2026-11-15: Catch2 `Outbound kinds pass the gate only when the site switched them on` (MQTT and picture download refused, webhook and camera pass); the audio, picture download and MQTT tests now pass only with their kind switched on, and the audio health check sends nothing with it off; the four routes whose only work is outbound answer with the kind's refusal (`ApiRouter` suite). A picture task with an `imageUrl` answers its existing download failure, not the refusal text. |
| VEG-4 | Catch2: reports at the first use and once a minute with the count; Linux: a stub `egress` message recorded as `vision_egress`. | Run 2026-11-15: Catch2 `Uses are reported at the first use and then counted per interval` (one report of 1, then 4 after the interval, none when nothing is pending); in Linux a stub `egress` report of `mqtt` to `192.0.2.7` with 3 uses is recorded as `vision_egress`, and one of `webhook`, which the site did not switch on, ends the worker with `did not switch on` recorded. |
| VEG-5 | Catch2: discovery refused without the kind or without an interface. | Run 2026-11-15: Catch2 `ONVIF discovery needs its kind and a named interface`: refused without the kind or without an interface, and with both it probes only the named interface (an interface that does not exist leaves none). |
| VEG-6 | The real worker started by the service: the key reaches it and appears in no file of the data or install directory. | Run 2026-11-15 in Linux: the stub sees a 64-character hex key in the hello; after `the_real_worker_listens_on_nothing_and_refuses_what_waits` runs the real worker, no file in its data or install directory holds the derived key as bytes or hex. |
| VEG-7 | Catch2: each store written holds no plain secret and reads back; a plain stored value is refused. | Run 2026-11-15: Catch2 `Credentials are sealed at rest and refused when stored plain`: sealing is randomised and opens back, a tampered or plain value is refused, a stored camera and MQTT setting hold no plain password and a plain one fails to load. Task API keys, the management journal and ONVIF secrets use the same calls; ONVIF's key file is gone, and the ONVIF, camera, management and task suites pass with them sealed. |
| VEG-8 | Catch2: each read answer redacted; a write with the redacted value keeps the stored one. | Run 2026-11-15: Catch2 `Reads redact stream passwords and API keys` (user information password replaced by `***`, URLs without one unchanged, `api_key` and `openai.api_key` recognised); `Camera/Page`, the task overview stream URL, `QueryMqttAdapterParam` and `Task/QueryParam` call these, and a camera update, MQTT write or task parameter written back redacted or empty keeps the stored value. |
| VEG-9 | The worker starts without the switch; the refusal text read back. | Run 2026-11-15 in Linux: the real worker starts from `anet serve --vision` with no `ANET_VISION_DEVELOPMENT` in the service or the test, and the environment test finds only the data, install and library variables; host refusals name specs/0039 (`test_api_router`, `test_platform_refusals`, the real-worker test). |
| VEG-10 | Linux: the two real-worker tests pass in either order and the install tree is unchanged after a run. | Run 2026-11-15 in Linux: both real-worker tests pass in one run, and the install tree holds no `resource/models` afterwards. |
| VEG-11 | The threat model's diff. | Done 2026-11-15: `security/threat-model.md` gains the egress and stored-credential rows, says what a compromised worker can still do with the gate and the key in its own process, and updates the install and gap rows. |

## Design

**Gate.** `util/Egress` holds the set, the interface and a report sink installed after the channel attaches. `egress::Permit(kind, host)` returns false for a kind outside the set and otherwise counts the use and calls the sink when the minute for that kind and host has passed. Each choke point of Context calls it once; the paths that answer an API caller turn a refusal into the caller's error. The sink sends an unsolicited `egress {kind, host, uses}` packet, so reporting never waits on the service.

**Why a count per minute.** A camera's probe runs every five seconds; recording each would put 17,000 events a day per camera in the log. Counting per kind, host and minute keeps every use accounted for and the log readable.

**Secrets.** `util/SecretBox` encrypts and decrypts a string under the handed key with the existing AES-GCM helper, storing `anet-secret:v1:` and base64 of nonce, ciphertext and tag. The four stores call it at their load and save; the redaction is one function for stream URLs and plain clearing for the other two. A site key change (a new site) makes old ciphertext unreadable, which is refused rather than read as empty.

**Why the worker keeps the ciphertext.** The worker needs the plain credentials to open streams, so a compromised worker holds them whichever process stores them; what encryption at rest protects against is a copy of the data directory, a backup or another reader of the files. Keeping the ciphertext where it is changes four load and save functions instead of moving camera configuration into the service.

**Alternatives considered.**
- *Hold the credentials in `anet-serve` and hand them per connection.* Rejected for now: the worker holds them in memory anyway, and the protocol and camera code would grow for no gain against a compromised worker.
- *Record every use.* Rejected: the log would be dominated by probes (above).
- *Block egress with a network namespace or firewall rules.* Stronger against a compromised worker, but it needs privileges the engine does not hold; recorded for specs/0039 with the helper and the worker's own account.

**Trade-offs.** A site that wants MQTT or webhooks has to switch them on, and every switch restarts the worker. A redacted read means a camera edit has to leave the password out or give it again.

**Reversible later.** The kinds and the report interval are small edits; the set is configuration.

## Risks and open questions

1. **A compromised worker ignores the gate.** It runs the gate in its own address space, so the gate controls the imported code, not an attacker who controls the process; the threat model says so, and specs/0039 adds the account and network controls that hold against one.
2. **Secrets in logs.** Stream URLs are already masked in logs (`RedactRtspUrl`); the gate logs hosts, not URLs.

## Status log

- 2026-11-15: Drafted and approved by Ibrahim Rayamah by delegation ("I give you permission to write, approve, implement, move on to next"). Decided under that delegation, as the strictest option verifiable here: egress kinds off by default with cameras always allowed and recorded; uses counted per kind, host and minute; secrets encrypted where they are stored under a key from the site key; host changes and the privileged helper moved to specs/0039 with the worker's own account, since refusing host changes is the safe state and the helper is a feature; VIS-11 kept until specs/0036.
- 2026-11-15: Implemented. Settled while building, within the approval: the finding of specs/0038 was a test leaving its plant behind, not the worker writing into its install tree, so VEG-10 became a test fix; empty stored values mean "none" and stay plain, every other stored credential must be sealed; the four routes whose only work is outbound answer the kind's refusal, and other paths answer their existing failure. Checks run: macOS `cargo test -p anet-trust -p anet-serve --lib` and clippy with `-D warnings` on `anet-serve`, `anet-trust` and `anet-cli`; Linux arm64 all 16 stub and real-worker tests of `tests/vision.rs` (the never-ready test, which takes two minutes, skipped) and clippy; Catch2 in the native arm64 container: the full suite has 1,524 cases with the same 8 accelerator and fixture failures as before once three tests switch their kind on, and the egress, secrets, channel, router, platform, audio, file and MQTT tests pass after formatting. The Python suites were not run; this spec changes only one Python docstring.

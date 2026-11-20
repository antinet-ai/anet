# 0044 Vision GB28181 and the discovery responder

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The last part of the specs/0031 Scope item "the console, live view and GB28181 through `anet-serve` over TLS, and the discovery responder as a site choice", after specs/0035, 0042 and 0043. AGENTS.md section 2 (open only the local ports that are needed and only when the site switches them on; log security events; encrypt stored records), section 7 (keep what is sent to the network to what is needed) |
| Affects | `anet-trust` (`access/sessions.rs`: the listener settings; `security_log.rs`: an event kind); `anet-serve` (`api/vision_listeners.rs`: `GET` and `PUT /v1/vision/listeners`; `vision/protocol.rs` and `vision/supervisor.rs`: the hello); `anet-cli` (`anet vision listeners`); `vision/src` (`service/gb28181`: listeners from the hello, an RTP and PS receiver in place of the removed media server, sealed settings, SIP counted as camera connections; `media`: a demuxer for `gb28181://`; `service/network`: the responder from the hello; `api`: the route no longer refused); `vision/web` (the GB28181 dialog); `vision/cmake/mp4v2.cmake` (the build type given, so the worker this spec is tested with builds natively on arm64); `vision/cmake/srs.cmake` and the SRS patches and their tests (removed); tests; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-20 ("finish the rest") |

## Problem and outcome

Many Chinese-market cameras and NVRs, and the sites that run them, connect video by GB28181: the camera registers to a platform over SIP and sends its picture as RTP when invited. The imported worker has such a platform, but it was refused since specs/0031: it bound its SIP port on every address whenever its own setting said so, and it took the video through the SRS media server that specs/0031 removed. A box on a GB28181 site therefore cannot see those cameras at all. The vendor's search tool likewise finds boxes by a multicast probe that the worker no longer answers.

The outcome: a site that names a SIP address and a media address gets GB28181 cameras registering to the box and decoded like any other camera, with no media server and no port open until it asks; a site that names an interface gets the probe answered on that interface only. Both are recorded site choices, off by default.

## Intent

Make GB28181 and the discovery responder listeners that only the site opens, through a recorded service setting handed to the worker in its hello, and replace the media server with a receiver inside the worker.

## Context

Checked on 2026-11-20.

- Read from source: `service/gb28181` (about 2,400 lines) is a SIP platform with no third-party SIP library: REGISTER with digest authentication against devices the site added, Catalog, Keepalive, INVITE, BYE. It binds TCP and UDP on `INADDR_ANY:sipPort` (5060 by default) when its stored `enabled` flag is true, and the console sets both.
- Read from source: for each INVITE it asks SRS (`http://127.0.0.1:1985/gb/v1/publish/`) for a media port and SSRC, offers that port in its SDP, relays UDP RTP into SRS over loopback TCP (`GbUdpMediaBridge`), and the decoder pulls the result back as `rtmp://127.0.0.1:1936/live/<id>`. Nothing of SRS is left in the worker since specs/0031.
- Read from source: device passwords are kept as digest HA1 values in `settings.json`, encrypted under a random key stored in a file beside it, so anyone who reads the folder reads the passwords' equivalents. Since specs/0033 the worker seals credentials with `util::secrets` under a key derived from the site key that only the hello carries.
- Read from source: the responder (`service/network/impl/DeviceDiscovery*`, about 550 lines) joins 239.255.0.0:46000 and answers a JSON `probe` with every network card (name, address, mask, gateway, DHCP), the device model, software version and serial number; it is built but never started.
- Read from source: the camera demuxer picks a strategy by URL scheme (`media/VideoDemuxer.cc`); the prebuilt FFmpeg 4.4 for aarch64 and x86-64 holds the MPEG-PS demuxer (`ff_mpegps_demuxer`).
- Cited: GB/T 28181-2016 carries video as MPEG-PS in RTP (payload type 96), over UDP or over TCP with each packet preceded by a two-byte length (RFC 4571); the SSRC in the SDP's `y=` line names the stream.

## Scope

In: the listener setting and its route and command; the hello field; the SIP platform on the named address; the RTP receiver over UDP and passive TCP; the `gb28181://` demuxer; sealed GB28181 settings; the responder on one interface; the console dialog; the records.

Out: GB28181 audio and talkback (the SRS audio path is gone and nothing replaces it); active TCP media, where the platform connects to the camera; the box registering upward to another platform; the responder's commands other than `probe` (network and identity changes are host changes, specs/0039); IPv6 for both listeners.

## Requirements

| ID | Requirement |
|---|---|
| GBR-1 | `GET /v1/vision/listeners` and `PUT /v1/vision/listeners` with `ManageVisionSystem` SHALL read and set `{gb28181: {sip_address, media_address} or null, responder_interface: name or null}`; both are null by default. A `PUT` SHALL refuse an address that is not `IPv4:port` with a port from 1024 to 65535 or whose IP is `0.0.0.0`, equal SIP and media addresses, and an interface name that is not 1 to 15 letters, digits, `.`, `_` or `-`; it SHALL record a `vision_listeners_changed` security event with the person and the values before and after, and restart the worker. The general settings route SHALL refuse a change to these values. `anet vision listeners` SHALL read them and `anet vision listeners gb28181 <sip> <media>`, `gb28181 off`, `responder <interface>` and `responder off` SHALL set them. |
| GBR-2 | The hello SHALL carry `listeners` with these values. The worker SHALL open SIP on TCP and UDP at `sip_address` and media on TCP and UDP at `media_address` only when `gb28181` is given, and SHALL open no other listening socket for GB28181; with `null` it SHALL open none and the route SHALL answer that GB28181 is not switched on. The console's `enabled` and `sipPort` fields SHALL no longer open or move a port: the dialog's answer reports the addresses from the hello. |
| GBR-3 | The SDP offer SHALL name the media address. Media SHALL be accepted only for a stream the platform invited: over UDP from the inviting device's address with the stream's SSRC; over TCP from a connection from that address whose first RFC 4571 packet carries the stream's SSRC, at most one connection per stream; anything else is dropped and its TCP connection closed. RTP SHALL be reordered within the existing window and its PS payload passed in order to that stream's queue. |
| GBR-4 | A camera with a `gb28181://<20-digit id>` URL SHALL be decoded from its stream's queue with FFmpeg's MPEG-PS demuxer through a custom read in the worker; no loopback port, HTTP call or media server SHALL be involved. |
| GBR-5 | IF a stream's queue holds more than 4 MiB unread, THEN the stream SHALL be ended with BYE and invited again, rather than drop bytes within it; a read SHALL wait at most the camera's pull timeout and then fail as a stalled source; a stream SHALL be ended with BYE when its last reader has gone for 30 seconds. |
| GBR-6 | GB28181 settings, device passwords' HA1 values included, SHALL be stored sealed with `util::secrets`; no key file SHALL be written beside them, and a store sealed otherwise SHALL be refused with an error naming the file. |
| GBR-7 | Every SIP request the platform sends to a device SHALL go only to the address that device registered from, and SHALL count as a camera connection with `util::egress::Permit(kCamera, ip)`. |
| GBR-8 | With `responder_interface` given, the responder SHALL bind UDP 46000, join 239.255.0.0 on that interface only and answer only `probe`, with that interface's name and address, the device model and the software version, at most one answer per sender per second and 20 per second in all; every other command SHALL be ignored. With `null` it SHALL not start. |
| GBR-9 | The console's GB28181 dialog SHALL show the addresses from the answer, offer no port or enable field, and show the service's message when GB28181 is not switched on. |
| GBR-10 | `security/threat-model.md` SHALL describe both listeners, their bounds and their records. |
| GBR-11 | On a Linux build machine, mp4v2's `configure` SHALL be given the build type from the host CMake runs on, so the worker builds on an arm64 machine as well as under emulation. |
| GBR-12 | The worker's build SHALL no longer build or install the SRS media server, its GB28181 patches or their tests, since nothing runs it. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| GBR-1 | `anet-serve` tests of the route: default nulls, each refusal, the record, the restart, the general route's refusal; `anet-cli` parse tests. | Run on Linux arm64 container (`anet-linux-build`, privileged, own cgroup), 2026-11-21: `listeners_are_opened_only_by_the_site_and_recorded` passed: nulls by default, 403 for an engineer, each refusal (0.0.0.0, equal addresses, a port below 1024, a name with `;`, an unknown field) answers 400 and records nothing, one change records `vision_listeners_changed` with before and after and restarts the worker, and the settings route refuses the fields (`vision_listeners_refused`). `anet-cli` unit tests 23 passed on Linux, with the `vision listeners` parse test. |
| GBR-2 | Linux stub test: the hello's `listeners` field; real-worker test: with nothing named it listens on nothing; with addresses named it listens on exactly those four sockets. Catch2: with no addresses the route answers the refusal. | Same run: the stub sees the hello's `listeners`; `the_real_worker_listens_on_nothing_and_refuses_what_waits` passed: with nothing named the worker holds no listening socket, and once 127.0.0.1:15060 and 127.0.0.1:19000 are named the restarted worker holds exactly four, TCP and UDP on each. Catch2 "Managed GB opens nothing unless the site named its addresses, and reports a port it cannot take" and the route refusal in `[ApiRouter]` passed. |
| GBR-3 | Catch2: UDP from another address, a wrong SSRC, and a second TCP connection are dropped; out-of-order RTP arrives in order. | Run on the native arm64 RV1126B build (`anet-vision-native-arm64`), 2026-11-21: "GB media over UDP is taken only from the inviting address with its SSRC, in order" and "GB media over TCP takes one connection per stream from the inviting address" passed, three runs in a row. Found and fixed here: the receiver checked arrivals against a lease snapshot taken before it waited, so a camera connecting within a millisecond of its invitation was turned away, and a packet read against an old snapshot could reach a stream after `Forget`; the snapshot is now taken after the wait and delivery checks the lease under its lock. |
| GBR-4 | Catch2: a PS stream fed through the receiver is opened by the `gb28181://` demuxer and yields H.264 packets with keyframes. | Same run: "A PS stream fed through the receiver's queue is demuxed as H.264" passed. |
| GBR-5 | Catch2: a full queue ends the stream with BYE; a read with nothing arriving fails after the timeout. | Same run: "A PS stream ends whole when its reader falls behind", "Managed GB ends a stream whose reader falls behind and invites it again" (BYE, then a new INVITE) and "Opening a GB28181 camera with no media fails after the pull timeout" passed. |
| GBR-6 | Catch2: the stored file opens only under the hello's key, holds no HA1 in clear, and no key file exists; an old-format store is refused. | Same run: "GB settings are sealed under the site-derived key with no key file beside them" passed. |
| GBR-7 | Catch2: a request to a device goes to its registered address and is counted as a camera use. | Same run: "Managed GB challenges registration then catalogs and invites a distinct video channel" passed over TCP and UDP media, with the INVITE sent to the registered address and reported as a `camera` use of 127.0.0.1. |
| GBR-8 | Catch2: a probe on the named interface is answered with only the listed fields; other commands and a second probe within a second are not answered. | Same run: "only a probe is answered, at a bounded rate" and "the probe answer names only the interface, model and version" passed with the rest of `[device-discovery]`. |
| GBR-9 | `npm test` with the dialog check. | Run 2026-11-20 on macOS: `npm test` 79 of 79, with `gb28181_dialog_check`; `npm run build` and the locale check passed. |
| GBR-10 | The threat model's diff. | The threat model's rows for 0044 and attack surface 21, committed in a0e8dfc. |
| GBR-11 | A clean native arm64 build of the RV1126B worker and its tests. | Built on the native arm64 RV1126B build (`anet-vision-native-arm64`), 2026-11-21: the third-party tree from clean (mp4v2 configured with `--build`), then the worker, the console and the Catch2 suite. |
| GBR-12 | The install tree of a clean build holds no `srs` binary or `srs_conf`. | Same build: `build_rknn/install/bin` holds `anet-vision`, `nginx_conf` and `version.txt`; no `srs` and no `srs_conf`. |

## Design

**The site opens the ports, the worker holds them.** The listener values live with the egress set in the service's settings, change only through their own recorded route, and reach the worker in the hello, as the egress set does (specs/0033). The worker keeps its own SIP code, which already parses and authenticates, so nothing GB28181-specific enters the Rust service. Naming one IP rather than all addresses keeps the ports off interfaces the site did not mean, and lets the SDP name the address cameras must reach.

**A receiver instead of a media server.** The platform already reorders RTP; what SRS added was the PS demultiplexing and a URL for the decoder. The receiver keeps a bounded queue per invited stream, and the decoder reads it through an FFmpeg custom read with the MPEG-PS demuxer FFmpeg already ships, so the picture never leaves the process.

**Ending instead of dropping.** As in specs/0043, losing bytes inside a PS stream corrupts the picture until the next keyframe at best, so a stream that falls behind is ended and invited again.

**The responder tells only what finding a box needs.** A probe from anyone on the LAN gets the interface it arrived on, the model and the version, not every card, gateway or serial number; its configuration commands stay off because they are host changes.

**Alternatives considered.** *The service binds the ports and passes the sockets to the worker.* It moves no trust (the worker could bind on its own either way) and adds descriptor passing to the channel; rejected. *Keep a media server.* A second network service with its own ports and HTTP API; rejected by specs/0031. *Port the SIP code into Rust.* A rewrite of working code with no security gain at this boundary; rejected.

**Trade-offs.** Audio and talkback are lost until a later spec; active TCP media, which some NVRs require, is not offered. Reversible: both add to the receiver without changing the setting.

## Risks and open questions

1. **What is left of the standalone runtime.** The imported scripts that started nginx, SRS and the worker by themselves (`run_start.sh`, `runtime_supervisor.py`, `stop.sh`, the Docker health check, the `srs.conf` template) are no longer how the worker runs since specs/0031, and SRS's source stays in `third-party.lock` because the FFmpeg licence file is read from it. Both are recorded in TODO.md for the next spec rather than widened into this one.
2. **Real devices.** No GB28181 camera or NVR is available here; the protocol is tested against recorded messages and a synthetic PS stream, and a real device check is owed (TODO.md, on-device checks).

## Status log

- 2026-11-20: Drafted and approved by Ibrahim Rayamah by delegation ("finish the rest"). Decided under that delegation, as the strictest option verifiable here: one named IPv4 address per listener rather than all addresses; passive media only, from the inviting device's address and SSRC; a stream that falls behind is ended rather than trimmed; the responder answers the probe only, with the minimum fields, rate-limited; settings sealed under the site-derived key.
- 2026-11-20: Amended under the same delegation before any code was committed: the `listeners` field is named `responder_interface` beside the ONVIF `discovery_interface` it would otherwise be confused with, and GBR-12 removes the SRS build, since it is the media server GB28181 no longer needs and nothing else starts.
- 2026-11-21: Implemented. Evidence as above. Owed on hardware, in TODO.md: a real GB28181 camera and NVR on a board, and fuzz targets for the network parsers.
